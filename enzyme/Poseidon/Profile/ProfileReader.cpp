//===- ProfileReader.cpp - reading the profile of a site ------------------===//
//
//                             Enzyme Project
//
// Part of the Enzyme Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "ProfileReader.h"
#include "Support/Diagnostics.h"
#include "runtime/profile/ProfileFormat.h"

#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/IR/Function.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/LineIterator.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <memory>
#include <tuple>

using namespace llvm;

namespace poseidon {

static constexpr double kSensFloorRatio = 1e-6;
static constexpr double kSensNullRatio = 1e-9;

unsigned applySensitivityFloor(ProfileMap &profileMap,
                               llvm::StringRef functionName, bool print) {
  for (auto &kv : profileMap)
    kv.second.measuredSqGrad = kv.second.sumSqGrad;
  if (profileMap.empty())
    return 0;

  double ref = 0.0;
  for (const auto &kv : profileMap) {
    if (kv.second.exec == 0)
      continue;
    ref = std::max(ref, kv.second.sumSens / (double)kv.second.exec);
  }
  if (!(ref > 0.0) || !std::isfinite(ref))
    return 0;

  unsigned floored = 0;
  for (auto &kv : profileMap) {
    ProfileInfo &p = kv.second;
    if (p.exec == 0)
      continue;
    // A value that is always zero has no sensitivity to floor or report.
    const double mag = std::max(std::fabs(p.minRes), std::fabs(p.maxRes));
    if (!(mag > 0.0) || !std::isfinite(mag))
      continue;
    const double perExec = p.sumSens / (double)p.exec;
    const double ratio = perExec / ref;
    if (print && ratio < kSensNullRatio) {
      llvm::errs()
          << "[poseidon] profiled instruction " << kv.first << " of "
          << functionName << " has per-execution sensitivity " << perExec
          << ", " << ratio
          << " of this site's largest; if the adjoint seed lies in the left "
             "null space of the operator, re-profile with a non-degenerate "
             "seed\n";
    }
    // The weight multiplies an absolute error, so the gradient a sensitivity
    // floor implies scales with 1 / the value's magnitude.
    const double floorW = kSensFloorRatio * ref / mag * (double)p.exec;
    if (p.sumAbsGrad < floorW) {
      p.sumGrad = std::copysign(floorW, p.sumGrad == 0.0 ? 1.0 : p.sumGrad);
      p.sumAbsGrad = floorW;
      if (p.hasSecondMoments)
        p.sumSqGrad = std::max(p.sumSqGrad, floorW * floorW / (double)p.exec);
      ++floored;
    }
  }
  if (print && floored)
    llvm::errs()
        << "[poseidon] sensitivity floor raised the accuracy weight of "
        << floored << " of " << profileMap.size()
        << " profiled instruction(s) in " << functionName << " to "
        << kSensFloorRatio << " x the site maximum sensitivity\n";
  return floored;
}

bool recordsSecondMoments(const ProfileMap &map) {
  return !map.empty() && map.begin()->second.hasSecondMoments;
}

std::string squaredSumsClause(bool records) {
  return std::string(records ? " records" : " does not record") +
         " the squared sums SumSqGrad and SumSqSens, and ";
}

std::vector<std::string> outputProfilePaths(StringRef profilePath,
                                            const SiteProfileHeader &header) {
  std::vector<std::string> paths;
  if (header.outputs < 2)
    return paths;
  for (unsigned output = 0; output < header.outputs; ++output) {
    SmallString<128> path(sys::path::parent_path(profilePath));
    sys::path::append(path, kProfileOutputDirPrefix + Twine(output),
                      sys::path::filename(profilePath));
    paths.push_back(path.str().str());
  }
  if (none_of(paths, [](const std::string &p) { return sys::fs::exists(p); }))
    paths.clear();
  return paths;
}

// Whether two records of an instruction can come from runs on the same input,
// whose threads may add up in another order. `matters` is whether an error the
// profiles are read for depends on the instruction: the values of one none
// depends on can be rounding errors, which no two runs share.
static bool sameRun(const ProfileInfo &a, const ProfileInfo &b, bool matters) {
  const double magnitude = std::max(std::fabs(a.minRes), std::fabs(a.maxRes));
  auto near = [](double x, double y, double scale) {
    return x == y || std::fabs(x - y) <= 1e-3 * scale;
  };
  return near(a.exec, b.exec, a.exec) &&
         (!matters || (near(a.minRes, b.minRes, magnitude) &&
                       near(a.maxRes, b.maxRes, magnitude)));
}

Error mergeOutputProfiles(ProfileMap &profileMap, ArrayRef<std::string> paths,
                          bool seeded, StringRef canonicalHash,
                          const Function &F, bool print) {
  const StringRef functionName = F.getName();
  auto refusal = [&](const Twine &why) { return userError(F, why); };
  const bool second = recordsSecondMoments(profileMap);
  double mostSens = 0.0;
  for (const auto &kv : profileMap)
    mostSens = std::max(mostSens, kv.second.sumSens);
  // The largest share each instruction has of an output's total.
  ProfileMap largest;
  unsigned merged = 0;
  for (const std::string &path : paths) {
    ProfileMap out;
    SiteProfileHeader header;
    if (Error E = parseProfileFile(path, F, out, header))
      return E;
    if (Error E = requireCanonicalHash(header, canonicalHash, F))
      return E;
    if (!header.executed)
      return refusal(Twine("the run that wrote output profile ") + path +
                     " never executed " + functionName +
                     "; repeat it with the input of the site's profile");
    double total = 0.0, sqTotal = 0.0, mostOfOutput = 0.0;
    for (const auto &kv : out) {
      mostOfOutput = std::max(mostOfOutput, kv.second.sumSens);
      total += kv.second.sumSens;
      sqTotal += kv.second.sumSqSens;
    }
    if (out.size() != profileMap.size())
      return refusal(Twine("output profile ") + path + " records " +
                     Twine(out.size()) + " instructions, the site's profile " +
                     Twine(profileMap.size()) +
                     "; both must come from the same profiling binary.");
    if (recordsSecondMoments(out) != second)
      return refusal(Twine("output profile ") + path +
                     squaredSumsClause(!second) + "the site's profile " +
                     (second ? "does" : "does not") +
                     "; both must come from the same profiling binary");
    for (const auto &[slot, p] : out) {
      auto at = profileMap.find(slot);
      if (at == profileMap.end())
        return refusal(Twine("output profile ") + path + " names instruction " +
                       Twine(slot) +
                       " that the site's profile does not; both must come "
                       "from the same profiling binary.");
      const bool matters = at->second.sumSens >= 1e-3 * mostSens ||
                           (total > 0.0 && p.sumSens >= 1e-3 * mostOfOutput);
      if (!sameRun(at->second, p, matters))
        return refusal(Twine("output profile ") + path +
                       " comes from a run that computed other values in " +
                       functionName +
                       " than the one of the site's profile; repeat the runs "
                       "with one input");
    }
    if (total == 0.0 && seeded)
      continue;
    if (!(total > 0.0) || !std::isfinite(total))
      return refusal(Twine("output profile ") + path + " of " + functionName +
                     " carries no sensitivity; re-run profile "
                     "generation with that output seeded.");
    ++merged;
    for (const auto &kv : out) {
      const ProfileInfo &p = kv.second;
      ProfileInfo &l = largest[kv.first];
      l.sumAbsGrad = std::max(l.sumAbsGrad, p.sumAbsGrad / total);
      l.sumSens = std::max(l.sumSens, p.sumSens / total);
      if (second) {
        l.sumSqGrad = std::max(l.sumSqGrad, p.sumSqGrad / sqTotal);
        l.sumSqSens = std::max(l.sumSqSens, p.sumSqSens / sqTotal);
        // Not recorded in one output's profile is not known of the largest.
        if (!std::isnan(l.sumSqSensSubnormal))
          l.sumSqSensSubnormal =
              std::max(p.sumSqSensSubnormal / sqTotal, l.sumSqSensSubnormal);
      }
    }
  }
  if (merged == 0)
    return refusal(Twine("no operation of ") + functionName +
                   " contributes to an output any of its output profiles "
                   "seeded, so nothing says what its errors do");
  for (auto &kv : profileMap) {
    ProfileInfo &p = kv.second;
    const ProfileInfo &l = largest[kv.first];
    p.sumGrad = p.sumAbsGrad = l.sumAbsGrad;
    p.sumSens = l.sumSens;
    if (second) {
      p.sumSqGrad = l.sumSqGrad;
      p.sumSqSens = l.sumSqSens;
      p.sumSqSensSubnormal = l.sumSqSensSubnormal;
    }
  }
  if (print)
    errs() << "[poseidon] " << functionName
           << ": accuracy weighted per output (" << merged
           << " output profiles)\n";
  return Error::success();
}

/// The word a KappaMark line spells each mark with.
static constexpr std::pair<KappaMark, StringLiteral> kKappaMarks[] = {
    {KappaMark::Ok, kProfileKappaOk},
    {KappaMark::BelowNoise, kProfileKappaBelowNoise},
    {KappaMark::Nonlinear, kProfileKappaNonlinear},
    {KappaMark::Diverged, kProfileKappaDiverged},
    {KappaMark::Unmeasured, kProfileKappaUnmeasured}};

namespace {

/// One profile file read line by line; every error names the file and the line
/// and stops the compile at the site.
class ProfileParser {
public:
  ProfileParser(const MemoryBuffer &Buffer, StringRef Path, const Function &F)
      : Lines(Buffer, /*SkipBlanks=*/true), Path(Path), F(F) {}

  Error parse(ProfileMap &Records, SiteProfileHeader &Header);

private:
  line_iterator Lines;
  StringRef Path;
  const Function &F;
  int64_t LineNo = 0;
  /// Whether the records read so far carry the second moments; none before
  /// the first record.
  std::optional<bool> SecondMoments;
  /// The number of records the header names. A profile that names none is not a
  /// truncated one: the header comes before the records.
  std::optional<size_t> RecordCount;
  /// The keys of the header lines read so far; of a key that has a line per
  /// slot or array, with that number.
  StringSet<> Seen;
  /// The Traffic and TrafficArray lines by record, joined once the header is
  /// read.
  std::map<uint64_t, TrafficRecord> Traffic;
  std::map<uint64_t, std::pair<int, int64_t>> TrafficArrays;

  Error refusal(const Twine &What) const {
    return userError(F, Path + ":" + Twine(LineNo) + ": " + What +
                            "; re-run profile generation");
  }

  /// The next line, trimmed; none at the end of the file.
  std::optional<StringRef> next() {
    if (Lines.is_at_end())
      return std::nullopt;
    LineNo = Lines.line_number();
    StringRef Line = (*Lines).trim();
    ++Lines;
    return Line;
  }

  template <typename T>
  Expected<T> integer(StringRef Text, const Twine &Field) {
    T Out;
    if (Text.getAsInteger(10, Out))
      return refusal(Field + " " + Text +
                     (all_of(Text, isDigit) && !Text.empty()
                          ? " is out of range"
                          : " is not a number"));
    return Out;
  }

  Expected<double> real(StringRef Text, const Twine &Field) {
    double Out;
    if (Text.getAsDouble(Out))
      return refusal(Field + " " + Text + " is not a number");
    return Out;
  }

  template <typename T>
  Error integers(StringRef Text, const Twine &Field, MutableArrayRef<T> Out) {
    SmallVector<StringRef, 3> Parts;
    Text.split(Parts, ' ', -1, /*KeepEmpty=*/false);
    if (Parts.size() != Out.size())
      return refusal(Field + " " + Text + " is not " + Twine(Out.size()) +
                     " numbers");
    for (auto [Part, To] : zip(Parts, Out)) {
      Expected<T> Value = integer<T>(Part, Field);
      if (!Value)
        return Value.takeError();
      To = *Value;
    }
    return Error::success();
  }

  /// Whether the next line is a `Key` line; reads nothing.
  bool nextIs(StringRef Key) const {
    return !Lines.is_at_end() && (*Lines).trim().split(" = ").first == Key;
  }

  /// The value of the next line, which is the `Key` line of the record of
  /// `Slot`.
  Expected<StringRef> field(size_t Slot, StringRef Key) {
    std::optional<StringRef> Line = next();
    if (!Line)
      return refusal("the record of slot " + Twine(Slot) + " ends before its " +
                     Key + " line");
    auto [K, V] = Line->split(" = ");
    if (K != Key)
      return refusal("expected the " + Key + " line of slot " + Twine(Slot));
    return V;
  }

  /// The number on the `Key` line of the record of `Slot`, into `Out`.
  template <typename T> Error number(size_t Slot, StringRef Key, T &Out) {
    Expected<StringRef> Text = field(Slot, Key);
    if (!Text)
      return Text.takeError();
    Expected<T> Value = [&]() -> Expected<T> {
      if constexpr (std::is_floating_point_v<T>)
        return real(*Text, Key);
      else
        return integer<T>(*Text, Key);
    }();
    if (!Value)
      return Value.takeError();
    Out = *Value;
    return Error::success();
  }

  Error header(StringRef Key, StringRef Value, SiteProfileHeader &Header);
  Error record(size_t Slot, ProfileInfo &Info);
};

} // namespace

Error ProfileParser::header(StringRef Key, StringRef Value,
                            SiteProfileHeader &Header) {
  std::string Line = Key.str();
  if (Key == kProfileKeyReductionTrip || Key == kProfileKeyTrafficArray ||
      Key == kProfileKeyTraffic)
    (Line += ' ') += Value.split(' ').first;
  if (!Seen.insert(Line).second)
    return refusal(Line + " is recorded twice");
  if (Key == kProfileKeyMaxBlockDims)
    return integers<uint32_t>(Value, Key, Header.maxBlockDim);
  if (Key == kProfileKeyMaxGridDims)
    return integers<uint32_t>(Value, Key, Header.maxGridDim);
  if (Key == kProfileKeyLaunchCount || Key == kProfileKeyEntries) {
    Expected<uint64_t> Count = integer<uint64_t>(Value, Key);
    if (!Count)
      return Count.takeError();
    (Key == kProfileKeyEntries ? Header.entries : Header.launchCount) = *Count;
  } else if (Key == kProfileKeyReductionTrip) {
    size_t Trip[2];
    if (Error E = integers<size_t>(Value, Key, Trip))
      return E;
    if (Trip[1] > std::numeric_limits<unsigned>::max())
      return refusal(Twine(Key) + " trip count " + Twine(Trip[1]) +
                     " is out of range");
    Header.redTrip[Trip[0]] = Trip[1];
  } else if (Key == kProfileKeyCanonicalHash) {
    if (Value.empty() || !all_of(Value, isHexDigit))
      return refusal(Twine(Key) + " " + Value + " is not a hexadecimal digest");
    Header.canonicalHash = Value.str();
  } else if (Key == kProfileKeySiteId) {
    // poseidon-kappa's; checked so that poseidon-kappa reads it back.
    if (Expected<int> Id = integer<int>(Value, Key); !Id)
      return Id.takeError();
  } else if (Key == kProfileKeyOutputs) {
    Expected<unsigned> Outputs = integer<unsigned>(Value, Key);
    if (!Outputs)
      return Outputs.takeError();
    Header.outputs = *Outputs;
  } else if (Key == kProfileKeyKappa) {
    Expected<double> Kappa = real(Value, Key);
    if (!Kappa)
      return Kappa.takeError();
    Header.kappa = *Kappa;
  } else if (Key == kProfileKeyKappaMark) {
    const auto *Mark = find_if(
        kKappaMarks, [&](const auto &Entry) { return Entry.second == Value; });
    if (Mark == std::end(kKappaMarks)) {
      std::string Words;
      raw_string_ostream OS(Words);
      interleaveComma(make_second_range(kKappaMarks), OS);
      return refusal(Twine(Key) + " " + Value + " is none of " + Words);
    }
    Header.kappaMark = Mark->first;
  } else if (Key == kProfileKeyExecuted) {
    if (Value != "0")
      return refusal(Twine(Key) + " " + Value + " is not 0");
    Header.executed = false;
  } else if (Key == kProfileKeyTrafficArray) {
    int64_t Fields[3];
    if (Error E = integers<int64_t>(Value, Key, Fields))
      return E;
    if (Fields[0] < 0 || Fields[1] < 0 ||
        Fields[1] > std::numeric_limits<int>::max() || Fields[2] < -1)
      return refusal(Twine(Key) + " " + Value +
                     " is not <record> <parameter> <offset>");
    TrafficArrays[Fields[0]] = {(int)Fields[1], Fields[2]};
  } else if (Key == kProfileKeyTraffic) {
    uint64_t Fields[6];
    if (Error E = integers<uint64_t>(Value, Key, Fields))
      return E;
    TrafficRecord &R = Traffic[Fields[0]];
    R.Width = Fields[1];
    R.Loads = Fields[2];
    R.Stores = Fields[3];
    R.LoadBytes = Fields[4];
    R.StoreBytes = Fields[5];
  } else if (Key == kProfileKeyRecords) {
    Expected<size_t> Count = integer<size_t>(Value, Key);
    if (!Count)
      return Count.takeError();
    RecordCount = *Count;
  } else {
    return refusal("'" + Key + "' is not a header key of a profile");
  }
  return Error::success();
}

Error ProfileParser::record(size_t Slot, ProfileInfo &Info) {
  for (auto [Key, Out] :
       {std::pair<StringRef, double *>{"MinRes", &Info.minRes},
        {"MaxRes", &Info.maxRes},
        {"SumSens", &Info.sumSens},
        {"SumGrad", &Info.sumGrad},
        {"SumAbsGrad", &Info.sumAbsGrad}})
    if (Error E = number(Slot, Key, *Out))
      return E;
  Info.hasSecondMoments = nextIs("SumSqGrad");
  if (SecondMoments && *SecondMoments != Info.hasSecondMoments)
    return refusal("the record of slot " + Twine(Slot) +
                   squaredSumsClause(Info.hasSecondMoments) +
                   "the records before it " +
                   (Info.hasSecondMoments ? "do not" : "do"));
  SecondMoments = Info.hasSecondMoments;
  if (Info.hasSecondMoments)
    for (auto [Key, Out] :
         {std::pair<StringRef, double *>{"SumSqGrad", &Info.sumSqGrad},
          {"SumSqSens", &Info.sumSqSens}})
      if (Error E = number(Slot, Key, *Out))
        return E;
  Info.sumSqSensSubnormal = std::numeric_limits<double>::quiet_NaN();
  if (Info.hasSecondMoments && nextIs("SumSqSensSubnormal"))
    if (Error E = number(Slot, "SumSqSensSubnormal", Info.sumSqSensSubnormal))
      return E;
  if (Error E = number(Slot, "Exec", Info.exec))
    return E;
  unsigned NumOperands = 0;
  if (Error E = number(Slot, "NumOperands", NumOperands))
    return E;
  // Read before the vectors are sized, so that a count the file does not hold
  // is refused rather than allocated.
  SmallVector<std::array<double, 3>, 2> Operands;
  for (unsigned I = 0; I < NumOperands; ++I) {
    SmallString<16> Key;
    (Twine("Operand[") + Twine(I) + "]").toVector(Key);
    Expected<StringRef> Value = field(Slot, Key);
    if (!Value)
      return Value.takeError();
    SmallVector<StringRef, 3> Parts;
    if (!Value->consume_front("[") || !Value->consume_back("]") ||
        (Value->split(Parts, ", "), Parts.size() != 3))
      return refusal(Key + " of slot " + Twine(Slot) +
                     " is not [minimum, maximum, smallest nonzero magnitude]");
    std::array<double, 3> &Range = Operands.emplace_back();
    for (unsigned J = 0; J < 3; ++J) {
      Expected<double> Bound = real(Parts[J], Key);
      if (!Bound)
        return Bound.takeError();
      Range[J] = *Bound;
    }
  }
  for (const std::array<double, 3> &Range : Operands) {
    Info.minOperands.push_back(Range[0]);
    Info.maxOperands.push_back(Range[1]);
    Info.minMagOperands.push_back(Range[2]);
  }
  return Error::success();
}

Error ProfileParser::parse(ProfileMap &Records, SiteProfileHeader &Header) {
  while (std::optional<StringRef> Line = next()) {
    if (all_of(*Line, isDigit)) {
      if (!Header.executed)
        return refusal("the profile says its site was never executed and "
                       "records executions of it");
      Expected<size_t> Slot = integer<size_t>(*Line, "slot");
      if (!Slot)
        return Slot.takeError();
      if (!Records.emplace(*Slot, ProfileInfo()).second)
        return refusal("slot " + Twine(*Slot) + " is recorded twice");
      if (Error E = record(*Slot, Records[*Slot]))
        return E;
      continue;
    }
    if (!Records.empty())
      return refusal("'" + *Line + "' follows the records");
    auto [Key, Value] = Line->split(" = ");
    if (Key == *Line)
      return refusal("'" + *Line +
                     "' is neither a slot index nor 'key = value'");
    if (Error E = header(Key, Value, Header))
      return E;
  }
  if (RecordCount && *RecordCount != Records.size())
    return refusal("the profile holds " + Twine(Records.size()) + " of the " +
                   Twine(*RecordCount) + " records it was written with");
  if (Header.executed && !Header.entries &&
      !(Header.launchCount && Header.maxBlockDim[0]))
    return refusal(Twine("the profile does not say how often its site was "
                         "entered: it has neither ") +
                   kProfileKeyEntries + ", of a host site, nor " +
                   kProfileKeyLaunchCount + " and " + kProfileKeyMaxBlockDims +
                   ", of a device site");
  for (auto &[Record, R] : Traffic) {
    auto It = TrafficArrays.find(Record);
    if (It != TrafficArrays.end())
      std::tie(R.Param, R.Offset) = It->second;
    Header.traffic.push_back(R);
  }
  return Error::success();
}

Error parseProfileFile(const std::string &profilePath, const Function &F,
                       ProfileMap &profileMap, SiteProfileHeader &header) {
  profileMap.clear();
  header = SiteProfileHeader{};
  ErrorOr<std::unique_ptr<MemoryBuffer>> Buffer =
      MemoryBuffer::getFile(profilePath, /*IsText=*/true);
  if (!Buffer)
    return userError(F, "cannot read the profile " + profilePath + " (" +
                            Buffer.getError().message() +
                            "); run the program built with "
                            "-poseidon-profile-generate, which writes it into "
                            "POSEIDON_PROFILE_DIR (default " +
                            POSEIDON_DEFAULT_PROFILE_DIR + ")");
  return ProfileParser(**Buffer, profilePath, F).parse(profileMap, header);
}

Error requireCanonicalHash(const SiteProfileHeader &header,
                           StringRef canonicalHash, const Function &F) {
  if (header.canonicalHash == canonicalHash)
    return Error::success();
  return userError(
      F, Twine("the profile of ") + F.getName() +
             " was recorded against a different canonical form "
             "(profile CanonicalHash " +
             (header.canonicalHash.empty() ? "none" : header.canonicalHash) +
             ", this compile " + canonicalHash +
             "); re-run profile generation");
}

StringRef kappaMarkName(KappaMark M) {
  for (const auto &[Mark, Word] : kKappaMarks)
    if (Mark == M)
      return Word;
  assert(M == KappaMark::None && "every KappaMark but None has a word");
  return "";
}

Error requireMeasuredKappa(const SiteProfileHeader &header,
                           StringRef profilePath, const Function &F) {
  if (header.kappa || header.kappaMark != KappaMark::Unmeasured)
    return Error::success();
  return userError(
      F,
      Twine("the profiling run declared a metric with poseidon_metric and "
            "did not measure the condition number of ") +
          F.getName() + " against it (" + profilePath +
          "); run the profiling build again under 'poseidon-kappa -- "
          "<program> [args...]', or with POSEIDON_KAPPA=0 to solve each site "
          "against its own target");
}

} // namespace poseidon
