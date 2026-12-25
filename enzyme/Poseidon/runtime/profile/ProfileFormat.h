//===- ProfileFormat.h - the profile files the runtime writes -------------===//
//
//                             Enzyme Project
//
// Part of the Enzyme Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The FP profiler runtime (Profiler.cpp, DeviceProfilerHost.cpp) writes the
// profile of a site to <name>.fpprofile, where <name> is the string the
// compile gave the site's probes (SiteIdentity.h, bodyProfileStem).
//
// Also the format both sides spell, the file handling the runtime halves and
// poseidon-kappa share, and how every runtime reports an error. Free of LLVM:
// included by the pass, the runtimes and poseidon-kappa. What the host profiler
// uses of it needs the C library only, as C programs link that profiler.
//
// A profile is a header, lines "<key> = <value>", the last of which counts the
// records, then one record per profiled instruction executed: its slot index
// alone on a line, then, each on a line of its own and in this order, MinRes,
// MaxRes, SumSens, SumGrad, SumAbsGrad, SumSqGrad and SumSqSens (the sums of
// gradient^2 and of (gradient x value)^2, both or neither, in every record of a
// profile or in none), SumSqSensSubnormal (the part of SumSqSens from values
// below the normal range of a float; optional), Exec, NumOperands and
// Operand[i] = [minimum, maximum, smallest nonzero magnitude or 0] for each
// operand.
//
// The header of a kernel site also carries its memory traffic, one record per
// array the kernel reaches. The profile-generate compile names the launch
// value each record is reached through,
//   TrafficArray = <record> <parameter> <byte offset of the field, or -1>
// and the profiling run writes what each record moved over its launches,
//   Traffic = <record> <bytes per access, 0 when they differ> <loads> <stores>
//             <bytes read> <bytes written>
// where the bytes are the extent of the addresses each launch touched, summed
// over the launches.
//
//===----------------------------------------------------------------------===//

#ifndef POSEIDON_RUNTIME_PROFILE_PROFILE_FORMAT_H
#define POSEIDON_RUNTIME_PROFILE_PROFILE_FORMAT_H

#include "poseidon/poseidon.h"

#include <algorithm>
#include <cerrno>
#include <cfloat>
#include <climits>
#include <cmath>
#include <cstdarg>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <locale.h>
#include <pthread.h>
#include <sys/stat.h>
#include <unistd.h>

namespace poseidon {

//===----------------------------------------------------------------------===//
// Errors
//===----------------------------------------------------------------------===//

// The message after "[poseidon] ", on stderr after what the program wrote to
// stdout.
inline void vreport(const char *format, va_list args) {
  fflush(stdout);
  fputs("[poseidon] ", stderr);
  vfprintf(stderr, format, args);
  fputc('\n', stderr);
  fflush(stderr);
}

__attribute__((format(printf, 1, 2))) inline void report(const char *format,
                                                         ...) {
  va_list args;
  va_start(args, format);
  vreport(format, args);
  va_end(args);
}

// An error that leaves the program's results wrong stops it with the message,
// by abort.
[[noreturn]] __attribute__((format(printf, 1, 2))) inline void
fatal(const char *format, ...) {
  va_list args;
  va_start(args, format);
  vreport(format, args);
  va_end(args);
  abort();
}

// The call `call` returned `status`; the message names the function called,
// without its arguments.
[[noreturn]] inline void fatalCall(const char *call, const char *status) {
  fatal("%.*s failed: %s", (int)strcspn(call, "("), call, status);
}

// A run whose profile would be wrong or lost stops with the message and exit
// status 1, without running exit handlers: it may already be in one.
[[noreturn]] __attribute__((format(printf, 1, 2))) inline void
profileFail(const char *format, ...) {
  va_list args;
  va_start(args, format);
  vreport(format, args);
  va_end(args);
  _exit(1);
}

//===----------------------------------------------------------------------===//
// Text, arrays and locks
//===----------------------------------------------------------------------===//

// What printf writes, as a string that is freed with this object.
class Text {
public:
  __attribute__((format(printf, 2, 3))) explicit Text(const char *format, ...) {
    va_list args;
    va_start(args, format);
    if (vasprintf(&text, format, args) < 0)
      profileFail("out of memory.");
    va_end(args);
  }
  Text(Text &&other) : text(other.text) { other.text = nullptr; }
  ~Text() { free(text); }
  operator const char *() const { return text; }
  char *data() { return text; }

private:
  char *text;
};

// An array of trivially copyable elements that grows and is never freed, so
// that one of static storage outlives every exit handler.
template <typename T> struct Array {
  T *data = nullptr;
  size_t size = 0, capacity = 0;

  T &push(const T &value) {
    if (size == capacity) {
      capacity = capacity ? 2 * capacity : 8;
      data = (T *)realloc((void *)data, capacity * sizeof(T));
      if (!data)
        profileFail("out of memory.");
    }
    return data[size++] = value;
  }
  T *begin() const { return data; }
  T *end() const { return data + size; }
};

class Guard {
public:
  explicit Guard(pthread_mutex_t &lock) : lock(lock) {
    pthread_mutex_lock(&lock);
  }
  Guard(const Guard &) = delete;
  Guard &operator=(const Guard &) = delete;
  ~Guard() { pthread_mutex_unlock(&lock); }

private:
  pthread_mutex_t &lock;
};

//===----------------------------------------------------------------------===//
// Files
//===----------------------------------------------------------------------===//

inline constexpr char kProfileFileSuffix[] = ".fpprofile";
// A run that seeds one output alone writes its profiles into a directory of
// this name and the output's number, inside the profile directory.
inline constexpr char kProfileOutputDirPrefix[] = "output";

// Header keys.
inline constexpr char kProfileKeySiteId[] = "SiteId";
inline constexpr char kProfileKeyCanonicalHash[] = "CanonicalHash";
inline constexpr char kProfileKeyOutputs[] = "Outputs";
inline constexpr char kProfileKeyKappa[] = "Kappa";
inline constexpr char kProfileKeyKappaMark[] = "KappaMark";
inline constexpr char kProfileKeyExecuted[] = "Executed";
inline constexpr char kProfileKeyEntries[] = "Entries";
inline constexpr char kProfileKeyMaxBlockDims[] = "MaxBlockDims";
inline constexpr char kProfileKeyMaxGridDims[] = "MaxGridDims";
inline constexpr char kProfileKeyLaunchCount[] = "LaunchCount";
inline constexpr char kProfileKeyReductionTrip[] = "ReductionTrip";
inline constexpr char kProfileKeyRecords[] = "Records";
inline constexpr char kProfileKeyTrafficArray[] = "TrafficArray";
inline constexpr char kProfileKeyTraffic[] = "Traffic";
// The words of a KappaMark line, which poseidon-kappa writes and the pass
// reads: the condition number was measured (ok), changed less than the noise
// of the runs (below-noise), held at no two neighbouring perturbations
// (nonlinear), or did not finish at the smallest one (diverged); or the run
// declared a metric and did not measure it (unmeasured).
inline constexpr char kProfileKappaOk[] = "ok";
inline constexpr char kProfileKappaBelowNoise[] = "below-noise";
inline constexpr char kProfileKappaNonlinear[] = "nonlinear";
inline constexpr char kProfileKappaDiverged[] = "diverged";
inline constexpr char kProfileKappaUnmeasured[] = "unmeasured";
// The whole header of a site the run instrumented and never executed.
inline constexpr char kProfileNeverExecuted[] = "Executed = 0";

// What a profile records about one instruction.
struct ProfileRecord {
  struct Operand {
    double min = DBL_MAX, max = -DBL_MAX, minMag = 0.0;
  };
  double minRes = DBL_MAX, maxRes = -DBL_MAX;
  double sumSens = 0.0, sumGrad = 0.0, sumAbsGrad = 0.0;
  double sumSqGrad = 0.0, sumSqSens = 0.0, sumSqSensSubnormal = 0.0;
  uint64_t exec = 0;
  size_t numOperands = 0;
  Operand *operands = nullptr;
};

// Whether `line` of a profile, without its newline, starts a record: the slot
// index alone.
inline bool profileIsSlotLine(const char *line) {
  return *line && !line[strspn(line, "0123456789")];
}

// The canonical form a site was profiled in, from its static header lines;
// empty for none.
inline Text profileCanonicalHash(const char *header) {
  const char *p = strstr(header, Text("%s = ", kProfileKeyCanonicalHash));
  if (!p)
    p = "";
  return Text("%.*s", (int)strcspn(p, "\n"), p);
}

// Writes the record of the instruction at `slot`.
inline void writeProfileRecord(FILE *out, size_t slot, const ProfileRecord &r) {
  fprintf(out,
          "%zu\n\tMinRes = %.17e\n\tMaxRes = %.17e\n\tSumSens = %.17e\n"
          "\tSumGrad = %.17e\n\tSumAbsGrad = %.17e\n\tSumSqGrad = %.17e\n"
          "\tSumSqSens = %.17e\n\tSumSqSensSubnormal = %.17e\n\tExec = %llu\n"
          "\tNumOperands = %zu\n",
          slot, r.minRes, r.maxRes, r.sumSens, r.sumGrad, r.sumAbsGrad,
          r.sumSqGrad, r.sumSqSens, r.sumSqSensSubnormal,
          (unsigned long long)r.exec, r.numOperands);
  for (size_t i = 0; i < r.numOperands; ++i)
    fprintf(out, "\tOperand[%zu] = [%.17e, %.17e, %.17e]\n", i,
            r.operands[i].min, r.operands[i].max, r.operands[i].minMag);
}

// The adjoint seed of element `i` of an output allocation: a sign and a
// magnitude in [0.5, 1.5) hashed from `i`. A value's profiled gradient is that
// of the seeded combination of the outputs, and a seed of ones asks for the
// derivative of their sum, which is zero for a value whose outputs sum to a
// constant: a flux added to one element and subtracted from another, or
// anything a derivative of a partition-of-unity basis distributes. No fixed
// combination cancels this seed, it is the same in every run, and its
// magnitude averages to one. splitmix64's finalizer: the sign is the low bit,
// the magnitude the top 53.
inline double outputSeed(uint64_t i) {
  uint64_t h = i + 0x9e3779b97f4a7c15ULL;
  h = (h ^ (h >> 30)) * 0xbf58476d1ce4e5b9ULL;
  h = (h ^ (h >> 27)) * 0x94d049bb133111ebULL;
  h ^= h >> 31;
  double mag = 0.5 + (double)(h >> 11) * 0x1.0p-53;
  return (h & 1) ? -mag : mag;
}

// Whether this process is a run of the condition-number measurement, which
// records the metric and nothing else.
inline bool profileIsKappaChild() {
  const char *request = getenv("POSEIDON_KAPPA");
  return request && !strcmp(request, "child");
}

// Creates each missing component of `dir`; a component that cannot be
// created fails the open of a file in it.
inline void profileMkdirP(const char *dir) {
  Text path("%s/", dir);
  for (char *at = path.data(); (at = strchr(at + 1, '/'));) {
    *at = '\0';
    mkdir(path, 0755);
    *at = '/';
  }
}

// A profile that cannot be written is a profile the solve will not find, so
// the run stops. Called with errno from what failed.
[[noreturn]] inline void profileWriteFatal(const char *path,
                                           const char *funcName) {
  const char *slash = strrchr(path, '/');
  profileFail("could not write profile file:\n"
              "  %s\n"
              "  (%s; path component is %zu bytes)\n"
              "  function: %s\n"
              "The profile is LOST, and a solve run against this directory "
              "would silently skip the site. Aborting.",
              path, strerror(errno), strlen(slash ? slash + 1 : path),
              funcName);
}

// Creates the file `path` holding `text`; false if there is one already. That
// is one step for every process that sees the directory, on this host or
// another. A file that cannot be written stops the run.
inline bool profileCreate(const char *path, const char *text,
                          const char *what) {
  FILE *file = fopen(path, "wx");
  if (!file && errno == EEXIST)
    return false;
  if (!file)
    profileWriteFatal(path, what);
  if (fputs(text, file) < 0 || fclose(file) != 0) {
    const int error = errno;
    unlink(path);
    errno = error;
    profileWriteFatal(path, what);
  }
  return true;
}

// Creates a file beside `path` holding `text`, under a name no other process
// has; returns the name.
inline Text profileCreateBeside(const char *path, const char *text,
                                const char *what) {
  for (int n = 0;; ++n) {
    Text name("%s.%d.%d.tmp", path, (int)getpid(), n);
    if (profileCreate(name, text, what))
      return name;
  }
}

// The file `path`, written whole or not at all once this object goes: through
// a file that replaces it by rename, so that processes writing the same
// profile concurrently (the ranks of an MPI job) leave one of their files, not
// an interleaving of several. A file that cannot be written stops the run. Its
// numbers are spelled as in C, whatever locale the program set.
class ProfileOutput {
public:
  ProfileOutput(const char *name, const char *what)
      : path("%s", name), what(what),
        locale(uselocale(newlocale(LC_ALL_MASK, "C", nullptr))),
        file(open_memstream(&text, &size)) {
    if (!file)
      profileFail("out of memory.");
  }
  ProfileOutput(const ProfileOutput &) = delete;
  ProfileOutput &operator=(const ProfileOutput &) = delete;
  ~ProfileOutput() {
    if (fclose(file) != 0)
      profileFail("out of memory.");
    freelocale(uselocale(locale));
    const Text tmp = profileCreateBeside(path, text, what);
    if (rename(tmp, path) != 0) {
      const int error = errno;
      unlink(tmp);
      errno = error;
      profileWriteFatal(path, what);
    }
    free(text);
  }
  operator FILE *() const { return file; }

private:
  const Text path;
  const char *what;
  const locale_t locale;
  char *text = nullptr;
  size_t size = 0;
  FILE *file;
};

// Hands `use` each line of the file `path`, without its newline, until it
// returns false; whether the file could be read, errno saying why not.
template <typename F> bool profileReadLines(const char *path, F use) {
  FILE *in = fopen(path, "r");
  if (!in)
    return false;
  char *line = nullptr;
  size_t capacity = 0;
  while (getline(&line, &capacity, in) > 0) {
    line[strcspn(line, "\n")] = '\0';
    if (!use(line))
      break;
  }
  const bool read = !ferror(in);
  const int error = errno;
  free(line);
  fclose(in);
  errno = error;
  return read;
}

// The environment variable `name` as a strict decimal integer; `dflt` when it
// is unset or empty. Anything else stops the run, naming the variable.
[[noreturn]] inline void profileBadEnv(const char *name, const char *value,
                                       const char *expected) {
  profileFail("%s='%s' is not %s.", name, value, expected);
}

inline long long profileEnvInteger(const char *name, long long dflt) {
  const char *v = getenv(name);
  if (!v || !*v)
    return dflt;
  char *end = nullptr;
  errno = 0;
  long long parsed = strtoll(v, &end, 10);
  if (end == v || *end != '\0' || errno == ERANGE)
    profileBadEnv(name, v, "an integer");
  return parsed;
}

// One plus the number of the output of each site this run seeds alone; 0 for a
// run that seeds them all.
inline int profileSeededOutput() {
  const char *name = "POSEIDON_PROFILE_OUTPUT";
  const char *given = getenv(name);
  if (!given || !*given)
    return 0;
  const long long output = profileEnvInteger(name, 0);
  if (output < 0 || output >= INT_MAX)
    profileBadEnv(name, given, "the number of an output");
  return (int)output + 1;
}

// The directory -poseidon-profile-generate=<dir> named, defined by each unit
// it compiled; weak, as a program may have none.
extern "C" const char __poseidon_profile_dir[] __attribute__((weak));

// The directory a profiling run writes to: POSEIDON_PROFILE_DIR, else the one
// the program was built with, else the default; for a run that seeds one output
// alone, that output's directory in there.
inline Text profileDirectory() {
  const char *dir = getenv("POSEIDON_PROFILE_DIR");
  if (!dir || !*dir)
    dir = __poseidon_profile_dir ? __poseidon_profile_dir
                                 : POSEIDON_DEFAULT_PROFILE_DIR;
  const int seeded = profileSeededOutput();
  return seeded ? Text("%s/%s%d", dir, kProfileOutputDirPrefix, seeded - 1)
                : Text("%s", dir);
}

// The environment variable `name` as a positive integer, as above.
inline unsigned long long profileEnvPositive(const char *name,
                                             unsigned long long dflt) {
  long long parsed = profileEnvInteger(name, (long long)dflt);
  if (parsed <= 0)
    profileBadEnv(name, getenv(name), "a positive integer");
  return (unsigned long long)parsed;
}

// Replaces the Kappa lines of the profile at `path` with `lines`, kept in the
// header block the profile-use compile reads before the first slot.
inline void profileReplaceKappa(const char *path, const char *lines) {
  ProfileOutput out(path, "the condition number");
  auto starts = [](const char *line, const char *key) {
    return !strncmp(line, key, strlen(key));
  };
  bool placed = false;
  const bool read = profileReadLines(path, [&](const char *line) {
    if (starts(line, kProfileKeyKappa))
      return true;
    const bool after = starts(line, kProfileKeyCanonicalHash);
    if (!placed && !after && profileIsSlotLine(line)) {
      fputs(lines, out);
      placed = true;
    }
    fprintf(out, "%s\n", line);
    if (!placed && after) {
      fputs(lines, out);
      placed = true;
    }
    return true;
  });
  if (!read)
    profileFail("could not read the profile %s to add its condition number "
                "(%s); it is left as it is.",
                path, strerror(errno));
  if (!placed)
    fputs(lines, out);
}

// A positive finite number.
inline bool profileParsePositive(const char *text, const char *stop,
                                 double &out) {
  char *end = nullptr;
  out = strtod(text, &end);
  return end == stop && end != text && out > 0.0 && out < HUGE_VAL;
}

inline double profileEnvPositiveReal(const char *name, double dflt) {
  const char *v = getenv(name);
  if (!v || !*v)
    return dflt;
  double out;
  if (!profileParsePositive(v, v + strlen(v), out))
    profileBadEnv(name, v, "a positive finite number");
  return out;
}

// The relative perturbations the condition-number measurement runs a site at,
// each once and the smallest first: POSEIDON_KAPPA_LADDER, a comma-separated
// list.
inline Array<double> profileKappaLadder() {
  constexpr char name[] = "POSEIDON_KAPPA_LADDER";
  const char *v = getenv(name);
  if (!v || !*v)
    v = "1e-8,1e-6,1e-4";
  Array<double> steps;
  for (const char *p = v;; ++p) {
    const char *stop = p + strcspn(p, ",");
    double eps;
    if (!profileParsePositive(p, stop, eps))
      profileBadEnv(name, v, "a comma-separated list of positive numbers");
    steps.push(eps);
    if (!*stop)
      break;
    p = stop;
  }
  std::sort(steps.begin(), steps.end());
  steps.size = std::unique(steps.begin(), steps.end()) - steps.begin();
  return steps;
}

// The site a run of the condition-number measurement perturbs,
// POSEIDON_KAPPA_SITE, and the relative perturbation, POSEIDON_KAPPA_EPS, which
// a site requires. Site -1 and eps 0 perturb nothing, as in every other run.
struct KappaPerturbation {
  int site = -1;
  double eps = 0.0;
};

inline KappaPerturbation profileKappaPerturbation() {
  if (!profileIsKappaChild())
    return {};
  KappaPerturbation p;
  p.site = (int)profileEnvInteger("POSEIDON_KAPPA_SITE", -1);
  if (p.site < 0)
    return {};
  const char *eps = getenv("POSEIDON_KAPPA_EPS");
  if (!eps || !*eps)
    profileFail("POSEIDON_KAPPA_SITE=%d is set without POSEIDON_KAPPA_EPS.",
                p.site);
  p.eps = profileEnvPositiveReal("POSEIDON_KAPPA_EPS", 0.0);
  return p;
}

// The declared metric a profiling run writes into its profile directory, one
// line "<name> <value>", and poseidon-kappa reads back. The value is the last
// field: the name may hold spaces.
inline constexpr char kProfileMetricFile[] = "metric.txt";

//===----------------------------------------------------------------------===//
// Stream rows
//===----------------------------------------------------------------------===//

// A kernel's time from its arithmetic time and its memory time as
// (A^p + M^p)^(1/p): the formula stream_combine,pnorm is fitted under and
// priced with.
inline double combineTimes(double arith, double memory, double p) {
  double hi = std::max(arith, memory), lo = std::min(arith, memory);
  if (lo <= 0.0)
    return hi;
  return hi * std::pow(1.0 + std::pow(lo / hi, p), 1.0 / p);
}

} // namespace poseidon

#endif // POSEIDON_RUNTIME_PROFILE_PROFILE_FORMAT_H
