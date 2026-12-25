//===- LaunchManifest.cpp - launch-stub descriptor plumbing ---------------===//
//
//                             Enzyme Project
//
// Part of the Enzyme Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "LaunchManifest.h"
#include "SiteIdentity.h"
#include "Support/CacheKey.h"
#include "Support/Diagnostics.h"
#include "Support/Options.h"
#include "Targets/OffloadRuntime.h"
#include "Targets/Target.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/IR/DiagnosticInfo.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/Path.h"

#include <optional>
#include <system_error>

using namespace llvm;

namespace poseidon {

static std::map<std::string, Recorded> &recorded(LaunchManifest &L,
                                                 LaunchKind kind) {
  return kind == LaunchKind::LibraryCall ? L.LibraryCalls : L.Profiling;
}

static constexpr LaunchKind kKinds[] = {LaunchKind::LibraryCall,
                                        LaunchKind::Profiling};

static constexpr StringLiteral kProfileHeaders = "profile headers";
static constexpr StringLiteral kProfileTable = "profile table";
static constexpr StringLiteral kProcessor = "target processor";

static StringRef kindName(LaunchKind kind) {
  return kind == LaunchKind::LibraryCall ? "library calls"
                                         : "profile generation";
}

/// The name both halves of one compile know their translation unit by: the one
/// -poseidon-compilation-id gives, the id clang gives both halves of a HIP
/// compile, or else the values of every Poseidon flag, which a compile hands
/// both halves alike.
static std::string unitName(const Options &O, const Module &M) {
  if (!O.Cache.CompilationId.empty())
    return O.Cache.CompilationId;
  if (std::optional<StringRef> cuid = compilationUnitId(M))
    return cuid->str();
  CacheKey options;
  for (const auto &[name, value] : allFlagValues(O))
    options.add(name, value);
  return options.digest();
}

namespace {

/// Where the manifests of a unit are: one per processor, each named
/// `stem`<processor digest>.json, under one key.
struct UnitManifests {
  StringRef dir;
  std::string stem;
  CacheKey key;
};

} // namespace

/// The manifests of M's unit, in the -poseidon-launch-dir directory or else the
/// -poseidon-cache one, keyed by M's source file and unit name; none when
/// neither names a directory.
static std::optional<UnitManifests> manifestsOf(const Options &O,
                                                const Module &M) {
  UnitManifests m;
  m.dir = O.Cache.LaunchDir.empty() ? O.Cache.Dir : O.Cache.LaunchDir;
  if (m.dir.empty())
    return std::nullopt;
  StringRef source = M.getSourceFileName();
  m.key.add("source file", source);
  m.key.add("unit", unitName(O, M));
  // Cut so that the name of the file fits in one, temporary suffix included.
  m.stem = ("launches_" + sys::path::filename(source).take_front(160) + "_" +
            m.key.digest())
               .str();
  return m;
}

namespace {

/// A manifest read back: its path and its JSON object.
struct ReadManifest {
  SmallString<256> path;
  json::Object value;
};

} // namespace

/// A warning about the manifest at `path`: `why` it cannot be used, then
/// `unused`, what is not read from it.
static void warnUnusable(const Module &M, StringRef path, const Twine &why,
                         StringRef unused) {
  M.getContext().diagnose(DiagnosticInfoGeneric(
      Twine("Poseidon: the launch manifest ") + path + why + "; " + unused,
      DS_Warning));
}

/// What the device halves of M's unit recorded; none when there is no manifest,
/// or when one is unreadable or was written for another compile, which is a
/// warning that ends in `unused`, what is not read from it. An error when two
/// processors differ: M launches the code of both.
static Expected<std::optional<ReadManifest>>
readManifest(const Options &O, const Module &M, StringRef unused) {
  std::optional<UnitManifests> m = manifestsOf(O, M);
  if (!m)
    return std::nullopt;
  SmallVector<std::string, 2> paths;
  std::error_code EC;
  for (sys::fs::directory_iterator it(m->dir, EC), end; !EC && it != end;
       it.increment(EC)) {
    StringRef name = sys::path::filename(it->path());
    if (name.starts_with(m->stem) && name.ends_with(".json"))
      paths.push_back(it->path());
  }
  llvm::sort(paths);
  std::optional<ReadManifest> found;
  std::string foundFor;
  for (StringRef path : paths) {
    CacheEntryRead read = readCacheEntry(path, m->key);
    json::Object *value = read.value ? read.value->getAsObject() : nullptr;
    if (read.value && !value)
      read.unreadable = "it holds no JSON object";
    if (!read.unreadable.empty() || !read.differs.empty()) {
      warnUnusable(M, path,
                   read.unreadable.empty()
                       ? " was written for a different " + read.differs
                       : " is unreadable (" + read.unreadable + ")",
                   unused);
      return std::nullopt;
    }
    if (!value)
      continue;
    const std::string processor =
        value->getString(kProcessor).value_or("").str();
    value->erase(kProcessor);
    if (!found) {
      found = ReadManifest{SmallString<256>(path), std::move(*value)};
      foundFor = processor;
    } else if (found->value != *value) {
      return userError("the device code of this unit takes other launches on " +
                       foundFor + " than on " + processor + " (" + found->path +
                       " and " + path +
                       "), and one host half launches both; compile for one "
                       "GPU architecture, and remove the manifest of another "
                       "an earlier compile left");
    }
  }
  return found;
}

/// The error for a malformed `what` in the manifest at `path`.
static Error malformed(StringRef path, const Twine &what) {
  return userError("the launch manifest " + path + " holds " + what +
                   "; remove the -poseidon-cache directory and compile the "
                   "unit again");
}

bool handsOverLaunches(const Options &O) {
  return O.Profiling.generatesProfile() ||
         (O.Matmul.LibraryCalls && O.Profiling.usesProfile());
}

void recordDescriptor(LaunchManifest &L, LaunchKind kind, StringRef wrapperName,
                      function_ref<void(raw_ostream &)> emitPayload,
                      std::string message) {
  Recorded r;
  raw_string_ostream os(r.line);
  os << wrapperName;
  emitPayload(os);
  r.message = std::move(message);
  recorded(L, kind)[wrapperName.str()] = std::move(r);
}

void recordProfileHeader(LaunchManifest &L, StringRef wrapperName,
                         StringRef profileName, StringRef header) {
  L.ProfileHeaders[wrapperName.str()] = {profileName.str(), header.str()};
}

void recordProfileTable(LaunchManifest &L, unsigned functions, unsigned slots) {
  L.ProfiledFunctions = functions;
  L.ProfiledSlots = slots;
}

Expected<std::pair<unsigned, unsigned>> readProfileTable(const Options &O,
                                                         const Module &M) {
  Expected<std::optional<ReadManifest>> read =
      readManifest(O, M, "its profile table is not read");
  if (!read)
    return read.takeError();
  const std::optional<ReadManifest> &m = *read;
  const json::Value *entry = m ? m->value.get(kProfileTable) : nullptr;
  if (!entry)
    return std::make_pair(0u, 0u);
  const json::Object *table = entry->getAsObject();
  std::optional<int64_t> functions =
      table ? table->getInteger("functions") : std::nullopt;
  std::optional<int64_t> slots =
      table ? table->getInteger("slots") : std::nullopt;
  if (!functions || !slots || *functions < 0 || *slots < 0 ||
      *functions > UINT32_MAX || *slots > UINT32_MAX)
    return malformed(m->path, "a profile table entry that is not two counts");
  return std::make_pair((unsigned)*functions, (unsigned)*slots);
}

Error writeLaunchManifest(const Options &O, LaunchManifest &L,
                          const Module &M) {
  const bool any =
      L.ProfiledFunctions || llvm::any_of(kKinds, [&](LaunchKind kind) {
        return !recorded(L, kind).empty();
      });
  const Target &T = Target::of(M);
  auto K = llvm::find_if(M, [&](const Function &F) {
    return !F.isDeclaration() && T.isKernel(F);
  });
  if (K == M.end())
    return Error::success();
  std::optional<UnitManifests> found = manifestsOf(O, M);
  if (!found) {
    if (any)
      return userError("this device compile hands the launches of its sites "
                       "to its host half, and -poseidon-cache= names no "
                       "directory to keep them in; pass "
                       "-poseidon-launch-dir=<dir> to both halves");
    return Error::success();
  }
  const UnitManifests &m = *found;
  // gfx90a:xnack+ and gfx90a:xnack- differ in their features alone.
  CacheKey target;
  target.add("processor", T.processor(*K));
  target.add("features",
             K->getFnAttribute("target-features").getValueAsString());
  SmallString<256> path(m.dir);
  sys::path::append(path, m.stem + target.digest().substr(0, 8) + ".json");
  json::Object value{{kProcessor, T.processor(*K)}};
  for (LaunchKind kind : kKinds) {
    json::Array lines;
    for (const auto &[kernel, r] : recorded(L, kind))
      lines.push_back(r.line);
    value[kindName(kind)] = std::move(lines);
  }
  // Only a profile-generate compile has any, and every other manifest stays
  // as it was.
  if (!L.ProfileHeaders.empty()) {
    json::Object headers;
    for (const auto &[kernel, h] : L.ProfileHeaders)
      headers[kernel] =
          json::Object{{"profile", h.profileName}, {"header", h.header}};
    value[kProfileHeaders] = std::move(headers);
  }
  if (L.ProfiledFunctions)
    value[kProfileTable] = json::Object{{"functions", L.ProfiledFunctions},
                                        {"slots", L.ProfiledSlots}};
  if (Error E = writeCacheEntry(path, m.key, std::move(value))) {
    std::string why = toString(std::move(E));
    // Nothing to hand over, in a directory no half of the unit can write.
    if (!any && !sys::fs::exists(path))
      return Error::success();
    // The device code is already compiled for the rewritten stubs (a dispatched
    // product fissioned out of its kernel, a profiled kernel taking shadow
    // buffers), so a host half reading no manifest or an earlier one would
    // build a wrong program.
    return userError("cannot write the launch manifest " + path + ": " + why +
                     "; make the -poseidon-launch-dir directory, or else the "
                     "-poseidon-cache one, writable");
  }
  for (LaunchKind kind : kKinds) {
    if (O.Diagnostics.Print)
      for (const auto &[kernel, r] : recorded(L, kind))
        errs() << r.message;
    recorded(L, kind).clear();
  }
  L.ProfileHeaders.clear();
  L.ProfiledFunctions = L.ProfiledSlots = 0;
  return Error::success();
}

Error readDescriptors(const Options &O, const Module &M, LaunchKind kind,
                      function_ref<Error(ArrayRef<StringRef>)> parse) {
  constexpr StringLiteral unused = "no launch stub is rewritten from it";
  Expected<std::optional<ReadManifest>> read = readManifest(O, M, unused);
  if (!read)
    return read.takeError();
  const std::optional<ReadManifest> &m = *read;
  if (!m)
    return Error::success();
  const json::Array *lines = m->value.getArray(kindName(kind));
  if (!lines) {
    warnUnusable(M, m->path,
                 " is unreadable (it holds no " + kindName(kind) + " list)",
                 unused);
    return Error::success();
  }
  for (const json::Value &entry : *lines) {
    std::optional<StringRef> line = entry.getAsString();
    if (!line)
      return malformed(m->path,
                       "a " + kindName(kind) + " entry that is not a string");
    SmallVector<StringRef, 8> toks;
    line->trim().split(toks, ' ');
    if (Error E = parse(toks))
      return malformed(m->path, "the " + kindName(kind) + " descriptor '" +
                                    *line + "', which does not parse (" +
                                    toString(std::move(E)) + ")");
  }
  return Error::success();
}

Error readProfileHeaders(const Options &O, const Module &M,
                         function_ref<void(StringRef, StringRef)> use) {
  Expected<std::optional<ReadManifest>> read =
      readManifest(O, M, "no profile header is registered from it");
  if (!read)
    return read.takeError();
  const std::optional<ReadManifest> &m = *read;
  const json::Value *entry = m ? m->value.get(kProfileHeaders) : nullptr;
  if (!entry)
    return Error::success();
  const json::Object *headers = entry->getAsObject();
  if (!headers)
    return malformed(m->path, "profile headers that are not an object");
  // In kernel order: a JSON object's own order is its hash table's.
  std::map<std::string, const json::Object *> byKernel;
  for (const auto &[kernel, h] : *headers)
    byKernel[kernel.str()] = h.getAsObject();
  for (const auto &[kernel, h] : byKernel) {
    std::optional<StringRef> name = h ? h->getString("profile") : std::nullopt;
    std::optional<StringRef> header = h ? h->getString("header") : std::nullopt;
    if (!name || !header)
      return malformed(m->path, "a profile headers entry of " + kernel +
                                    " that is not a profile name and header");
    use(*name, *header);
  }
  return Error::success();
}

} // namespace poseidon
