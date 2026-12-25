//===- Profiler.cpp - host half of the FP profiler runtime ----------------===//
//
//                             Enzyme Project
//
// Part of the Enzyme Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// What a profiling run records of its sites and writes at exit. Bitcode the
// plugin links into each module that uses it (Support/HostRuntime.h), it uses
// the C library only, and what it holds is constant initialized and never
// destroyed: sites register from constructors that may run before its own, and
// are read by an exit handler that may run after any destructor.
//
//===----------------------------------------------------------------------===//

#include "DeviceProfiler.h"
#include "ProfileFormat.h"

#include <algorithm>
#include <cfloat>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

using namespace poseidon;

namespace {

struct Instruction : ProfileRecord {
  bool recorded = false;

  void updateValue(double value, const double *values, size_t count) {
    recorded = true;
    ++exec;

    if (!numOperands && count) {
      operands = (Operand *)malloc(count * sizeof(Operand));
      if (!operands)
        profileFail("out of memory.");
      numOperands = count;
      std::fill_n(operands, count, Operand());
    }
    for (size_t i = 0; i < count; ++i) {
      double op = values[i];
      if (std::isnan(op))
        continue;
      Operand &o = operands[i];
      o.min = std::min(o.min, op);
      o.max = std::max(o.max, op);
      if (op != 0.0)
        o.minMag =
            o.minMag == 0.0 ? std::fabs(op) : std::min(o.minMag, std::fabs(op));
    }

    if (!std::isnan(value)) {
      minRes = std::min(minRes, value);
      maxRes = std::max(maxRes, value);
    }
  }

  void updateGradient(double value, double grad) {
    recorded = true;
    if (!std::isnan(grad) && !std::isnan(value) && !std::isinf(grad) &&
        !std::isinf(value)) {
      sumGrad += grad;
      sumAbsGrad += std::fabs(grad);
      sumSens += std::fabs(grad * value);
      sumSqGrad += grad * grad;
      sumSqSens += (grad * value) * (grad * value);
      if (std::fabs(value) < FLT_MIN)
        sumSqSensSubnormal += (grad * value) * (grad * value);
    }
  }
};

struct Site {
  Site *next = nullptr;
  const char *name = nullptr;
  // The static data its compile registered; null for none.
  const char *header = nullptr;
  // By slot index, the order the records are written in: the profile's bytes
  // key the site's cached DP table.
  Array<Instruction> instructions;
  // How often the site was entered.
  uint64_t entries = 0;
  // Whether this file, or the device profiler of this process, wrote a profile
  // of its executions.
  bool written = false, writtenByDevice = false;
};

// A site whose condition number may be measured.
struct KappaSite {
  int id;
  char *path;
};

} // namespace

static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;

// The one used last first.
static Site *sites = nullptr;

static const char *outputDir = nullptr;

// The declared quantity of interest, latest value wins; no name for none.
static char *metricName = nullptr;
static double metricValue = 0.0;

// A run of the condition-number measurement: its parent reads back only the
// metric, so it records and writes nothing else.
static bool metricOnly = false;

// The site this kappa run perturbs and by how much.
static KappaPerturbation kappa;

// The output of each site this run seeds (profileSeededOutput).
static int seededOutput = 0;

// The command line, quoted for a POSIX shell, that the notice tells the user to
// run again.
static char *command = nullptr;

static char *copyOf(const char *text) {
  char *copy = strdup(text);
  if (!copy)
    profileFail("out of memory.");
  return copy;
}

// The site `name`, made on its first use. Called with the lock held.
static Site &siteNamed(const char *name) {
  Site **at = &sites;
  while (*at && strcmp((*at)->name, name))
    at = &(*at)->next;
  Site *site = *at;
  if (site) {
    *at = site->next;
  } else {
    site = (Site *)malloc(sizeof(Site));
    if (!site)
      profileFail("out of memory.");
    *site = Site();
    site->name = copyOf(name);
  }
  site->next = sites;
  sites = site;
  return *site;
}

// The instruction at `slot` of the site `name`.
static Instruction &instructionAt(const char *name, size_t slot) {
  Array<Instruction> &all = siteNamed(name).instructions;
  while (all.size <= slot)
    all.push(Instruction());
  return all.data[slot];
}

static Text profilePath(const Site &site) {
  return Text("%s/%s%s", outputDir, site.name, kProfileFileSuffix);
}

static void writeSite(Site &site) {
  ProfileOutput out(profilePath(site), site.name);
  if (site.header)
    fputs(site.header, out);
  fprintf(out, "%s = %" PRIu64 "\n", kProfileKeyEntries, site.entries);
  const auto records =
      std::count_if(site.instructions.begin(), site.instructions.end(),
                    [](const Instruction &i) { return i.recorded; });
  fprintf(out, "%s = %zu\n", kProfileKeyRecords, (size_t)records);
  for (size_t slot = 0; slot < site.instructions.size; ++slot)
    if (site.instructions.data[slot].recorded)
      writeProfileRecord(out, slot, site.instructions.data[slot]);
  fputc('\n', out);
  site.written = true;
}

static void writeMetric() {
  if (!metricName)
    return;
  ProfileOutput out(Text("%s/%s", outputDir, kProfileMetricFile),
                    "the declared quantity of interest");
  fprintf(out, "%s %.17g\n", metricName, metricValue);
}

// ---------------------------------------------------------------------------
// The condition numbers of the declared quantity of interest
//
// poseidon-kappa measures how far the metric moves when one site is computed
// at a relative precision eps, by running the program again (once unperturbed
// for the noise floor, once per site and eps). Each run does what its
// environment says, by POSEIDON_KAPPA:
//   unset    a profiling run: marks the profiles of its sites unmeasured, so
//            that profile use stops on them, and says how to measure them;
//            under poseidon-kappa (POSEIDON_KAPPA_SITES names a file) it marks
//            them and lists them, with its profile directory, in that file
//            instead;
//   0        declined: leaves the profiles as a run without a metric does;
//   child    a run of the measurement: perturbs site POSEIDON_KAPPA_SITE by
//            POSEIDON_KAPPA_EPS and records the metric alone.
// ---------------------------------------------------------------------------

static char *quotedCommandLine() {
  char *text = nullptr, *arg = nullptr;
  size_t size = 0, capacity = 0;
  FILE *out = open_memstream(&text, &size);
  if (!out)
    profileFail("out of memory.");
  if (FILE *in = fopen("/proc/self/cmdline", "r")) {
    for (const char *space = ""; getdelim(&arg, &capacity, '\0', in) > 0;
         space = " ") {
      fputs(space, out);
      if (*arg && !arg[strspn(arg, "abcdefghijklmnopqrstuvwxyz"
                                   "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
                                   "0123456789@%_+=:,./-")]) {
        fputs(arg, out);
        continue;
      }
      fputc('\'', out);
      for (const char *c = arg; *c; ++c)
        if (*c == '\'')
          fputs("'\\''", out);
        else
          fputc(*c, out);
      fputc('\'', out);
    }
    free(arg);
    fclose(in);
  }
  fclose(out);
  return text;
}

// The sites this run wrote and executed, in the order of their site ids: a
// profile this run did not write is another program's, and a site this run
// never executed cannot move the metric (perturbing it would cost a run of the
// workload per ladder step).
static Array<KappaSite> kappaSites() {
  const Text idFormat(" %s = %%d", kProfileKeySiteId);
  Array<KappaSite> found;
  for (const Site *site = sites; site; site = site->next) {
    if (!site->written && !site->writtenByDevice)
      continue;
    const Text path = profilePath(*site);
    int id = -1;
    bool executed = true;
    profileReadLines(path, [&](const char *line) {
      if (profileIsSlotLine(line))
        return false;
      executed &= strcmp(line, kProfileNeverExecuted) != 0;
      sscanf(line, idFormat, &id);
      return true;
    });
    if (id >= 0 && executed)
      found.push({id, copyOf(path)});
  }
  if (!found.size)
    return found;
  qsort(found.data, found.size, sizeof(KappaSite),
        [](const void *l, const void *r) {
          const int a = ((const KappaSite *)l)->id;
          const int b = ((const KappaSite *)r)->id;
          return a < b ? -1 : a > b;
        });
  // An id is a hash of the profile's name.
  for (const KappaSite *s = found.begin(); s + 1 != found.end(); ++s)
    if (s[0].id == s[1].id)
      profileFail("the sites of the profiles %s and %s have the same id, by "
                  "which a measurement of condition numbers perturbs a site; "
                  "rename one of the two functions.",
                  s[0].path, s[1].path);
  return found;
}

// At exit of a profiling run that declared a metric and executed two sites or
// more: what POSEIDON_KAPPA asks of it (above).
static void answerKappaRequest() {
  if (metricOnly || seededOutput || !metricName)
    return;
  const Array<KappaSite> measured = kappaSites();
  if (measured.size < 2)
    return;
  const char *request = getenv("POSEIDON_KAPPA");
  if (request && !strcmp(request, "0")) {
    report("metric \"%s\" was declared and its condition numbers at %zu "
           "sites are not measured (POSEIDON_KAPPA=0): each site is solved "
           "against its own target",
           metricName, measured.size);
    return;
  }
  // Until a measurement replaces it, so that profile use can tell a declared
  // metric left unmeasured from none.
  const Text mark("%s = %s\n", kProfileKeyKappaMark, kProfileKappaUnmeasured);
  for (const KappaSite &site : measured)
    profileReplaceKappa(site.path, mark);
  if (const char *list = getenv("POSEIDON_KAPPA_SITES")) {
    ProfileOutput out(list, "the sites to measure");
    fprintf(out, "%s\n", outputDir);
    for (const KappaSite &site : measured)
      fprintf(out, "%d %s\n", site.id, site.path);
    return;
  }
  report("metric \"%s\" was declared but its condition numbers at %zu sites "
         "were not measured, and profile use needs them (POSEIDON_KAPPA=0 on "
         "this run solves each site against its own target instead); "
         "measuring takes %zu more runs of this program: poseidon-kappa -- %s",
         metricName, measured.size,
         1 + measured.size * profileKappaLadder().size, command);
}

// What a file holds of a site.
enum class Found { Nothing, OtherCode, Header, Records };

static Found findProfile(const char *path, const Site &site) {
  const Text hash = profileCanonicalHash(site.header);
  Found found = Found::Header;
  const bool read = profileReadLines(path, [&](const char *line) {
    if (!strncmp(line, kProfileKeyCanonicalHash,
                 strlen(kProfileKeyCanonicalHash)) &&
        strcmp(line, hash))
      found = Found::OtherCode;
    else if (profileIsSlotLine(line))
      found = Found::Records;
    return found == Found::Header;
  });
  if (!read && errno != ENOENT)
    profileWriteFatal(path, site.name);
  return read ? found : Found::Nothing;
}

// Writes the profile of a site this run did not execute, its header alone,
// which tells profile use such a site from one the profiled program did not
// contain. It never replaces a profile of the same code: another process may
// write one of its executions at any time. So a profile of other code is moved
// away and looked at again before it is dropped.
static void writeNeverExecuted(const Site &site) {
  const Text path = profilePath(site);
  const Text text("%s%s\n\n", site.header, kProfileNeverExecuted);
  while (!profileCreate(path, text, site.name)) {
    const Found found = findProfile(path, site);
    if (found == Found::Header || found == Found::Records)
      return;
    const Text aside = profileCreateBeside(path, "", site.name);
    if (rename(path, aside) != 0 && errno != ENOENT)
      profileWriteFatal(path, site.name);
    if (findProfile(aside, site) == Found::Records) {
      if (rename(aside, path) != 0)
        profileWriteFatal(path, site.name);
      return;
    }
    unlink(aside);
  }
}

static void acquire() { pthread_mutex_lock(&lock); }
static void release() { pthread_mutex_unlock(&lock); }

// Whether this process was forked by one that profiles.
static bool forked = false;

// A child records on its own what it runs: its parent writes what it had
// recorded at the fork.
static void startChild() {
  for (Site *site = sites; site; site = site->next) {
    site->instructions.size = 0;
    site->entries = 0;
    site->written = site->writtenByDevice = false;
  }
  metricName = nullptr;
  forked = true;
  release();
}

// The device profiler's exit handler may run before or after this one: before,
// the kernels it wrote are skipped here; after, it replaces what was written
// here for them.
static void writeProfilesAtExit() {
  Guard guard(lock);
  if (!metricOnly && !sites)
    return;
  profileMkdirP(outputDir);
  if (!metricOnly) {
    for (Site *site = sites; site; site = site->next) {
      if (site->instructions.size)
        writeSite(*site);
      else if (site->header && !site->writtenByDevice && !forked)
        writeNeverExecuted(*site);
    }
  }
  writeMetric();
  answerKappaRequest();
}

// Before main, as a program may rewrite its arguments (MPI launchers do) and
// its environment.
__attribute__((constructor)) static void startProfiler() {
  metricOnly = profileIsKappaChild();
  kappa = profileKappaPerturbation();
  seededOutput = profileSeededOutput();
  outputDir = copyOf(profileDirectory());
  command = quotedCommandLine();
  atexit(writeProfilesAtExit);
  pthread_atfork(acquire, release, startChild);
}

// An entry called with a null name would drop what the name keys without a
// word, so it stops the run.
static void requireNonNull(const char *p, const char *entry, const char *what) {
  if (!p)
    profileFail("%s was called with a null %s.", entry, what);
}

extern "C" {

__attribute__((nothrow)) void __poseidon_metric(const char *name,
                                                double value) {
  requireNonNull(name, "poseidon_metric", "name");
  Guard guard(lock);
  free(metricName);
  metricName = copyOf(name);
  metricValue = value;
}

void __poseidon_register_static(const char *funcName, const char *text) {
  requireNonNull(funcName, "__poseidon_register_static", "function name");
  requireNonNull(text, "__poseidon_register_static", "header");
  Guard guard(lock);
  Site &site = siteNamed(funcName);
  if (!site.header) {
    site.header = copyOf(text);
    return;
  }
  // Two units may define one inline function, and two static functions of one
  // name in source files of one name share theirs.
  const Text ha = profileCanonicalHash(site.header);
  const Text hb = profileCanonicalHash(text);
  if (strcmp(ha, hb))
    profileFail("two different functions are profiled under the name '%s' "
                "(%s, %s), and one profile file cannot hold both. Give them "
                "distinct names.",
                funcName, (const char *)ha, (const char *)hb);
}

// The kappa run's perturbation of a value of the host site `site`
// (DeviceProfiler.h poseidonPerturbed); the identity unless this run perturbs
// that site.
double __poseidon_perturb(int site, double v) {
  return site == kappa.site && kappa.eps != 0.0
             ? poseidonPerturbed(v, kappa.eps)
             : v;
}

float __poseidon_perturbf(int site, float v) {
  return (float)__poseidon_perturb(site, (double)v);
}

int __poseidon_seeds_output(int output) {
  return !seededOutput || seededOutput == output + 1;
}

void __poseidon_profile_written(const char *funcName) {
  requireNonNull(funcName, "__poseidon_profile_written", "function name");
  Guard guard(lock);
  siteNamed(funcName).writtenByDevice = true;
}

void __poseidon_log_entry(const char *funcName) {
  if (metricOnly)
    return;
  requireNonNull(funcName, "__poseidon_log_entry", "function name");
  Guard guard(lock);
  ++siteNamed(funcName).entries;
}

void __poseidon_log_grad(const char *funcName, size_t idx, double value,
                         double grad) {
  if (metricOnly)
    return;
  requireNonNull(funcName, "__poseidon_log_grad", "function name");

  Guard guard(lock);
  instructionAt(funcName, idx).updateGradient(value, grad);
}

void __poseidon_log_value(const char *funcName, size_t idx, double res,
                          size_t numOperands, double *operands) {
  if (metricOnly)
    return;
  requireNonNull(funcName, "__poseidon_log_value", "function name");

  Guard guard(lock);
  instructionAt(funcName, idx).updateValue(res, operands, numOperands);
}

} // extern "C"
