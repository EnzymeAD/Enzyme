//===- poseidon-kappa.cpp - measure a profiling run's condition numbers ---===//
//
//                             Enzyme Project
//
// Part of the Enzyme Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// poseidon-kappa -- <program> [args...]
//
// Runs a profile-generation build of a program that calls poseidon_metric,
// then measures the condition number of that metric at each site the run
// executed: how far the metric moves when the site is computed at a relative
// precision eps. It runs the program once more unperturbed, for the noise
// floor, and once per site and eps of POSEIDON_KAPPA_LADDER, each in a scratch
// directory of its own, and writes each site's condition number into its
// profile (Kappa and KappaMark).
//
// The profiling run is the program's: it gets this process's standard streams,
// and its exit status is this tool's, unless the measurement fails, which
// exits 1. The scratch directories are removed before the tool returns; a
// signal that ends it leaves them. The profiling run lists the sites to
// measure, and the directory it wrote its metric to, in the file
// POSEIDON_KAPPA_SITES names; a run of the measurement has POSEIDON_KAPPA=child
// and POSEIDON_KAPPA_SITE / POSEIDON_KAPPA_EPS, and writes its metric alone
// (Profiler.cpp).
//
//===----------------------------------------------------------------------===//

#include "runtime/profile/ProfileFormat.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <ftw.h>
#include <iostream>
#include <limits>
#include <map>
#include <optional>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <utility>
#include <vector>

extern char **environ;

using namespace poseidon;

namespace {

// The program and its arguments.
std::vector<std::string> Program;

// Runs the program with `extra` added to the environment, its output in `log`
// when one is given. Returns its exit status, 128 + the signal that ended it,
// or -1 if it could not be started.
int runProgram(const std::vector<std::string> &extra, const std::string &log) {
  std::vector<std::string> keys;
  for (const std::string &kv : extra)
    keys.push_back(kv.substr(0, kv.find('=') + 1));
  std::vector<std::string> env;
  for (char **e = environ; *e; ++e) {
    bool shadowed = false;
    for (const std::string &k : keys)
      shadowed |= strncmp(*e, k.c_str(), k.size()) == 0;
    if (!shadowed)
      env.push_back(*e);
  }
  for (const std::string &kv : extra)
    env.push_back(kv);
  std::vector<char *> envp;
  for (std::string &kv : env)
    envp.push_back(&kv[0]);
  envp.push_back(nullptr);
  std::vector<char *> argv;
  for (std::string &a : Program)
    argv.push_back(&a[0]);
  argv.push_back(nullptr);

  fflush(nullptr);
  pid_t pid = fork();
  if (pid < 0)
    return -1;
  if (pid == 0) {
    if (!log.empty()) {
      int fd = open(log.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
      if (fd >= 0) {
        dup2(fd, 1);
        dup2(fd, 2);
        close(fd);
      }
    }
    environ = envp.data();
    execvp(argv[0], argv.data());
    fprintf(stderr, "poseidon-kappa: cannot run %s: %s\n", argv[0],
            strerror(errno));
    _exit(127);
  }
  int status = 0;
  if (waitpid(pid, &status, 0) < 0)
    return -1;
  return WIFEXITED(status) ? WEXITSTATUS(status) : 128 + WTERMSIG(status);
}

// The metric a run wrote into `dir`; false for none or one that does not parse.
bool readMetric(const std::string &dir, std::string &name, double &value) {
  std::ifstream in(dir + "/" + kProfileMetricFile);
  std::string line;
  if (!std::getline(in, line))
    return false;
  const size_t at = line.rfind(' ');
  if (at == std::string::npos)
    return false;
  const char *field = line.c_str() + at + 1;
  char *end = nullptr;
  value = strtod(field, &end);
  name = line.substr(0, at);
  return end != field && *end == '\0';
}

// The sites the profiling run listed to measure in the file
// POSEIDON_KAPPA_SITES names: the directory it wrote its profiles and metric to
// on the first line, then "<site id> <profile path>" per site.
struct KappaSiteList {
  std::string dir;
  std::map<int, std::string> sites;
};

// False when the run wrote no list to `path`.
bool readKappaSites(const std::string &path, KappaSiteList &list) {
  std::ifstream in(path);
  if (!std::getline(in, list.dir))
    return false;
  int site;
  std::string profile;
  while (in >> site && std::getline(in >> std::ws, profile))
    list.sites.emplace(site, profile);
  return true;
}

// A scratch directory, removed with everything in it when it goes out of
// scope, as llvm::FileRemover removes a file.
class ScratchDir {
public:
  explicit ScratchDir(std::string path) : path(std::move(path)) {}
  ScratchDir(const ScratchDir &) = delete;
  ScratchDir &operator=(const ScratchDir &) = delete;
  ~ScratchDir() { nftw(path.c_str(), removeEntry, 16, FTW_DEPTH | FTW_PHYS); }
  const std::string &get() const { return path; }

private:
  static int removeEntry(const char *entry, const struct stat *, int,
                         struct FTW *) {
    std::remove(entry);
    return 0;
  }
  std::string path;
};

enum class Outcome { WithinNoise, Resolved, Diverged };

// The run of a site at one step: whether the metric's response rose above the
// noise floor, and the slope it gives.
struct Step {
  Outcome outcome;
  double slope;
};

struct ConditionNumber {
  double kappa;
  const char *mark;
};

// Two slopes within this factor of each other agree.
constexpr double kSlopeAgreement = 2.0;

// The condition number that the runs of a site at `steps`, smallest first,
// measured. A step within the noise says nothing, and a site with no other has
// none (below-noise). Nor has one that diverges at the smallest that says
// something (diverged). Else it is the first slope that the next one agrees
// with (ok). Where no two do, it is the first slope: nonlinear, unless it is
// the only one because the site diverges above it.
ConditionNumber decide(const std::vector<Step> &steps) {
  std::vector<double> slopes;
  bool diverged = false;
  for (const Step &step : steps) {
    if (step.outcome == Outcome::Resolved)
      slopes.push_back(step.slope);
    diverged |= step.outcome == Outcome::Diverged;
    if (diverged && slopes.empty())
      return {std::numeric_limits<double>::infinity(), kProfileKappaDiverged};
  }
  if (slopes.empty())
    return {0.0, kProfileKappaBelowNoise};
  for (size_t i = 0; i + 1 < slopes.size(); ++i) {
    const auto [lo, hi] = std::minmax(slopes[i], slopes[i + 1]);
    if (hi <= kSlopeAgreement * lo)
      return {slopes[i], kProfileKappaOk};
  }
  return {slopes.front(), slopes.size() == 1 && diverged
                              ? kProfileKappaOk
                              : kProfileKappaNonlinear};
}

std::vector<std::string> childEnv(const std::string &dir) {
  return {"POSEIDON_KAPPA=child", "POSEIDON_PROFILE_DIR=" + dir};
}

// A response this many times the noise floor is the site's, not noise.
constexpr double kAboveNoise = 4.0;

// The runs of `site` at each eps of `ladder`; the metric of the unperturbed run
// is m0.
std::vector<Step> measureSite(const std::string &tmp, int site,
                              const Array<double> &ladder, double m0,
                              double noise) {
  std::vector<Step> steps;
  for (double eps : ladder) {
    const std::string d = tmp + "/site" + std::to_string(site) + "_step" +
                          std::to_string(steps.size());
    profileMkdirP(d.c_str());
    std::vector<std::string> env = childEnv(d);
    env.push_back("POSEIDON_KAPPA_SITE=" + std::to_string(site));
    char epsVar[64];
    std::snprintf(epsVar, sizeof(epsVar), "POSEIDON_KAPPA_EPS=%.17g", eps);
    env.push_back(epsVar);
    const int rc = runProgram(env, d + "/run.log");
    std::string metric;
    double mk = 0.0;
    if (rc != 0 || !readMetric(d, metric, mk) || !std::isfinite(mk)) {
      fprintf(stderr, "    eps=%-8g DIVERGED (exit %d)\n", eps, rc);
      steps.push_back({Outcome::Diverged, 0.0});
      continue;
    }
    const double resp = std::fabs(mk - m0);
    const double kappa = m0 != 0.0 ? resp / (eps * std::fabs(m0)) : resp / eps;
    const bool over = resp > kAboveNoise * noise;
    fprintf(stderr,
            "    eps=%-8g metric=%-24.17g response=%-12.4e kappa=%-12.4e %s\n",
            eps, mk, resp, kappa, over ? "above noise" : "within noise");
    steps.push_back({over ? Outcome::Resolved : Outcome::WithinNoise, kappa});
  }
  return steps;
}

// Whether a response can be measured from the metric `m` of an unperturbed run;
// says so if not.
bool isBaseline(double m) {
  if (std::isfinite(m))
    return true;
  fprintf(stderr,
          "poseidon-kappa: error: the metric of an unperturbed run is %g, so "
          "no condition number can be measured\n",
          m);
  return false;
}

// The condition number of the metric m0 named `metric` at each of `sites`; the
// scratch directories go under `tmp`. None, with the reason on stderr, if the
// second unperturbed run gives no noise floor.
std::optional<std::map<int, ConditionNumber>>
measure(const std::string &tmp, const std::map<int, std::string> &sites,
        const Array<double> &ladder, const std::string &metric, double m0) {
  const std::string base2 = tmp + "/baseline2";
  profileMkdirP(base2.c_str());
  fprintf(stderr, "[poseidon] baseline run 2 -> noise floor\n");
  std::string metric2;
  double m2 = 0.0;
  const int rc = runProgram(childEnv(base2), base2 + "/run.log");
  if (rc != 0 || !readMetric(base2, metric2, m2)) {
    fprintf(stderr,
            "poseidon-kappa: error: the second unperturbed run (exit %d) wrote "
            "no metric; its output follows\n",
            rc);
    if (std::ifstream log(base2 + "/run.log"); log)
      std::cerr << log.rdbuf();
    return std::nullopt;
  }
  if (!isBaseline(m2))
    return std::nullopt;
  const double noise = std::fabs(m2 - m0);
  fprintf(stderr, "[poseidon] metric %s = %.17g and %.17g; noise floor %.6e\n",
          metric.c_str(), m0, m2, noise);

  std::map<int, ConditionNumber> result;
  for (const auto &[site, path] : sites) {
    fprintf(stderr, "[poseidon] site %d (%s)\n", site, path.c_str());
    const std::vector<Step> steps = measureSite(tmp, site, ladder, m0, noise);
    const ConditionNumber measured = decide(steps);
    result[site] = measured;
    const bool divergesAbove =
        std::isfinite(measured.kappa) &&
        std::any_of(steps.begin(), steps.end(), [](const Step &step) {
          return step.outcome == Outcome::Diverged;
        });
    fprintf(stderr, "    -> Kappa = %.6e  (%s)%s\n", measured.kappa,
            measured.mark, divergesAbove ? "  diverges above" : "");
  }
  return result;
}

} // namespace

int main(int argc, char **argv) {
  int First = 1;
  if (First < argc && !strcmp(argv[First], "--"))
    ++First;
  if (First >= argc || argv[First][0] == '-') {
    fprintf(stderr,
            "usage: poseidon-kappa -- <program> [args...]\n"
            "Runs a profile-generation build, then runs it again to measure "
            "each site's\ncondition number against the metric it declares "
            "with poseidon_metric, and\nwrites them into its profiles. That "
            "takes 1 + <sites> x\n<steps> more runs, at the perturbation steps "
            "POSEIDON_KAPPA_LADDER lists\n(default 1e-8,1e-6,1e-4).\n");
    return 2;
  }
  Program.assign(argv + First, argv + argc);
  const Array<double> ladder = profileKappaLadder();

  const char *tmpdir = getenv("TMPDIR");
  std::string tmpl = std::string(tmpdir && *tmpdir ? tmpdir : "/tmp") +
                     "/poseidon_kappa_XXXXXX";
  if (!mkdtemp(&tmpl[0])) {
    fprintf(stderr,
            "poseidon-kappa: cannot create a scratch directory in %s: "
            "%s\n",
            tmpl.c_str(), strerror(errno));
    return 1;
  }
  std::optional<ScratchDir> scratch(std::in_place, tmpl);
  const std::string &tmp = scratch->get();
  const std::string siteList = tmp + "/sites";

  const auto profileStart = std::chrono::steady_clock::now();
  const int status = runProgram({"POSEIDON_KAPPA_SITES=" + siteList}, "");
  const std::chrono::duration<double> profileRun =
      std::chrono::steady_clock::now() - profileStart;
  // A program that failed has nothing to measure, and one that declared no
  // metric or executed fewer than two sites lists none.
  KappaSiteList list;
  if (status != 0 || !readKappaSites(siteList, list))
    return status;
  const std::map<int, std::string> &sites = list.sites;
  double m0 = 0.0;
  std::string metric;
  if (!readMetric(list.dir, metric, m0)) {
    fprintf(stderr,
            "poseidon-kappa: error: the profiling run listed %zu sites to "
            "measure and wrote no readable metric to %s/%s\n",
            sites.size(), list.dir.c_str(), kProfileMetricFile);
    return 1;
  }
  if (!isBaseline(m0))
    return 1;

  const size_t runs = 1 + sites.size() * ladder.size;
  fprintf(stderr,
          "[poseidon] measuring the condition numbers of metric \"%s\" at %zu "
          "sites: %zu more runs of this program (run it without "
          "poseidon-kappa to skip)\n",
          metric.c_str(), sites.size(), runs);
  const auto measureStart = std::chrono::steady_clock::now();
  const auto kappas = measure(tmp, sites, ladder, metric, m0);
  if (!kappas)
    return 1;
  const std::chrono::duration<double> measured =
      std::chrono::steady_clock::now() - measureStart;
  // A profile that cannot be written ends the process.
  scratch.reset();
  fprintf(stderr,
          "[poseidon] site       kappa            mark          profile\n");
  for (const auto &[site, result] : *kappas) {
    const auto &[kappa, mark] = result;
    const std::string &path = sites.at(site);
    profileReplaceKappa(path.c_str(),
                        Text("%s = %.17g\n%s = %s\n", kProfileKeyKappa, kappa,
                             kProfileKeyKappaMark, mark));
    fprintf(stderr, "[poseidon] %-10d %-16.6e %-13s %s\n", site, kappa, mark,
            path.c_str());
  }
  fprintf(stderr, "[poseidon] profile run: %.2f s\n", profileRun.count());
  fprintf(stderr, "[poseidon] condition-number measurement: %zu runs, %.2f s\n",
          runs, measured.count());
  return 0;
}
