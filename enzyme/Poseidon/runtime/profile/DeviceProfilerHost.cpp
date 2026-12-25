//===- DeviceProfilerHost.cpp - host half of the GPU profiler -------------===//
//
//                             Enzyme Project
//
// Part of the Enzyme Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The host half of the GPU profiler: it allocates the tables the probes of
// every profiled device module record into (DeviceProfilerDevice.cu), writes
// each module's handles to them, and writes the profile at exit. Bitcode the
// plugin links into the host modules that use it (Support/HostRuntime.h), one
// for CUDA and one for HIP, it calls the program's own GPU runtime, with which
// the program's device modules are registered.
//
//===----------------------------------------------------------------------===//

#include "DeviceApi.h"
#include <algorithm>
#include <alloca.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>

#include "DeviceProfiler.h"
#include "ProfileFormat.h"
#include "ShadowTable.h"
#include "poseidon/poseidon.h"

using namespace poseidon;

static const char *profileDir;
// The process and the device the tables were set up in.
static pid_t g_process = 0;
static int g_device = -1;

// What every profiled device module's table holds, and the host shadows of
// those tables: one per translation unit, registered by that unit's module
// constructor, so each names the copy in its own device module.
static DeviceProfileTable g_table;
static Array<const void *> moduleTables;

// Held over each launch and what is read back of it: all launches share the
// traffic slots and the shadows. Also guards the module tables.
static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;

template <typename T> static T *zeroed(size_t n) {
  T *p = (T *)calloc(n, sizeof(T));
  if (!p)
    profileFail("out of memory.");
  return p;
}

// A device-side profiler abort (gpuTrap) poisons the context without failing
// the process, so the exit writer checks the context first and exits nonzero.
static void poseidonProfileExitCheck() {
  gpuError_t st = gpuDeviceSynchronize();
  if (st != gpuSuccess)
    profileFail("the profiled run ended with a %s error (%s). A device-side "
                "profiler abort leaves the context in this state (see the "
                "'[poseidon]' message above); the profile is "
                "incomplete and is NOT written.",
                POSEIDON_CUDA_OR_HIP("CUDA", "HIP"), gpuGetErrorString(st));
}

// Tells the host profiler which kernels this writer wrote a profile for.
extern "C" void __poseidon_profile_written(const char *funcName);

// The n elements at the device address `from`. The tables live until exit,
// so a copy that finds them gone means the program reset the device first.
template <typename T> static T *poseidonReadBack(const T *from, size_t n) {
  T *to = zeroed<T>(n);
  gpuError_t e = gpuMemcpy(to, from, n * sizeof(T), gpuMemcpyDeviceToHost);
  if (e != gpuSuccess)
    profileFail("the profile tables could not be read back at exit (%s). A "
                "program that resets the device before returning from main "
                "(cudaDeviceReset or hipDeviceReset) frees them; the profile "
                "is written at exit, so do not reset the device in a "
                "profiling run. The profile is NOT written.",
                gpuGetErrorString(e));
  return to;
}

namespace {
// The traffic of one array over every launch of a kernel site: the extents
// each launch touched, summed.
struct ArrayTraffic {
  unsigned long long loads = 0, stores = 0;
  unsigned long long loadBytes = 0, storeBytes = 0;
  unsigned widths = 0;

  ArrayTraffic &operator+=(const ArrayTraffic &o) {
    loads += o.loads;
    stores += o.stores;
    loadBytes += o.loadBytes;
    storeBytes += o.storeBytes;
    widths |= o.widths;
    return *this;
  }
};
} // namespace

// What the launches so far moved: POSEIDON_MAX_TRAFFIC_RECORDS per registry
// entry.
static ArrayTraffic *launchTraffic = nullptr;

namespace {
// The tables read back at exit, a row per registry entry.
struct ProfileTables {
  char *names, *statics;
  GPUProfileSlot *slots;
  uint32_t *grid, *block; // three per row
  unsigned long long *launches;

  char *name(int fi) { return names + (size_t)fi * POSEIDON_FUNCNAME_MAXLEN; }
  char *header(int fi) {
    return statics + (size_t)fi * POSEIDON_PROFILE_STATIC_MAXLEN;
  }
  GPUProfileSlot *slotsOf(int fi) {
    return slots + (size_t)fi * g_table.slotCount;
  }
  ArrayTraffic *traffic(int fi) {
    return launchTraffic + (size_t)fi * POSEIDON_MAX_TRAFFIC_RECORDS;
  }
};
} // namespace

static ProfileTables readBackTables() {
  const size_t n = (size_t)g_table.maxFuncs;
  ProfileTables t;
  t.names = poseidonReadBack(g_table.funcNames, n * POSEIDON_FUNCNAME_MAXLEN);
  t.slots = poseidonReadBack(g_table.slots, n * g_table.slotCount);
  t.statics = poseidonReadBack(g_table.staticByFunc,
                               n * POSEIDON_PROFILE_STATIC_MAXLEN);
  t.grid = poseidonReadBack(g_table.gridDimByFunc, n * 3);
  t.block = poseidonReadBack(g_table.blockDimByFunc, n * 3);
  t.launches = poseidonReadBack(g_table.launchCountByFunc, n);
  return t;
}

// Folds row `from` into row `to`: every field is a commutative reduction of
// what the probes record.
static void mergeRow(ProfileTables &t, int to, int from) {
  for (size_t i = 0; i < g_table.slotCount; i++) {
    GPUProfileSlot &a = t.slotsOf(to)[i];
    const GPUProfileSlot &b = t.slotsOf(from)[i];
    a.minRes = std::max(a.minRes, b.minRes);
    a.maxRes = std::max(a.maxRes, b.maxRes);
    for (int j = 0; j < POSEIDON_MAX_OPERANDS; j++) {
      a.minOperands[j] = std::max(a.minOperands[j], b.minOperands[j]);
      a.maxOperands[j] = std::max(a.maxOperands[j], b.maxOperands[j]);
      a.minMagOperands[j] = std::max(a.minMagOperands[j], b.minMagOperands[j]);
    }
    a.sumGrad += b.sumGrad;
    a.sumAbsGrad += b.sumAbsGrad;
    a.sumSens += b.sumSens;
    a.sumSqGrad += b.sumSqGrad;
    a.sumSqSens += b.sumSqSens;
    a.sumSqSensSubnormal += b.sumSqSensSubnormal;
    a.exec += b.exec;
    a.numOperands = std::max(a.numOperands, b.numOperands);
  }
  for (int d = 0; d < 3; d++) {
    t.grid[to * 3 + d] = std::max(t.grid[to * 3 + d], t.grid[from * 3 + d]);
    t.block[to * 3 + d] = std::max(t.block[to * 3 + d], t.block[from * 3 + d]);
  }
  t.launches[to] += t.launches[from];
  for (int r = 0; r < POSEIDON_MAX_TRAFFIC_RECORDS; ++r)
    t.traffic(to)[r] += t.traffic(from)[r];
  if (t.header(to)[0] == '\0')
    memcpy(t.header(to), t.header(from), POSEIDON_PROFILE_STATIC_MAXLEN);
}

// A function compiled into several device modules (an inline device function
// called from kernels of two translation units) has one row per module that
// ran it; its record is all of them, as with one device copy. Merged rows lose
// their name.
static void mergeModuleCopies(ProfileTables &t) {
  for (int fi = 0; fi < g_table.maxFuncs; ++fi) {
    char *name = t.name(fi);
    int to = 0;
    while (strcmp(t.name(to), name))
      ++to;
    if (name[0] == '\0' || to == fi)
      continue;
    // Two functions of one name (a static kernel, or a lambda of a static
    // function, in two units) cannot share one profile file.
    const Text ha = profileCanonicalHash(t.header(to));
    const Text hb = profileCanonicalHash(t.header(fi));
    if (*ha && *hb && strcmp(ha, hb))
      profileFail("two different functions were profiled under the name '%s' "
                  "in two device modules (%s, %s), and one profile file "
                  "cannot hold both. Give them distinct names. The profile is "
                  "NOT written.",
                  name, (const char *)ha, (const char *)hb);
    mergeRow(t, to, fi);
    name[0] = '\0';
  }
}

// Writes the profile of row `fi`: its launch geometry, its static header lines
// and the record of every slot that executed.
static void writeRow(ProfileTables &t, int fi) {
  const char *funcName = t.name(fi);
  ProfileOutput out(Text("%s/%s%s", profileDir, funcName, kProfileFileSuffix),
                    funcName);
  const uint32_t *block = &t.block[fi * 3], *grid = &t.grid[fi * 3];
  fprintf(out, "%s = %u %u %u\n", kProfileKeyMaxBlockDims, block[0], block[1],
          block[2]);
  fprintf(out, "%s = %u %u %u\n", kProfileKeyMaxGridDims, grid[0], grid[1],
          grid[2]);
  fprintf(out, "%s = %llu\n", kProfileKeyLaunchCount, t.launches[fi]);
  // Compile-time static data, already newline-terminated header lines.
  fputs(t.header(fi), out);
  for (int r = 0; r < POSEIDON_MAX_TRAFFIC_RECORDS; ++r) {
    const ArrayTraffic &a = t.traffic(fi)[r];
    if (!a.loads && !a.stores)
      continue;
    unsigned width =
        __builtin_popcount(a.widths) == 1 ? 1u << __builtin_ctz(a.widths) : 0;
    fprintf(out, "%s = %d %u %llu %llu %llu %llu\n", kProfileKeyTraffic, r,
            width, a.loads, a.stores, a.loadBytes, a.storeBytes);
  }
  const GPUProfileSlot *slots = t.slotsOf(fi);
  const auto records =
      std::count_if(slots, slots + g_table.slotCount,
                    [](const GPUProfileSlot &slot) { return slot.exec != 0; });
  fprintf(out, "%s = %zu\n", kProfileKeyRecords, (size_t)records);
  for (size_t i = 0; i < g_table.slotCount; i++) {
    const GPUProfileSlot &slot = slots[i];
    if (slot.exec == 0)
      continue;
    if (slot.numOperands > POSEIDON_MAX_OPERANDS)
      profileFail("slot %zu of %s records %u operands, more than the %d a "
                  "device profile holds (POSEIDON_MAX_OPERANDS). The profile "
                  "is NOT written.",
                  i, funcName, slot.numOperands, POSEIDON_MAX_OPERANDS);
    ProfileRecord r;
    r.minRes = orderedUint64ToDoubleMin(slot.minRes);
    r.maxRes = orderedUint64ToDouble(slot.maxRes);
    r.sumSens = slot.sumSens;
    r.sumGrad = slot.sumGrad;
    r.sumAbsGrad = slot.sumAbsGrad;
    r.sumSqGrad = slot.sumSqGrad;
    r.sumSqSens = slot.sumSqSens;
    r.sumSqSensSubnormal = slot.sumSqSensSubnormal;
    r.exec = slot.exec;
    ProfileRecord::Operand operands[POSEIDON_MAX_OPERANDS];
    r.numOperands = slot.numOperands;
    r.operands = operands;
    for (uint32_t j = 0; j < slot.numOperands; j++) {
      operands[j].min = orderedUint64ToDoubleMin(slot.minOperands[j]);
      operands[j].max = orderedUint64ToDouble(slot.maxOperands[j]);
      // Stored 0 is never written (doubleToOrderedUint64Min).
      operands[j].minMag =
          slot.minMagOperands[j] == 0
              ? 0.0
              : orderedUint64ToDoubleMin(slot.minMagOperands[j]);
    }
    writeProfileRecord(out, i, r);
  }
}

static void writeDeviceProfiles() {
  // A forked child has the handler, and no device.
  if (getpid() != g_process)
    return;
  Guard guard(lock);
  poseidonProfileExitCheck();
  // A kappa run, or a program that profiled no kernel, has no tables.
  if (!g_table.slots)
    return;
  ProfileTables t = readBackTables();
  mergeModuleCopies(t);
  profileMkdirP(profileDir);
  for (int fi = 0; fi < g_table.maxFuncs; ++fi) {
    const char *funcName = t.name(fi);
    if (funcName[0] == '\0')
      continue;
    writeRow(t, fi);
    __poseidon_profile_written(funcName);
  }
}

static bool g_deviceInitDone = false;
static size_t g_heapBytes = 0;

static void poseidonBindModule(const void *table) {
  POSEIDON_GPU_CHECK(gpuMemcpyToSymbol(table, &g_table, sizeof(g_table)));
}

// Allocates the tables of `functions` profiled functions of up to `slots`
// probes each up front, as device code cannot allocate. Zero is the initial
// state of every field: a free registry entry, and no value of a record (see
// doubleToOrderedUint64Min).
static void allocateTables(size_t functions, size_t slots) {
  const auto allocate = [&](auto *&field, size_t n) {
    void *p = nullptr;
    const size_t bytes = n * sizeof(*field);
    const gpuError_t e = gpuMalloc(&p, bytes);
    if (e != gpuSuccess)
      fatal("allocating %zu bytes for the profile tables of %zu profiled "
            "functions of up to %zu probes each failed (%s).",
            bytes, functions, slots, gpuGetErrorString(e));
    POSEIDON_GPU_CHECK(gpuMemset(p, 0, bytes));
    field = (std::remove_reference_t<decltype(field)>)p;
  };
  g_table.maxFuncs = (int)functions;
  g_table.slotCount = slots;
  allocate(g_table.funcReg, functions);
  allocate(g_table.funcNames, functions * POSEIDON_FUNCNAME_MAXLEN);
  allocate(g_table.gridDimByFunc, functions * 3);
  allocate(g_table.blockDimByFunc, functions * 3);
  allocate(g_table.launchCountByFunc, functions);
  allocate(g_table.staticByFunc, functions * POSEIDON_PROFILE_STATIC_MAXLEN);
  allocate(g_table.slots, functions * slots);
  allocate(g_table.traffic, functions * POSEIDON_MAX_TRAFFIC_RECORDS);
  allocate(g_table.trafficFunc, 1);
  launchTraffic =
      zeroed<ArrayTraffic>(functions * POSEIDON_MAX_TRAFFIC_RECORDS);
}

// What the registered device modules profile: the tables hold the sum of
// their profiled functions, each with as many slots as the largest needs.
static size_t g_registeredFunctions = 0;
static size_t g_registeredSlots = 0;

// Called by the module constructor of every translation unit whose device
// code was compiled for profile generation, with the number of functions that
// module profiles and the probes the largest of them holds. A unit loaded
// after main started is bound to the tables already allocated, which it must
// fit.
extern "C" void POSEIDON_PROFILE_REGISTER_MODULE(const void *table,
                                                 unsigned functions,
                                                 unsigned slots) {
  Guard guard(lock);
  moduleTables.push(table);
  g_registeredFunctions += functions;
  g_registeredSlots = std::max<size_t>(g_registeredSlots, slots);
  if (!g_deviceInitDone)
    return;
  if (!g_table.metricOnly &&
      (g_registeredFunctions > (size_t)g_table.maxFuncs ||
       g_registeredSlots > g_table.slotCount))
    profileFail("a device module loaded after main started profiles %u "
                "function(s) of up to %u probes, which the profile tables "
                "sized for the modules registered before main do not hold. "
                "Link the module into the program instead of loading it.",
                functions, slots);
  poseidonBindModule(table);
}

// Allocates the tables and binds every registered module to them. Idempotent;
// called with the lock held.
static void initDevice() {
  if (g_deviceInitDone)
    return;
  g_deviceInitDone = true;

  profileDir = strdup(profileDirectory());
  g_process = getpid();
  POSEIDON_GPU_CHECK(gpuGetDevice(&g_device));

  // A profiled kernel's reverse pass caches what it cannot recompute in the
  // device heap, which CUDA sizes at 8 MiB and an application sizes for its
  // own kernels. It can only be resized before the first kernel that
  // allocates, so it is raised here, and never lowered.
  const size_t heapBytes =
      profileEnvPositive("POSEIDON_PROFILE_HEAP_MB", POSEIDON_DEFAULT_HEAP_MB)
      << 20;
  POSEIDON_GPU_CHECK(gpuDeviceGetLimit(&g_heapBytes, gpuLimitMallocHeapSize));
  if (g_heapBytes < heapBytes) {
    gpuError_t e = gpuDeviceSetLimit(gpuLimitMallocHeapSize, heapBytes);
    if (e != gpuSuccess)
      profileFail("reserving %zu MiB of device heap for the profiled kernels' "
                  "reverse passes failed (%s); set POSEIDON_PROFILE_HEAP_MB to "
                  "what the device can spare.",
                  heapBytes >> 20, gpuGetErrorString(e));
    g_heapBytes = heapBytes;
  }

  // A run of the condition-number measurement reports only the metric, and
  // the tables would cost each of the runs sharing the device their memory.
  g_table.seededOutput = profileSeededOutput();
  g_table.metricOnly = profileIsKappaChild();
  if (!g_table.metricOnly)
    allocateTables(std::max<size_t>(g_registeredFunctions, 1),
                   std::max<size_t>(g_registeredSlots, 1));

  const KappaPerturbation kappa = profileKappaPerturbation();
  g_table.kappaSite = kappa.site;
  g_table.kappaEps = kappa.eps;
  if (kappa.site >= 0)
    report("perturbing site %d (eps=%g)", kappa.site, kappa.eps);

  for (const void *table : moduleTables)
    poseidonBindModule(table);
  POSEIDON_GPU_CHECK(gpuDeviceSynchronize());
  // atexit handlers run in reverse registration order, and the CUDA runtime
  // registers its own teardown when it is first initialized above, so the
  // writer runs before the driver shuts down.
  atexit(writeDeviceProfiles);
}

// Called at the top of main where the unit that defines it is a CUDA or HIP
// one, and else by the first profiled launch: a static constructor can run
// before the device modules are registered.
extern "C" void __poseidon_profile_init_device() {
  Guard guard(lock);
  initDevice();
}

// ---------------------------------------------------------------------------
// Profile-generation launches
//
// A profiled kernel's reverse pass takes one shadow buffer per pointer
// argument; __poseidon_launch_profiled sizes, allocates and seeds them.
// ---------------------------------------------------------------------------

namespace {
// Shadows are zeroed and seeded on the stream of the launch that takes them,
// so that the launch sees them ready whatever stream it runs on.
struct DeviceShadowOps {
  static void *allocZeroed(size_t bytes, const char *, void *stream) {
    void *p = nullptr;
    POSEIDON_GPU_CHECK(gpuMalloc(&p, bytes));
    POSEIDON_GPU_CHECK(gpuMemsetAsync(p, 0, bytes, (gpuStream_t)stream));
    return p;
  }
  static void free(void *p) { POSEIDON_GPU_CHECK(gpuFree(p)); }
  // A zero adjoint propagates zero through the whole reverse pass, so the
  // site's outputs carry the seed.
  template <typename T> static void fillSeed(T *p, size_t n, void *stream) {
    const size_t part = std::min<size_t>(n, 1 << 20);
    T *seeds = zeroed<T>(part);
    for (size_t at = 0; at < n; at += part) {
      const size_t count = std::min(part, n - at);
      for (size_t i = 0; i < count; ++i)
        seeds[i] = T(outputSeed(at + i));
      POSEIDON_GPU_CHECK(gpuMemcpyAsync(p + at, seeds, count * sizeof(T),
                                        gpuMemcpyHostToDevice,
                                        (gpuStream_t)stream));
      POSEIDON_GPU_CHECK(gpuStreamSynchronize((gpuStream_t)stream));
    }
    ::free(seeds);
  }
};
} // namespace

#ifndef POSEIDON_HIP
// An entry point of the driver, taken this way rather than by linking libcuda,
// so that a profile-generation build needs no extra library on its link line.
template <typename F> static void findDriverEntry(F *&entry, const char *name) {
  if (entry)
    return;
  void *fn = nullptr;
  cudaError_t e = cudaGetDriverEntryPoint(name, &fn, cudaEnableDefault);
  if (e != cudaSuccess || !fn)
    fatal("%s is not available (%s); a profiled kernel's buffers cannot be "
          "determined.",
          name, cudaGetErrorString(e));
  entry = (F *)fn;
}
#endif

// The allocation a device pointer points into, and the number the driver gives
// it, which no other allocation of the process has.
static void poseidonAllocRange(void *p, void *&base, size_t &size,
                               uint64_t &object) {
  object = 0;
#ifdef POSEIDON_HIP
  hipError_t e = hipMemGetAddressRange(&base, &size, p);
  if (e == hipSuccess)
    e = hipPointerGetAttribute(&object, HIP_POINTER_ATTRIBUTE_BUFFER_ID, p);
  if (e != hipSuccess)
    fatal("the HIP runtime does not know the allocation (%s) of the device "
          "pointer %p passed to a profiled kernel. Only allocations the HIP "
          "allocator owns can be shadowed.",
          hipGetErrorString(e), p);
#else
  static int (*getRange)(unsigned long long *, size_t *, unsigned long long);
  static int (*getAttribute)(void *, int, unsigned long long);
  findDriverEntry(getRange, "cuMemGetAddressRange");
  findDriverEntry(getAttribute, "cuPointerGetAttribute");
  constexpr int bufferId = 7; // CU_POINTER_ATTRIBUTE_BUFFER_ID
  const auto address = (unsigned long long)(uintptr_t)p;
  unsigned long long b = 0;
  int rc = getRange(&b, &size, address);
  if (rc == 0)
    rc = getAttribute(&object, bufferId, address);
  if (rc != 0)
    fatal("the CUDA driver does not know the allocation (error %d) of the "
          "device pointer %p passed to a profiled kernel. Only allocations the "
          "CUDA allocator owns can be shadowed.",
          rc, p);
  base = (void *)(uintptr_t)b;
#endif
}

// Adds the extents the launch that just finished touched to its function's
// traffic records, and clears them for the next launch.
static void foldLaunchTraffic() {
  if (!g_table.trafficFunc)
    return;
  int fi1 = 0;
  POSEIDON_GPU_CHECK(
      gpuMemcpy(&fi1, g_table.trafficFunc, sizeof(int), gpuMemcpyDeviceToHost));
  if (!fi1)
    return;
  const int fi = fi1 - 1;
  GPUTrafficSlot *dev =
      g_table.traffic + (size_t)fi * POSEIDON_MAX_TRAFFIC_RECORDS;
  GPUTrafficSlot launch[POSEIDON_MAX_TRAFFIC_RECORDS];
  POSEIDON_GPU_CHECK(
      gpuMemcpy(launch, dev, sizeof(launch), gpuMemcpyDeviceToHost));
  POSEIDON_GPU_CHECK(gpuMemset(dev, 0, sizeof(launch)));
  POSEIDON_GPU_CHECK(gpuMemset(g_table.trafficFunc, 0, sizeof(int)));
  ArrayTraffic *total =
      launchTraffic + (size_t)fi * POSEIDON_MAX_TRAFFIC_RECORDS;
  for (int r = 0; r < POSEIDON_MAX_TRAFFIC_RECORDS; ++r) {
    const GPUTrafficSlot &l = launch[r];
    ArrayTraffic a;
    a.loads = l.loads;
    a.stores = l.stores;
    if (l.loads)
      a.loadBytes = l.loadHigh - ~l.loadLow;
    if (l.stores)
      a.storeBytes = l.storeHigh - ~l.storeLow;
    a.widths = l.widths;
    total[r] += a;
  }
}

// A profiled kernel's launch with the shadows of its pointer arguments
// (ShadowTable).
extern "C" void
POSEIDON_LAUNCH_PROFILED(const void *func, int site, const unsigned *grid,
                         const unsigned *block, size_t shmem, void *stream,
                         int nargs, void **args, int nptr, const int *ptrIdx,
                         const int *ptrOff, const int *seedWidth) {
  Guard guard(lock);
  initDevice();
  int device = -1;
  POSEIDON_GPU_CHECK(gpuGetDevice(&device));
  if (device != g_device)
    profileFail("site %d is launched on device %d, and the profile tables "
                "were set up on device %d; profile generation supports one "
                "device per process, so profile on one device.",
                site, device, g_device);
  using Shadows = ShadowTable<DeviceShadowOps>;
  auto **full = (void **)alloca((nargs + nptr) * sizeof(void *));
  auto **shadow = (void **)alloca(nptr * sizeof(void *));
  auto *at = (Shadows::Pointer *)alloca(nptr * sizeof(Shadows::Pointer));
  std::copy_n(args, nargs, full);
  int output = 0;
  for (int k = 0; k < nptr; ++k) {
    const bool seeds = seedWidth[k] && (++output == g_table.seededOutput ||
                                        !g_table.seededOutput);
    at[k] = {};
    full[nargs + k] = &shadow[k];
    // A pointer argument, or a pointer field of an aggregate argument (the
    // captures of a lambda the kernel takes by value).
    void *p = *(void **)((char *)args[ptrIdx[k]] + ptrOff[k]);
    if (!p)
      continue;
    void *base;
    size_t size;
    uint64_t object;
    poseidonAllocRange(p, base, size, object);
    at[k] = {(uintptr_t)base, size, object, (uintptr_t)p - (uintptr_t)base,
             seeds ? seedWidth[k] : 0};
  }
  Shadows::get().shadowsOf(at, (size_t)nptr, site, "a profiled kernel", stream,
                           shadow);

  dim3 g(grid[0], grid[1], grid[2]);
  dim3 b(block[0], block[1], block[2]);
  // The reverse pass needs a shadow of the kernel's dynamic shared memory too,
  // and Enzyme places it directly after the primal block.
  gpuError_t e =
      gpuLaunchKernel(func, g, b, full, shmem * 2, (gpuStream_t)stream);
  if (e == gpuSuccess)
    e = gpuStreamSynchronize((gpuStream_t)stream);
  if (e != gpuSuccess)
    profileFail("the profiled launch of site %d failed (%s). The profile is "
                "incomplete and is NOT written. A reverse pass that outgrows "
                "the device heap (%zu MiB, POSEIDON_PROFILE_HEAP_MB) faults "
                "this way too.",
                site, gpuGetErrorString(e), g_heapBytes >> 20);
  foldLaunchTraffic();
}
