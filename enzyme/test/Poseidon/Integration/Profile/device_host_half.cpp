// REQUIRES: cuda-toolkit
// RUN: rm -rf %t && mkdir %t
// RUN: %clang++ -O1 -I%poseidon_profile_inc %loadClangEnzyme -mllvm -poseidon-profile-generate %s -o %t/run
// RUN: env POSEIDON_PROFILE_DIR=%t/prof %t/run | FileCheck --check-prefix=LAUNCH %s
// RUN: ls %t/prof | FileCheck --check-prefix=FILES %s
// RUN: FileCheck --check-prefix=PROF %s < %t/prof/k.fpprofile
// RUN: env POSEIDON_PROFILE_DIR=%t/clash CLASH=1 not %t/run 2>&1 | FileCheck --check-prefix=CLASH %s
// RUN: env POSEIDON_PROFILE_DIR=%t/late %t/run threads | FileCheck --check-prefix=LATE %s
// RUN: FileCheck --check-prefix=THREADS %s < %t/late/k.fpprofile

// The host half of the device profiler, which the plugin links into the host
// modules of a CUDA program, on a runtime whose device memory is the host's:
// the shadows of a launch (an output's carries its seed once, in the element
// type it is written in, at the pointer's offset, and so does that of a buffer
// allocated where another was freed), the traffic folded over the launches, and the profile of a function that two device modules hold a copy
// of, unless the two were compiled from different code. A program whose main is
// in a C++ unit sets the tables up at its first launch, and threads that launch
// at the same time lose no traffic. A child forked by the program exits as it
// does without the profiler.

#include "DeviceProfiler.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>

struct dim3 {
  unsigned x, y, z;
};

static std::mutex lock;
struct Allocation {
  size_t bytes;
  unsigned long long id;
};
static std::map<char *, Allocation> allocations;
static DeviceProfileTable modules[2];
static int launches;
static bool forked;

// What the probes of one launch of module `m`'s copy of k record.
static void probes(int m, double value) {
  const DeviceProfileTable &t = modules[m];
  strcpy(t.funcNames + m * POSEIDON_FUNCNAME_MAXLEN, "k");
  snprintf(t.staticByFunc + m * POSEIDON_PROFILE_STATIC_MAXLEN, 64,
           "SiteId = 3\nCanonicalHash = %d\n", m && getenv("CLASH") ? 2 : 1);
  t.launchCountByFunc[m] += 1;
  t.gridDimByFunc[3 * m] = 4 + m;
  t.blockDimByFunc[3 * m] = 64;
  GPUProfileSlot &s = t.slots[m * t.slotCount + 1];
  s.minRes = std::max(s.minRes, doubleToOrderedUint64Min(value));
  s.maxRes = std::max(s.maxRes, doubleToOrderedUint64(value));
  s.minOperands[0] = s.minRes;
  s.maxOperands[0] = s.maxRes;
  s.minMagOperands[0] = s.minRes;
  s.sumGrad += 1.0;
  s.exec += 1;
  s.numOperands = 1;
  GPUTrafficSlot &a = t.traffic[m * POSEIDON_MAX_TRAFFIC_RECORDS + 2];
  a = {~0x1000ull, 0x1000ull + 256, 0, 0, 32, 0, 1u << 3};
  *t.trafficFunc = m + 1;
}

extern "C" {
// Marks a host module of a CUDA program, as clang's constructor of one does.
void **__cudaRegisterFatBinary(void *) { return nullptr; }

int cudaGetDevice(int *device) { return *device = 0; }
int cudaDeviceGetLimit(size_t *bytes, int) {
  *bytes = 8 << 20;
  return 0;
}
int cudaDeviceSetLimit(int, size_t bytes) {
  printf("heap %zu MiB\n", bytes >> 20);
  return 0;
}
// Fails in a forked child, as CUDA's does.
int cudaDeviceSynchronize() { return forked; }
int cudaStreamSynchronize(void *) {
  usleep(1000);
  return 0;
}
const char *cudaGetErrorString(int) { return "error"; }
int cudaMalloc(void **p, size_t bytes) {
  *p = memset(malloc(bytes), 0xab, bytes);
  static unsigned long long id = 0;
  std::lock_guard<std::mutex> guard(lock);
  allocations[(char *)*p] = {bytes, ++id};
  return 0;
}
int cudaFree(void *p) {
  {
    std::lock_guard<std::mutex> guard(lock);
    allocations.erase((char *)p);
  }
  free(p);
  return 0;
}
int cudaMemset(void *p, int value, size_t bytes) {
  memset(p, value, bytes);
  return 0;
}
int cudaMemsetAsync(void *p, int value, size_t bytes, void *) {
  return cudaMemset(p, value, bytes);
}
int cudaMemcpy(void *to, const void *from, size_t bytes, int) {
  memcpy(to, from, bytes);
  return 0;
}
int cudaMemcpyAsync(void *to, const void *from, size_t bytes, int, void *) {
  return cudaMemcpy(to, from, bytes, 0);
}
int cudaMemcpyToSymbol(const void *to, const void *from, size_t bytes, size_t,
                       int) {
  return cudaMemcpy((void *)to, from, bytes, 0);
}
static int addressRange(unsigned long long *base, size_t *bytes,
                        unsigned long long p) {
  std::lock_guard<std::mutex> guard(lock);
  auto it = --allocations.upper_bound((char *)p);
  *base = (unsigned long long)it->first;
  *bytes = it->second.bytes;
  return 0;
}
static int pointerAttribute(void *data, int attribute, unsigned long long p) {
  std::lock_guard<std::mutex> guard(lock);
  auto it = --allocations.upper_bound((char *)p);
  *(unsigned long long *)data = it->second.id;
  return attribute != 7; // CU_POINTER_ATTRIBUTE_BUFFER_ID
}
int cudaGetDriverEntryPoint(const char *name, void **fn, unsigned long long,
                            void *) {
  *fn = !strcmp(name, "cuMemGetAddressRange")    ? (void *)addressRange
        : !strcmp(name, "cuPointerGetAttribute") ? (void *)pointerAttribute
                                                 : nullptr;
  return 0;
}

// k(const double *x, double *y, float *z), then the three shadows.
int cudaLaunchKernel(const void *, dim3 grid, dim3 block, void **args,
                     size_t shmem, void *) {
  std::lock_guard<std::mutex> guard(lock);
  auto *x = *(double **)args[3], *y = *(double **)args[4];
  auto *z = *(float **)args[5];
  printf("launch %u x %u, %zu bytes: x %g y %.6f %.6f z %.6f\n", grid.x,
         block.x, shmem, x[0], y[0], y[1], z[0]);
  y[0] = y[1] = z[0] = 0.0;
  x[0] += 1.0;
  probes(launches % 2, 0.5 * (launches + 1));
  ++launches;
  return 0;
}

void __poseidon_profile_init_device();
void __poseidon_profile_register_module(const void *, unsigned, unsigned);
void __poseidon_launch_profiled(const void *, int, const unsigned *,
                                const unsigned *, size_t, void *, int, void **,
                                int, const int *, const int *, const int *);
}

static void launch() {
  double *x, *y;
  float *z;
  cudaMalloc((void **)&x, 64);
  cudaMalloc((void **)&y, 64);
  cudaMalloc((void **)&z, 64);
  y += 2;
  void *args[] = {&x, &y, &z};
  const unsigned grid[] = {4, 1, 1}, block[] = {64, 1, 1};
  const int index[] = {0, 1, 2}, offset[] = {0, 0, 0}, width[] = {0, 8, 4};
  for (int i = 0; i < 3; ++i) {
    if (i == 2) {
      cudaFree(z);
      cudaMalloc((void **)&z, 64);
    }
    __poseidon_launch_profiled((void *)launch, 3, grid, block, 16, nullptr, 3,
                               args, 3, index, offset, width);
  }
}

int main(int argc, char **) {
  __poseidon_profile_register_module(&modules[0], 1, 2);
  __poseidon_profile_register_module(&modules[1], 1, 1);
  if (argc == 1) {
    __poseidon_profile_init_device();
    launch();
    if (!fork()) {
      forked = true;
      exit(0);
    }
    int status;
    wait(&status);
    return status != 0;
  }
  std::thread a(launch), b(launch);
  a.join();
  b.join();
}

// LAUNCH: heap 4096 MiB
// LAUNCH-NEXT: launch 4 x 64, 32 bytes: x 0 y 1.091190 -0.613450 z -1.383311
// LAUNCH-NEXT: launch 4 x 64, 32 bytes: x 1 y 0.000000 0.000000 z 0.000000
// LAUNCH-NEXT: launch 4 x 64, 32 bytes: x 2 y 0.000000 0.000000 z -1.383311
// FILES: {{^}}k.fpprofile{{$}}
// FILES-NOT: {{.}}
// PROF: MaxBlockDims = 64 0 0
// PROF-NEXT: MaxGridDims = 5 0 0
// PROF-NEXT: LaunchCount = 3
// PROF-NEXT: SiteId = 3
// PROF-NEXT: CanonicalHash = 1
// PROF-NEXT: Traffic = 2 8 96 0 768 0
// PROF-NEXT: Records = 1
// PROF-NEXT: {{^}}1{{$}}
// PROF-NEXT: MinRes = 5.0{{0*}}e-01
// PROF-NEXT: MaxRes = 1.5{{0*}}e+00
// PROF: SumGrad = 3.0{{0*}}e+00
// PROF: Exec = 3
// PROF-NEXT: NumOperands = 1
// PROF-NEXT: Operand[0] = [5.0{{0*}}e-01, 1.5{{0*}}e+00, 5.0{{0*}}e-01]
// CLASH: [poseidon] two different functions were profiled under the name 'k' in two device modules (CanonicalHash = 1, CanonicalHash = 2)
// LATE: heap 4096 MiB
// LATE-COUNT-6: launch 4 x 64
// LATE-NOT: heap
// THREADS: LaunchCount = 6
// THREADS: Traffic = 2 8 192 0 1536 0
