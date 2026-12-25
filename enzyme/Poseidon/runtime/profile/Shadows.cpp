//===- Shadows.cpp - shadows of host sites under profiling ----------------===//
//
//                             Enzyme Project
//
// Part of the Enzyme Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Profile generation of poseidon_optimize functions on the host.
//
// A host site's reverse pass takes one shadow per pointer argument, sized to
// the allocation the argument points into, as a profiled kernel launch does.
// The host has no cuMemGetAddressRange, so this runtime keeps the extents
// itself: every heap allocation of the process (malloc and its family are
// replaced here), and the globals and stack objects the instrumented
// translation units register. Bitcode the plugin links into each module with a
// host site (Support/HostRuntime.h), it uses the C library only.
//
//===----------------------------------------------------------------------===//

#include "DeviceProfiler.h"
#include "ProfileFormat.h"
#include "ShadowTable.h"

#include <algorithm>
#include <alloca.h>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <pthread.h>
#include <search.h>
#include <unistd.h>

using namespace poseidon;

namespace {

struct Extent {
  uintptr_t base;
  size_t bytes;
  uint64_t object;

  bool contains(uintptr_t a) const {
    return a >= base && (a - base < bytes || (bytes == 0 && a == base));
  }
};

} // namespace

// The heap allocations and globals of the process: a tree (tsearch) of extents,
// none of which overlap.
static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
static void *extents = nullptr;

// Set while this thread holds the registry, whose own allocations the hooks
// below do not record.
static __thread bool inRegistry __attribute__((tls_model("initial-exec")));

static void acquire() {
  pthread_mutex_lock(&lock);
  inRegistry = true;
}

static void release() {
  inRegistry = false;
  pthread_mutex_unlock(&lock);
}

namespace {
class Registry {
public:
  Registry() { acquire(); }
  Registry(const Registry &) = delete;
  Registry &operator=(const Registry &) = delete;
  ~Registry() { release(); }
};
} // namespace

// The stack objects that functions in flight on this thread pass to calls,
// innermost last.
static __thread Array<Extent> stackArrays
    __attribute__((tls_model("initial-exec")));

// A number no other object has.
static uint64_t newObject() {
  static std::atomic<uint64_t> last{0};
  return ++last;
}

static int byBase(const void *a, const void *b) {
  const uintptr_t x = ((const Extent *)a)->base, y = ((const Extent *)b)->base;
  return x < y ? -1 : x > y;
}

// As byBase, but an extent that holds the address `a` equals it.
static int holds(const void *a, const void *extent) {
  return ((const Extent *)extent)->contains(((const Extent *)a)->base)
             ? 0
             : byBase(a, extent);
}

static bool findExtent(const void *p, Extent &out) {
  const Extent key{(uintptr_t)p, 0, 0};
  for (const Extent *e = stackArrays.end(); e-- != stackArrays.begin();)
    if (e->contains(key.base)) {
      out = *e;
      return true;
    }
  Registry registry;
  void *found = tfind(&key, &extents, holds);
  if (found)
    out = **(Extent **)found;
  return found;
}

static void note(const Extent &object) {
  if (!object.base || inRegistry)
    return;
  // A forked child finds the registry free. Asked for at the first allocation
  // of the process, so that the fork takes this lock last: whoever holds
  // another may allocate.
  static bool first = true;
  if (first) {
    first = false;
    inRegistry = true;
    pthread_atfork(acquire, release, release);
    inRegistry = false;
  }
  Registry registry;
  auto *e = (Extent *)malloc(sizeof(Extent));
  if (!e)
    profileFail("out of memory.");
  *e = object;
  auto **at = (Extent **)tsearch(e, &extents, byBase);
  if (!at)
    profileFail("out of memory.");
  if (*at != e) {
    **at = *e;
    free(e);
  }
}

static void note(void *p, size_t bytes) {
  note({(uintptr_t)p, bytes, newObject()});
}

// Returns the object that was at `p`.
static Extent forget(void *p) {
  Extent key{(uintptr_t)p, 0, 0};
  if (!p || inRegistry)
    return key;
  Registry registry;
  if (void *found = tfind(&key, &extents, byBase)) {
    Extent *e = *(Extent **)found;
    key = *e;
    tdelete(e, &extents, byBase);
    free(e);
  }
  return key;
}

// A profiling run that runs out of memory says so once, before whatever the
// program does with the null pointer.
static void noteFailure(size_t bytes) {
  static std::atomic<bool> said{false};
  if (!bytes || said.exchange(true))
    return;
  char msg[128];
  int n = snprintf(msg, sizeof msg,
                   "[poseidon] out of memory (an allocation of %zu "
                   "bytes failed)\n",
                   bytes);
  if (n > 0)
    (void)!write(2, msg, (size_t)n < sizeof msg ? (size_t)n : sizeof msg - 1);
}

#if defined(__GLIBC__)
extern "C" {
void *__libc_malloc(size_t);
void *__libc_calloc(size_t, size_t);
void *__libc_realloc(void *, size_t);
void *__libc_memalign(size_t, size_t);
void __libc_free(void *);

void *malloc(size_t bytes) {
  void *p = __libc_malloc(bytes);
  if (!p)
    noteFailure(bytes);
  note(p, bytes);
  return p;
}

void *calloc(size_t n, size_t size) {
  void *p = __libc_calloc(n, size);
  if (!p)
    noteFailure(n * size);
  note(p, n * size);
  return p;
}

void *realloc(void *old, size_t bytes) {
  // Forgotten first: once freed, the block can be another thread's.
  const Extent was = forget(old);
  void *p = __libc_realloc(old, bytes);
  if (!p && bytes) {
    noteFailure(bytes);
    if (was.object)
      note(was);
  }
  note(p, bytes);
  return p;
}

void free(void *p) {
  forget(p);
  __libc_free(p);
}

void *memalign(size_t align, size_t bytes) {
  void *p = __libc_memalign(align, bytes);
  if (!p)
    noteFailure(bytes);
  note(p, bytes);
  return p;
}

void *aligned_alloc(size_t align, size_t bytes) {
  return memalign(align, bytes);
}

int posix_memalign(void **out, size_t align, size_t bytes) {
  if (align % sizeof(void *) || (align & (align - 1)))
    return EINVAL;
  void *p = __libc_memalign(align, bytes);
  if (!p) {
    noteFailure(bytes);
    return ENOMEM;
  }
  note(p, bytes);
  *out = p;
  return 0;
}

void *valloc(size_t bytes) {
  return memalign((size_t)sysconf(_SC_PAGESIZE), bytes);
}
}
#endif

namespace {
struct HostShadowOps {
  static void *allocZeroed(size_t bytes, const char *site, void *) {
    void *p = calloc(bytes ? bytes : 1, 1);
    if (!p)
      fatal("cannot allocate a %zu-byte shadow for %s.", bytes, site);
    return p;
  }
  static void free(void *p) { ::free(p); }
  template <typename T> static void fillSeed(T *p, size_t n, void *) {
    for (size_t i = 0; i < n; ++i)
      p[i] = T(outputSeed(i));
  }
};
} // namespace

// A function that passes stack objects to calls takes the depth it starts at,
// pushes each object when its life begins, and pops to that depth when it is
// left.
extern "C" uint32_t POSEIDON_STACK_DEPTH() { return stackArrays.size; }

extern "C" void POSEIDON_STACK_PUSH(void *base, uint64_t bytes,
                                    uint32_t depth) {
  const Extent object{(uintptr_t)base, (size_t)bytes, newObject()};
  // Those of the function whose place on the stack it takes are gone.
  Extent *kept = std::remove_if(
      stackArrays.begin() + depth, stackArrays.end(), [&](const Extent &e) {
        return e.contains(object.base) || object.contains(e.base);
      });
  stackArrays.size = kept - stackArrays.begin();
  inRegistry = true;
  stackArrays.push(object);
  inRegistry = false;
}

extern "C" void POSEIDON_STACK_POP(uint32_t depth) {
  stackArrays.size = std::min<size_t>(depth, stackArrays.size);
}

extern "C" void POSEIDON_REGISTER_GLOBALS(const void *table, uint64_t n) {
  struct Entry {
    void *p;
    uint64_t bytes;
  };
  const Entry *e = (const Entry *)table;
  for (uint64_t i = 0; i < n; ++i)
    note(e[i].p, e[i].bytes);
}

// Whether this run seeds output `output` of a site (Profiler.cpp).
extern "C" int __poseidon_seeds_output(int output);

// One call of a host site: the shadow of each pointer argument (ShadowTable).
extern "C" void POSEIDON_HOST_SHADOWS(const char *fn, int site, int nptr,
                                      void *const *ptrs, const int *param,
                                      const int *seedWidth,
                                      const char *const *paramName,
                                      void **out) {
  using Shadows = ShadowTable<HostShadowOps>;
  auto *at = (Shadows::Pointer *)alloca(nptr * sizeof(Shadows::Pointer));
  int output = 0;
  for (int k = 0; k < nptr; ++k) {
    const bool seeds = seedWidth[k] && __poseidon_seeds_output(output++);
    at[k] = {};
    if (!ptrs[k])
      continue;
    Extent ext{};
    if (!findExtent(ptrs[k], ext))
      fatal(
          "argument %d%s%s%s of %s points to %p, which the profiler did not "
          "see allocated. It sizes a site's shadows from heap allocations, and "
          "from the globals and the stack objects passed directly to a call in "
          "a translation unit that defines a poseidon_optimize function. "
          "Allocate this array on the heap, or give its shadow in an explicit "
          "list of __poseidon_optimize: enzyme_dup before the pointer and the "
          "shadow after it.",
          param[k], paramName[k][0] ? " ('" : "", paramName[k],
          paramName[k][0] ? "')" : "", fn, ptrs[k]);
    at[k] = {ext.base, ext.bytes, ext.object, (uintptr_t)ptrs[k] - ext.base,
             seeds ? seedWidth[k] : 0};
  }
  Registry registry;
  Shadows::get().shadowsOf(at, (size_t)nptr, site, fn, nullptr, out);
}
