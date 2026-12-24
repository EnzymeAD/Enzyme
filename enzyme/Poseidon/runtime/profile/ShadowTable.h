//===- ShadowTable.h - shadows of a profiled program's allocations --------===//
//
//                             Enzyme Project
//
// Part of the Enzyme Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The shadow buffers a profiled site's reverse pass takes, one per allocation
// its pointer arguments reach, for host sites (Shadows.cpp) and kernels
// (DeviceProfilerHost.cpp) alike.
//
//===----------------------------------------------------------------------===//

#ifndef POSEIDON_RUNTIME_PROFILE_SHADOW_TABLE_H
#define POSEIDON_RUNTIME_PROFILE_SHADOW_TABLE_H

#include "DeviceProfiler.h"
#include "ProfileFormat.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <pthread.h>
#include <search.h>

namespace poseidon {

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

// Keyed by the base address of the allocation: the adjoint is a property of
// the buffer, so every site and call that passes a pointer into it must see
// the same shadow at the same offset. A shadow starts zeroed and accumulates
// for the rest of the run: a per-call reseed would report a different gradient
// for a site that reads its own output. Memory is Ops', each operation ordered
// on `stream`, an opaque handle of the launch that takes the shadow:
//   void *allocZeroed(size_t bytes, const char *site, void *stream);
//   void free(void *p);
//   void fillSeed<T>(T *p, size_t n, void *stream); // p[i] = outputSeed(i)
template <class Ops> class ShadowTable {
public:
  // The table of the process, whose buffers live as long as it does.
  static ShadowTable &get() {
    static ShadowTable table;
    return table;
  }

  // A pointer of a call: the allocation [base, base + bytes) it points into,
  // base 0 for a null pointer, its offset there, and the element size of the
  // output the call writes through it, 0 for none.
  struct Pointer {
    uintptr_t base = 0;
    size_t bytes = 0, offset = 0;
    int seedWidth = 0;
  };

  // Writes to `out` the shadow of each of the `n` pointers `ptrs` of one call
  // of `site`, null for a null pointer. An allocation the call writes through
  // any of its pointers is an output of the call. Calls from several threads
  // share the table.
  void shadowsOf(const Pointer *ptrs, size_t n, int site, const char *siteName,
                 void *stream, void **out) {
    Guard guard(lock);
    for (size_t k = 0; k < n; ++k) {
      const Pointer &p = ptrs[k];
      int width = 0;
      for (size_t j = 0; j < n; ++j)
        if (ptrs[j].base == p.base)
          width = std::max(width, ptrs[j].seedWidth);
      out[k] = p.base ? (char *)shadowOf(p.base, p.bytes, site, width, siteName,
                                         stream) +
                            p.offset
                      : nullptr;
    }
  }

private:
  // The shadow of the allocation [base, base + bytes). A base seen with a
  // different extent is a reused address, not the same buffer: the previous
  // allocation was freed and its shadow is stale. When `width` is the element
  // size of an output of `site`, the shadow carries the seed for that site
  // once: a site's reverse pass runs right after it, in program order,
  // so the first site that writes a buffer consumes its adjoint and leaves
  // zero behind for the sites that write it later.
  void *shadowOf(uintptr_t base, size_t bytes, int site, int width,
                 const char *siteName, void *stream) {
    Shadow &sb = shadowAt(base);
    if (!sb.p || sb.bytes != bytes) {
      if (sb.p)
        Ops::free(sb.p);
      sb.p = Ops::allocZeroed(bytes, siteName, stream);
      sb.bytes = bytes;
      sb.seeded.size = 0;
    }
    if (width && std::find(sb.seeded.begin(), sb.seeded.end(), site) ==
                     sb.seeded.end()) {
      sb.seeded.push(site);
      seed(sb.p, bytes, width, stream);
    }
    return sb.p;
  }

  struct Shadow {
    uintptr_t base = 0;
    size_t bytes = 0;
    void *p = nullptr;
    // The sites that have written the buffer.
    Array<int> seeded;
  };

  static int byBase(const void *a, const void *b) {
    const uintptr_t x = ((const Shadow *)a)->base;
    const uintptr_t y = ((const Shadow *)b)->base;
    return x < y ? -1 : x > y;
  }

  Shadow &shadowAt(uintptr_t base) {
    Shadow key;
    key.base = base;
    if (void *found = tfind(&key, &shadows, byBase))
      return **(Shadow **)found;
    auto *made = (Shadow *)malloc(sizeof(Shadow));
    if (!made)
      profileFail("out of memory.");
    *made = key;
    if (!tsearch(made, &shadows, byBase))
      profileFail("out of memory.");
    return *made;
  }

  static void seed(void *p, size_t bytes, int width, void *stream) {
    if (width == 8)
      Ops::fillSeed((double *)p, bytes / sizeof(double), stream);
    else if (width == 4)
      Ops::fillSeed((float *)p, bytes / sizeof(float), stream);
    else
      fatal("no seed rule for a %d-byte output element.", width);
  }

  void *shadows = nullptr; // tsearch's tree
  pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
};

} // namespace poseidon

#endif // POSEIDON_RUNTIME_PROFILE_SHADOW_TABLE_H
