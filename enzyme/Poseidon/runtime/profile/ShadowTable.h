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
#include <search.h>

namespace poseidon {

// The adjoint is a property of the object, a heap allocation, global or stack
// object: every site and call that passes a pointer into it must see the same
// shadow at the same offset. A shadow lives as long as its object. It starts
// zeroed and accumulates: a per-call reseed would report a different gradient
// for a site that reads its own output. An object that takes the address of one
// that is gone has a shadow of its own. Memory is Ops', each operation ordered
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

  // A pointer of a call: the object [base, base + bytes) it points into, base 0
  // for a null pointer, a number no other object of the run has, its offset
  // there, the element size of the output the call writes through it, 0 for
  // none, and whether the run seeds that output.
  struct Pointer {
    uintptr_t base = 0;
    size_t bytes = 0;
    uint64_t object = 0;
    size_t offset = 0;
    int seedWidth = 0;
    bool seeds = false;
  };

  // Writes to `out` the shadow of each of the `n` pointers `ptrs` of one call
  // of `site`, null for a null pointer. The caller serializes the calls of all
  // threads.
  void shadowsOf(const Pointer *ptrs, size_t n, int site, const char *siteName,
                 void *stream, void **out) {
    for (size_t k = 0; k < n; ++k)
      for (size_t j = 0; j < n; ++j)
        if (ptrs[k].seeds && ptrs[j].seedWidth && !ptrs[j].seeds &&
            ptrs[k].base == ptrs[j].base)
          profileFail("%s writes two of its outputs into the allocation at %p, "
                      "whose one shadow cannot be seeded for the one that "
                      "POSEIDON_PROFILE_OUTPUT names alone. Allocate the two "
                      "outputs separately.",
                      siteName, (void *)ptrs[k].base);
    for (size_t k = 0; k < n; ++k)
      out[k] = ptrs[k].base
                   ? shadowOf(ptrs[k], site, siteName, stream) + ptrs[k].offset
                   : nullptr;
  }

private:
  // The shadow of the object `at` points into. When `site` writes an output the
  // run seeds through `at`, the shadow carries the seed for that site once: a
  // site's reverse pass runs right after it, in program order, so the first
  // site that writes a buffer consumes its adjoint and leaves zero behind for
  // the sites that write it later.
  char *shadowOf(const Pointer &at, int site, const char *siteName,
                 void *stream) {
    Shadow &sb = shadowAt(at.base);
    if (!sb.p || sb.object != at.object) {
      if (sb.p)
        Ops::free(sb.p);
      sb.p = Ops::allocZeroed(at.bytes, siteName, stream);
      sb.object = at.object;
      sb.width = 0;
      sb.seeded.size = 0;
    }
    if (!at.seeds)
      return (char *)sb.p;
    if (sb.width && sb.width != at.seedWidth)
      profileFail("%s writes the allocation at %p as %d-byte elements, and it "
                  "is written as %d-byte elements too, which one shadow cannot "
                  "be seeded for. Allocate the two arrays separately.",
                  siteName, (void *)at.base, at.seedWidth, sb.width);
    sb.width = at.seedWidth;
    if (std::find(sb.seeded.begin(), sb.seeded.end(), site) ==
        sb.seeded.end()) {
      sb.seeded.push(site);
      seed(sb.p, at.bytes, sb.width, stream);
    }
    return (char *)sb.p;
  }

  struct Shadow {
    uintptr_t base = 0;
    uint64_t object = 0;
    void *p = nullptr;
    // The size of the elements the buffer is written in, 0 before it is, and
    // the sites that have written it.
    int width = 0;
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
};

} // namespace poseidon

#endif // POSEIDON_RUNTIME_PROFILE_SHADOW_TABLE_H
