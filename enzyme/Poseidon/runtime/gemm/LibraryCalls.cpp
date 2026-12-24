//===- LibraryCalls.cpp - the library call entry points of a program ------===//
//
//                             Enzyme Project
//
// Part of the Enzyme Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The entry points of LibraryCalls.def as the plugin links them into a module
// that calls one: the first call of each opens the GEMM runtime, so that a
// program links without it. The library is found by its name, as one the
// program links would be, or else at the path the compile recorded.
//
//===----------------------------------------------------------------------===//

#include "gemm/LibraryCalls.h"
#include "profile/ProfileFormat.h"

#include <atomic>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>

// Where the runtime is installed with the plugin that compiled the program
// (Support/HostRuntime.cpp).
extern "C" const char __poseidon_gemm_library[];

namespace {

void *findEntry(const char *symbol) {
  const char *name = strrchr(__poseidon_gemm_library, '/') + 1;
  void *library = dlopen(name, RTLD_NOW);
  if (!library) {
    char reason[512];
    snprintf(reason, sizeof(reason), "%s", dlerror());
    library = dlopen(__poseidon_gemm_library, RTLD_NOW);
    if (!library)
      poseidon::fatal("cannot open %s, which has the matrix products this "
                      "program calls (%s; %s); add its directory to "
                      "LD_LIBRARY_PATH",
                      name, reason, dlerror());
  }
  void *entry = dlsym(library, symbol);
  if (!entry)
    poseidon::fatal("%s has no %s (%s)", name, symbol, dlerror());
  return entry;
}

// Threads that race to the first call find the same entry.
template <class Entry>
Entry find(std::atomic<Entry> &found, const char *symbol) {
  Entry entry = found.load(std::memory_order_acquire);
  if (!entry) {
    entry = reinterpret_cast<Entry>(findEntry(symbol));
    found.store(entry, std::memory_order_release);
  }
  return entry;
}

} // namespace

#define PARAM(CType, IRType, Name) CType Name,
#define LAST_PARAM(CType, IRType, Name) CType Name
#define ARGUMENT(CType, IRType, Name) Name,
#define LAST_ARGUMENT(CType, IRType, Name) Name
#define POSEIDON_GEMM_ENTRY(Scheme, Symbol)                                    \
  void Symbol(POSEIDON_GEMM_PARAMS(PARAM, LAST_PARAM)) {                       \
    static std::atomic<decltype(&Symbol)> found;                               \
    find(found, #Symbol)(POSEIDON_GEMM_PARAMS(ARGUMENT, LAST_ARGUMENT));       \
  }
#define POSEIDON_GEMM_ENTRY_MODE(Scheme, Symbol, Mode)                         \
  void Symbol(POSEIDON_GEMM_PARAMS(PARAM, LAST_PARAM), int Mode) {             \
    static std::atomic<decltype(&Symbol)> found;                               \
    find(found, #Symbol)(POSEIDON_GEMM_PARAMS(ARGUMENT, LAST_ARGUMENT), Mode); \
  }
#include "gemm/LibraryCalls.def"
