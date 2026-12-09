//===- PrivateGraph.h - Memory graphs private to a pointer ------*- C++ -*-===//
//
//                             Enzyme Project
//
// Part of the Enzyme Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// If using this code in an academic setting, please cite the following:
// @incollection{enzymeNeurips,
// title = {Instead of Rewriting Foreign Code for Machine Learning,
//          Automatically Synthesize Fast Gradients},
// author = {Moses, William S. and Churavy, Valentin},
// booktitle = {Advances in Neural Information Processing Systems 33},
// year = {2020},
// note = {To appear in},
// }
//
//===----------------------------------------------------------------------===//
//
// This file declares an analysis of memory graphs private to a pointer. The
// graph of a pointer is the set of objects reachable from it: the object it
// points to, the objects the pointers stored in that object point to, and so
// on. The graph is private if nothing outside it points into it: then a write
// through a pointer into the graph cannot touch memory reached from anywhere
// else, and a write through a pointer from anywhere else cannot touch the
// graph, which alias analysis cannot tell for two pointers it only knows were
// loaded from memory.
//
// The cache analysis uses this for the memory a function passes to a callee:
// a workspace of arrays it allocated and filled, say. Stores into the
// workspace after the call cannot overwrite the callee's other arguments, so
// those need not be cached.
//
//===----------------------------------------------------------------------===//
#ifndef ENZYME_PRIVATE_GRAPH_H
#define ENZYME_PRIVATE_GRAPH_H

#include <map>
#include <memory>
#include <tuple>
#include <vector>

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Analysis/TargetLibraryInfo.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/Instructions.h"

class TypeResults;

/// Finds the memory graphs private to pointers within a function (see the
/// file comment), and answers alias queries with them.
///
/// A graph is rooted at an argument of the function or at a local object of
/// it (an alloca or an allocation). It consists of the root, the local
/// objects linked to it by stored pointers (absorbed into the graph), and the
/// data a Julia Memory owns. The pointers into it are the root, pointers
/// derived from them by arithmetic, and pointers loaded from them.
///
/// The graph is private within the function if
///  * every pointer stored into it points into it (or is null), so that no
///    pointer into the graph reaches an object outside it;
///  * no pointer into it is stored outside it, cast to an integer, or passed
///    to a call that may keep or publish it, so that nothing outside the graph
///    comes to point into it; and
///  * every callee that receives a pointer into it keeps these two invariants
///    too (see summarize), writes nothing outside the graph through it, and
///    does not hand such a pointer back except as its return value, which
///    then counts as a pointer into the graph.
/// Of an argument, this holds only if the caller said the argument is private
/// (see isPrivateCallArgument): then nothing outside the graph pointed into
/// it when the function began either.
class PrivateGraphAnalysis {
public:
  struct Graph {
    /// The argument or local object the graph is rooted at.
    llvm::Value *root;
    /// Whether the graph is private within the function.
    bool isPrivate = false;
    /// Whether a pointer into the graph may be returned by the function.
    bool returned = false;
    /// The pointers into the graph.
    llvm::DenseSet<llvm::Value *> values;
    /// The root and the local objects absorbed into the graph.
    llvm::SmallPtrSet<llvm::Value *, 8> objects;
  };

  /// What a callee does with the graphs of some of its arguments.
  struct Summary {
    /// Whether the callee keeps the graphs of the arguments private, as
    /// described above, with the pointers flowing between them allowed (they
    /// are one graph in the caller).
    bool ok = false;
    /// Whether the callee may return a pointer into the graphs.
    bool returned = false;
    /// Whether the callee writes only memory of the graphs, local objects of
    /// its own, and (directly, not through pointers loaded from them) the
    /// arguments the caller marked as local objects of its own.
    bool writesOnlyGraph = false;
    /// Other arguments into whose memory the callee stores pointers into the
    /// graphs. The caller must have those in the graph too.
    llvm::SmallVector<unsigned, 2> flowsToArgs;
  };

  /// Where the memory a pointer points to may be reached from, besides from
  /// pointers derived from it: the arguments of the function whose memory it
  /// is loaded from (transitively), and the private graphs of local objects
  /// holding it. Unknown if it may be reached from anywhere else.
  struct Origin {
    llvm::SmallVector<llvm::Argument *, 2> args;
    llvm::SmallVector<Graph *, 1> graphs;
    bool unknown = false;
  };

  /// Analyzes F, whose arguments marked in private_args were said to be
  /// private by its caller. TR, if given, is type analysis information for
  /// F, which lets copies of memory known to hold no pointer be understood.
  PrivateGraphAnalysis(llvm::Function &F, llvm::TargetLibraryInfo &TLI,
                       const std::vector<bool> &private_args, TypeResults *TR);

  /// The private graph V points into, if any.
  Graph *graphOf(llvm::Value *V);

  /// Whether V, a pointer, is known not to point into the private graph G: it
  /// derives from another argument, a global, a local object outside the
  /// graph, or a pointer loaded from such memory.
  bool isForeignTo(llvm::Value *V, Graph &G);

  /// The private graph I writes only into (along with uncaptured local
  /// objects of the function, which are collected in localWrites if given),
  /// if any. A store or memory intrinsic writes through its pointer; a call
  /// writes through its arguments as its summary (or, for a BLAS routine, its
  /// argument attributes) says.
  Graph *
  writesOnlyGraph(llvm::Instruction *I,
                  llvm::SmallVectorImpl<llvm::Value *> *localWrites = nullptr);

  /// Whether I cannot write the memory ptr points to, nor any memory
  /// reachable from it through loaded pointers: I writes only into a private
  /// graph ptr is foreign to, or ptr points into a private graph and I writes
  /// only through pointers foreign to it.
  bool cannotReach(llvm::Instruction *I, llvm::Value *ptr);

  /// Whether argument i of call points into a private graph that none of the
  /// call's other arguments point into, so that the graph is private to the
  /// callee's argument too.
  bool isPrivateCallArgument(llvm::CallInst *call, unsigned i);

  /// The origin of the memory V points to (see Origin).
  Origin deepOrigin(llvm::Value *V);

  /// Whether every byte that a copy of len bytes from ptr moves is known, by
  /// type information, to be an integer or a float, so that the copy moves
  /// no pointer. A null len means the length is unknown.
  bool copyCannotHoldPointer(llvm::Value *ptr, llvm::Value *len,
                             TypeResults *TR);

  /// Whether the allocation call CB returns memory whose fields it leaves
  /// uninitialized or zeroed, so that a pointer loaded from it was stored by
  /// the function.
  static bool allocatorLeavesFieldsUninitialized(llvm::CallBase *CB,
                                                 llvm::TargetLibraryInfo &TLI);

private:
  struct Work;
  friend struct Work;

  llvm::Function &F;
  llvm::TargetLibraryInfo &TLI;
  std::vector<bool> private_args;
  TypeResults *TR;

  std::vector<std::unique_ptr<Graph>> graphs;
  /// Graph of each root or absorbed object examined so far; null if the
  /// object's graph is not private.
  llvm::DenseMap<llvm::Value *, Graph *> objectGraphs;
  /// The blocks of each function examined that cannot reach a return.
  std::map<llvm::Function *, llvm::SmallPtrSet<llvm::BasicBlock *, 4>>
      unreachable;
  /// Callee summaries by callee, the arguments whose graphs are examined and
  /// the arguments that are local objects of the caller.
  std::map<std::tuple<llvm::Function *, std::vector<bool>, std::vector<bool>>,
           Summary>
      summaries;
  llvm::DenseMap<llvm::Value *, Origin> origins;
  llvm::SmallPtrSet<llvm::Value *, 8> originsInProgress;

  /// The private graph rooted at the argument or local object root, computing
  /// it if needed; null if it is not private.
  Graph *graphOfRoot(llvm::Value *root);
  const llvm::SmallPtrSet<llvm::BasicBlock *, 4> &
  unreachableBlocks(llvm::Function *Fn);
  Summary summarize(llvm::Function *Callee, const std::vector<bool> &graphArgs,
                    const std::vector<bool> &localArgs);
  /// Whether obj is a local object of Fn that a graph may absorb.
  bool isAbsorbable(llvm::Value *obj, llvm::Function *Fn);
  /// Whether ptr points into a local object of Fn (an alloca or allocation)
  /// or, with freshData, into data such an object owns (a fresh Julia
  /// Memory's); with uncaptured, only into objects whose address is never
  /// stored or passed on, which nothing else can reach. (The data a local
  /// Memory owns may still be reached through its data pointer stored
  /// elsewhere, so a caller judging what a write may reach excludes it.)
  bool isLocalMemory(llvm::Value *ptr, llvm::Function *Fn, bool uncaptured,
                     bool freshData = true);
  /// The pointers I writes through, or none if it writes nothing of concern.
  /// False if I may write memory not described by such pointers.
  bool writtenPointers(llvm::Instruction *I,
                       llvm::SmallVectorImpl<llvm::Value *> &ptrs,
                       const llvm::DenseSet<llvm::Value *> *graphValues,
                       llvm::Function *Fn, const std::vector<bool> *localArgs);
};

#endif // ENZYME_PRIVATE_GRAPH_H
