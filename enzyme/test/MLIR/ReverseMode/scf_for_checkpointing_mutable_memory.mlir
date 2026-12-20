// RUN: %eopt %s --enzyme-wrap="infn=reduce_sum outfn= argTys=enzyme_dup retTys=enzyme_active mode=ReverseModeCombined" --canonicalize --enzyme-simplify-math --remove-unnecessary-enzyme-ops | FileCheck %s

// The period is a budget on the number of checkpoints, so 10 iterations with a
// period of 4 are cut into 4 segments of ceil(10/4) = 3 (the last one short, at
// 1) rather than into ceil(10/4) = 3 segments of 4. Both the checkpoint buffer
// and the clone buffer beside it are therefore memref<4x...>.

func.func @reduce_sum(%buf: memref<10xf64>) -> f64 {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c10 = arith.constant 10 : index
  %init = arith.constant 0.0 : f64

  %sum = scf.for %i = %c0 to %c10 step %c1 iter_args(%acc = %init) -> (f64) {
    %val = memref.load %buf[%i] : memref<10xf64>
    %new_acc = arith.addf %acc, %val : f64
    memref.store %new_acc, %buf[%c0] : memref<10xf64>
    scf.yield %new_acc : f64
  } {enzyme.enable_checkpointing = true,
     enzyme.checkpoint_period=4,
     enzyme.disable_mincut=true}

  return %sum : f64
}

// CHECK:  func.func @reduce_sum(%[[buf:.+]]: memref<10xf64>, %[[shadow:.+]]: memref<10xf64>, %[[dres:.+]]: f64) {
// CHECK-NEXT:    %[[c9:.+]] = arith.constant 9 : index
// CHECK-NEXT:    %[[c4:.+]] = arith.constant 4 : index
// CHECK-NEXT:    %[[c3:.+]] = arith.constant 3 : index
// CHECK-NEXT:    %[[c1:.+]] = arith.constant 1 : index
// CHECK-NEXT:    %[[c0:.+]] = arith.constant 0 : index
// CHECK-NEXT:    %[[zero:.+]] = arith.constant 0.000000e+00 : f64
// CHECK-NEXT:    %[[clones:.+]] = memref.alloc() : memref<4x10xf64>
// CHECK-NEXT:    %[[states:.+]] = memref.alloc() : memref<4xf64>
// CHECK-NEXT:    %[[forward:.+]] = scf.for %[[segment:.+]] = %[[c0]] to %[[c4]] step %[[c1]] iter_args(%[[state:.+]] = %[[zero]]) -> (f64) {
// CHECK-NEXT:      %[[base:.+]] = arith.muli %[[segment]], %[[c3]] : index
// CHECK-NEXT:      %[[isFinal:.+]] = arith.cmpi eq, %[[base]], %[[c9]] : index
// CHECK-NEXT:      %[[length:.+]] = arith.select %[[isFinal]], %[[c1]], %[[c3]] : index
// CHECK-NEXT:      %[[clone:.+]] = memref.subview %[[clones]][%[[segment]], 0] [1, 10] [1, 1] : memref<4x10xf64> to memref<10xf64, strided<[1], offset: ?>>
// CHECK-NEXT:      memref.copy %[[buf]], %[[clone]] : memref<10xf64> to memref<10xf64, strided<[1], offset: ?>>
// CHECK-NEXT:      %[[inner:.+]] = scf.for %[[iv:.+]] = %[[c0]] to %[[length]] step %[[c1]] iter_args(%[[carry:.+]] = %[[state]]) -> (f64) {
// CHECK-NEXT:        %[[offset:.+]] = arith.addi %[[base]], %[[iv]] : index
// CHECK-NEXT:        %[[value:.+]] = memref.load %[[buf]][%[[offset]]] : memref<10xf64>
// CHECK-NEXT:        %[[next:.+]] = arith.addf %[[carry]], %[[value]] : f64
// CHECK-NEXT:        memref.store %[[next]], %[[buf]][%[[c0]]] : memref<10xf64>
// CHECK-NEXT:        scf.yield %[[next]] : f64
// CHECK-NEXT:      } {enzyme.disable_mincut = true}
// CHECK-NEXT:      memref.store %[[state]], %[[states]][%[[segment]]] : memref<4xf64>
// CHECK-NEXT:      scf.yield %[[inner]] : f64
// CHECK-NEXT:    } {enzyme.disable_mincut = true}
// CHECK-NEXT:    %[[reverse:.+]] = scf.for %[[revIv:.+]] = %[[c0]] to %[[c4]] step %[[c1]] iter_args(%[[dstate:.+]] = %[[dres]]) -> (f64) {
// CHECK-NEXT:      %[[checkpoint:.+]] = arith.subi %[[c3]], %[[revIv]] : index
// CHECK-NEXT:      %[[restoredBuf:.+]] = memref.subview %[[clones]][%[[checkpoint]], 0] [1, 10] [1, 1] : memref<4x10xf64> to memref<10xf64, strided<[1], offset: ?>>
// CHECK-NEXT:      %[[revSegment:.+]] = arith.subi %[[c3]], %[[revIv]] : index
// CHECK-NEXT:      %[[revBase:.+]] = arith.muli %[[revSegment]], %[[c3]] : index
// CHECK-NEXT:      %[[revFinal:.+]] = arith.cmpi eq, %[[revBase]], %[[c9]] : index
// CHECK-NEXT:      %[[revLength:.+]] = arith.select %[[revFinal]], %[[c1]], %[[c3]] : index
// CHECK-NEXT:      %[[restored:.+]] = memref.load %[[states]][%[[checkpoint]]] : memref<4xf64>
// CHECK-NEXT:      %[[replayCount:.+]] = arith.maxsi %[[revLength]], %[[c0]] : index
// CHECK-NEXT:      %[[buffers:.+]] = memref.alloc(%[[replayCount]]) : memref<?xmemref<10xf64>>
// CHECK-NEXT:      %[[sources:.+]] = memref.alloc(%[[replayCount]]) : memref<?xindex>
// CHECK-NEXT:      %[[destinations:.+]] = memref.alloc(%[[replayCount]]) : memref<?xindex>
// CHECK-NEXT:      %[[replay:.+]] = scf.for %[[replayIv:.+]] = %[[c0]] to %[[revLength]] step %[[c1]] iter_args(%[[replayState:.+]] = %[[restored]]) -> (f64) {
// CHECK-NEXT:        %[[idx:.+]] = arith.addi %[[revBase]], %[[replayIv]] : index
// CHECK-NEXT:        enzyme.store %[[idx]], %[[sources]][%[[replayIv]]] ([%[[replayCount]]]) : memref<?xindex>
// CHECK-NEXT:        %[[val:.+]] = memref.load %[[restoredBuf]][%[[idx]]] : memref<10xf64, strided<[1], offset: ?>>
// CHECK-NEXT:        %[[sum:.+]] = arith.addf %[[replayState]], %[[val]] : f64
// CHECK-NEXT:        enzyme.store %[[shadow]], %[[buffers]][%[[replayIv]]] ([%[[replayCount]]]) : memref<?xmemref<10xf64>>
// CHECK-NEXT:        enzyme.store %[[c0]], %[[destinations]][%[[replayIv]]] ([%[[replayCount]]]) : memref<?xindex>
// CHECK-NEXT:        memref.store %[[sum]], %[[restoredBuf]][%[[c0]]] : memref<10xf64, strided<[1], offset: ?>>
// CHECK-NEXT:        scf.yield %[[sum]] : f64
// CHECK-NEXT:      } {enzyme.disable_mincut = true}
// CHECK-NEXT:      %[[adjCount:.+]] = arith.maxsi %[[revLength]], %[[c0]] : index
// CHECK-NEXT:      %[[adj:.+]] = scf.for %[[adjIv:.+]] = %[[c0]] to %[[revLength]] step %[[c1]] iter_args(%[[dcarry:.+]] = %[[dstate]]) -> (f64) {
// CHECK-NEXT:        %[[last:.+]] = arith.subi %[[adjCount]], %[[c1]] : index
// CHECK-NEXT:        %[[slot:.+]] = arith.subi %[[last]], %[[adjIv]] : index
// CHECK-NEXT:        %[[dbuf:.+]] = enzyme.load %[[buffers]][%[[slot]]] ([%[[adjCount]]]) : memref<?xmemref<10xf64>>
// CHECK-NEXT:        %[[dst:.+]] = enzyme.load %[[destinations]][%[[slot]]] ([%[[adjCount]]]) : memref<?xindex>
// CHECK-NEXT:        %[[seed:.+]] = memref.load %[[dbuf]][%[[dst]]] : memref<10xf64>
// CHECK-NEXT:        %[[dsum:.+]] = arith.addf %[[dcarry]], %[[seed]] fastmath<fast> : f64
// CHECK-NEXT:        memref.store %[[zero]], %[[dbuf]][%[[dst]]] : memref<10xf64>
// CHECK-NEXT:        %[[src:.+]] = enzyme.load %[[sources]][%[[slot]]] ([%[[adjCount]]]) : memref<?xindex>
// CHECK-NEXT:        %[[dval:.+]] = memref.load %[[dbuf]][%[[src]]] : memref<10xf64>
// CHECK-NEXT:        %[[acc:.+]] = arith.addf %[[dval]], %[[dsum]] fastmath<fast> : f64
// CHECK-NEXT:        memref.store %[[acc]], %[[dbuf]][%[[src]]] : memref<10xf64>
// CHECK-NEXT:        scf.yield %[[dsum]] : f64
// CHECK-NEXT:      } {enzyme.disable_mincut = true}
// CHECK-NEXT:      memref.dealloc %[[destinations]] : memref<?xindex>
// CHECK-NEXT:      memref.dealloc %[[sources]] : memref<?xindex>
// CHECK-NEXT:      memref.dealloc %[[buffers]] : memref<?xmemref<10xf64>>
// CHECK-NEXT:      scf.yield %[[adj]] : f64
// CHECK-NEXT:    } {enzyme.disable_mincut = true}
// CHECK-NEXT:    memref.dealloc %[[states]] : memref<4xf64>
// CHECK-NEXT:    memref.dealloc %[[clones]] : memref<4x10xf64>
// CHECK-NEXT:    return
