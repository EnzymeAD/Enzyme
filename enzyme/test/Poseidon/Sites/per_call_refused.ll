; DEFINE: %{triple} = x86_64-unknown-linux-gnu
; DEFINE: %{plain} =
; DEFINE: %{module} = sed -e 's/^target triple = .*/target triple = "%{triple}"/' \
; DEFINE:   -e 's/(ptr, ...) @__poseidon_optimize(ptr @%{plain}, /@%{plain}(/' %t/host.ll
; DEFINE: %{call} =
; DEFINE: %{extent} = sed -e 's/^target triple = .*/target triple = "%{triple}"/' -e '/; [A-Z]*$/!b' -e '/; %{call}$/!d' %t/extent.ll
; DEFINE: %{opt} = %opt %loadPipeline -passes="default<O0>" -poseidon-cache=%t/c -disable-output
; DEFINE: %{use} = -poseidon-profile-use=%S/../Inputs/unrelated_site_profile
; DEFINE: %{check} = 2>&1 | FileCheck --implicit-check-not=error: %s --check-prefix
; RUN: rm -rf %t && split-file %s %t
; REDEFINE: %{plain} = elsewhere
; RUN: %{module} | not %{opt} %{use} %{check}=VARIADIC
; RUN: %{module} | not %{opt} -poseidon-profile-generate %{check}=VARIADIC
; REDEFINE: %{triple} = nvptx64-nvidia-cuda
; RUN: %{module} | not %{opt} %{use} %{check}=VARIADIC
; REDEFINE: %{triple} = amdgcn-amd-amdhsa
; RUN: %{module} | not %{opt} %{use} %{check}=VARIADIC
; REDEFINE: %{plain} = variadic
; RUN: %{module} | not %{opt} %{use} %{check}=ELSEWHERE
; REDEFINE: %{triple} = nvptx64-nvidia-cuda
; RUN: %{module} | not %{opt} %{use} %{check}=ELSEWHERE
; REDEFINE: %{triple} = x86_64-unknown-linux-gnu
; RUN: %{module} | not %{opt} %{use} %{check}=ELSEWHERE
; RUN: %{module} | not %{opt} -poseidon-profile-generate %{check}=ELSEWHERE
; RUN: %opt %loadPipeline -passes="default<O0>" %t/host.ll -enzyme-enable=0 -S -o %t/off.ll 2>&1 | FileCheck --check-prefix=OFF --implicit-check-not=warning: %s
; RUN: FileCheck --check-prefix=OFFIR %s < %t/off.ll
; RUN: not %opt %t/invoke_nvptx.ll %newLoadEnzyme -passes="poseidon" -poseidon-profile-use=%S/../Inputs/unrelated_site_profile -poseidon-cache=%t/c -disable-output 2>&1 | FileCheck --check-prefix=INVOKE --implicit-check-not=error: %s
; REDEFINE: %{triple} = nvptx64-nvidia-cuda
; REDEFINE: %{call} = SUM
; RUN: %{extent} | not %{opt} %{use} %{check}=%{call}
; REDEFINE: %{call} = LEAK
; RUN: %{extent} | not %{opt} %{use} %{check}=%{call}
; REDEFINE: %{call} = SCAN
; RUN: %{extent} | not %{opt} %{use} %{check}=%{call}
; REDEFINE: %{call} = CLIMB
; RUN: %{extent} | not %{opt} %{use} %{check}=%{call}
; REDEFINE: %{triple} = amdgcn-amd-amdhsa
; REDEFINE: %{call} = SUM
; RUN: %{extent} | not %{opt} %{use} %{check}=%{call}
; REDEFINE: %{call} = LEAK
; RUN: %{extent} | not %{opt} %{use} %{check}=%{call}
; REDEFINE: %{call} = SCAN
; RUN: %{extent} | not %{opt} %{use} %{check}=%{call}
; REDEFINE: %{call} = CLIMB
; RUN: %{extent} | not %{opt} %{use} %{check}=%{call}

; A __poseidon_optimize call that cannot be a site (a variadic function, one
; without a body, a site body reached through an invoke) is an error under a
; profile action and runs as written with a warning otherwise, each reported
; once for host and device triples. The opt of LLVM 21 and 22 stops at the first
; error, clang reports all.
;
; On a device the shadow of a pointer argument needs the constant range of
; memory the call reaches through it (extent.ll).

; INVOKE: error: <unknown>:0:0: in function k void (ptr): Poseidon: vol at call 0 in k is reached through an invoke, so this call cannot be a Poseidon site

;--- host.ll
target triple = "x86_64-unknown-linux-gnu"

define double @variadic(ptr %p, ...) {
  %x = load double, ptr %p
  %m = fmul double %x, %x
  ret double %m
}

declare double @elsewhere(ptr)

; VARIADIC: error: <unknown>:0:0: in function refused double (ptr): Poseidon: variadic is variadic, so this call cannot be a Poseidon site
; ELSEWHERE: error: <unknown>:0:0: in function refused double (ptr): Poseidon: elsewhere has no body in this translation unit, so this call cannot be a Poseidon site
; OFF: warning: <unknown>:0:0: in function refused double (ptr): Poseidon: variadic is variadic, so this call is not a Poseidon site and runs as written
; OFF: warning: <unknown>:0:0: in function refused double (ptr): Poseidon: elsewhere has no body in this translation unit, so this call is not a Poseidon site and runs as written
; OFFIR-LABEL: define double @refused(ptr %x)
; OFFIR-NEXT: [[R0:%[0-9]+]] = call double (ptr, ...) @variadic(ptr %x)
; OFFIR-NEXT: [[R1:%[0-9]+]] = call double @elsewhere(ptr %x)
; OFFIR-NEXT: %s = fadd double [[R0]], [[R1]]
; OFFIR-NEXT: ret double %s
define double @refused(ptr %x) {
  %r0 = call double (ptr, ...) @__poseidon_optimize(ptr @variadic, ptr %x)
  %r1 = call double (ptr, ...) @__poseidon_optimize(ptr @elsewhere, ptr %x)
  %s = fadd double %r0, %r1
  ret double %s
}

declare double @__poseidon_optimize(ptr, ...)

;--- invoke_nvptx.ll
target triple = "nvptx64-nvidia-cuda"

define internal void @vol.poseidon.k.0(ptr %v) #0 {
  store double 1.0, ptr %v
  ret void
}

define ptx_kernel void @k(ptr %v) personality ptr @personality {
  invoke void @vol.poseidon.k.0(ptr %v)
          to label %done unwind label %cleanup
done:
  ret void
cleanup:
  %l = landingpad { ptr, i32 } cleanup
  resume { ptr, i32 } %l
}

declare i32 @personality(...)

attributes #0 = { "poseidon-site-body"="" }

;--- extent.ll
target triple = "nvptx64-nvidia-cuda"

define void @sum(ptr %x, ptr %y, i32 %n) {
entry:
  br label %loop
loop:
  %k = phi i32 [ 0, %entry ], [ %next, %loop ]
  %s = phi double [ 0.0, %entry ], [ %t, %loop ]
  %p = getelementptr inbounds double, ptr %x, i32 %k
  %v = load double, ptr %p
  %m = fmul double %v, %v
  %t = fadd double %s, %m
  %next = add i32 %k, 1
  %more = icmp slt i32 %next, %n
  br i1 %more, label %loop, label %done
done:
  store double %t, ptr %y
  ret void
}

define void @leak(ptr %x, ptr %y) {
  call void @sink(ptr %x)
  %v = load double, ptr %x
  %m = fmul double %v, %v
  store double %m, ptr %y
  ret void
}

declare void @sink(ptr)

define void @scan(ptr %x, ptr %y, i32 %n) {
entry:
  br label %loop
loop:
  %k = phi i32 [ 0, %entry ], [ %next, %loop ]
  %p = getelementptr inbounds double, ptr %x, i32 %k
  %v = load double, ptr %p
  %m = fmul double %v, %v
  %q = getelementptr inbounds double, ptr %y, i32 %k
  store double %m, ptr %q
  %next = add i32 %k, 1
  %more = icmp slt i32 %next, %n
  br i1 %more, label %loop, label %done
done:
  ret void
}

; A helper that passes the pointer on to itself one element further.
define double @chain(ptr %x, i32 %n) noinline {
  %some = icmp sgt i32 %n, 0
  br i1 %some, label %more, label %done
more:
  %v = load double, ptr %x
  %p = getelementptr inbounds double, ptr %x, i64 1
  %m = add i32 %n, -1
  %r = call double @chain(ptr %p, i32 %m)
  %s = fadd double %v, %r
  ret double %s
done:
  ret double 0.0
}

define void @climb(ptr %x, ptr %y, i32 %n) {
  %c = call double @chain(ptr %x, i32 %n)
  %m = fmul double %c, 2.0
  store double %m, ptr %y
  ret void
}

define ptx_kernel void @k(ptr %x, ptr %y, i32 %n) {
; SUM: error: <unknown>:0:0: in function k {{.*}}: Poseidon: sum at call 0 in k cannot be a Poseidon site: argument 1 is a pointer the call indexes with a value that is not a constant; copy the argument into a local object, or pass its shadow in the call (enzyme_dup before the pointer, the shadow after it){{$}}
  call void (ptr, ...) @__poseidon_optimize(ptr @sum, ptr %x, ptr %y, i32 %n) ; SUM
; LEAK: error: <unknown>:0:0: in function k {{.*}}: Poseidon: leak at call 0 in k cannot be a Poseidon site: argument 1 is a pointer the call passes to sink, whose body the pass cannot see; copy the argument into a local object, or pass its shadow in the call (enzyme_dup before the pointer, the shadow after it){{$}}
  call void (ptr, ...) @__poseidon_optimize(ptr @leak, ptr %x, ptr %y) ; LEAK
; SCAN: error: <unknown>:0:0: in function k {{.*}}: Poseidon: scan at call 0 in k cannot be a Poseidon site: argument 1 is a pointer the call indexes with a value that is not a constant; argument 2 is a pointer the call indexes with a value that is not a constant; copy the argument into a local object, or pass its shadow in the call (enzyme_dup before the pointer, the shadow after it){{$}}
  call void (ptr, ...) @__poseidon_optimize(ptr @scan, ptr %x, ptr %y, i32 %n) ; SCAN
; CLIMB: error: <unknown>:0:0: in function k {{.*}}: Poseidon: climb at call 0 in k cannot be a Poseidon site: argument 1 is a pointer the call passes to chain, which passes it on to itself at another offset; copy the argument into a local object, or pass its shadow in the call (enzyme_dup before the pointer, the shadow after it){{$}}
  call void (ptr, ...) @__poseidon_optimize(ptr @climb, ptr %x, ptr %y, i32 %n) ; CLIMB
  ret void
}

declare void @__poseidon_optimize(ptr, ...)
