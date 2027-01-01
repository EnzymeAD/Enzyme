; RUN: %python %S/../../../Poseidon/tools/calibrate/herbie_platform.py --csv %gpu_cost_model --output %t.rkt
; RUN: %python %S/Inputs/platform_operators.py %t.rkt > %t.ll
; RUN: %opt %t.ll %newLoadEnzyme -load-pass-plugin=%poseidon_test_programs/poseidon-test-model%shlibext -passes="evaluate-fpcore,lower-fpcore" -disable-output > %t.values
; RUN: FileCheck %s < %t.values
; RUN: grep -c '#:spec' %t.rkt > %t.declared
; RUN: grep -c ': reference ' %t.values | diff %t.declared -

; Poseidon parses, evaluates and lowers every operator the generated Herbie
; platform offers Herbie to answer with.

; CHECK: (not (TRUE))
; CHECK: (+.f32 #s(literal 1/2 binary32) #s(literal 1/2 binary32)): reference 1 binary64 1{{$}}
; CHECK: (erfc.f64 #s(literal 1/2 binary64)): reference 0.47950012218695348 binary64 0.479500122186953{{[0-9]+}}
; CHECK: (binary64->binary32 #s(literal 1/2 binary64)): reference 0.5 binary64 0.5
