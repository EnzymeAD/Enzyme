; RUN: echo "fadd,double,1" > %t.csv
; RUN: echo "fadd,1" >> %t.csv
; RUN: not %opt < %s %OPnewLoadEnzyme -passes="poseidon" -poseidon-cost-model=%t.csv -disable-output 2>&1 | FileCheck %s --check-prefix=LINE
; RUN: echo "fadd,double,1" > %t.csv
; RUN: echo "fadd,double,2" >> %t.csv
; RUN: not %opt < %s %OPnewLoadEnzyme -passes="poseidon" -poseidon-cost-model=%t.csv -disable-output 2>&1 | FileCheck %s --check-prefix=TWICE
; RUN: not %opt < %s %OPnewLoadEnzyme -passes="poseidon" -poseidon-cost-model=%t.missing -disable-output 2>&1 | FileCheck %s --check-prefix=MISSING

define double @f(double %x) {
  ret double %x
}

; LINE: error: {{.*}}.csv': line 2: expected <operation>,<type>,<cost>, found 'fadd,1'
; TWICE: error: {{.*}}.csv': line 2: second cost for fadd,double
; MISSING: error: {{.*}}.missing': {{[Nn]}}o such file or directory
