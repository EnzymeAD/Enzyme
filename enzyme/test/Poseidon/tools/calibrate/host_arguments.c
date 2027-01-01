// The features of this host reach the CPU microbenchmark as one argument, as
// the first may be one the CPU lacks ("-avx"), and what an interrupted run left
// is no part of the model. The interpreter is a stand-in.
// REQUIRES: x86_64-linux
// RUN: rm -rf %t && mkdir %t
// RUN: printf '#!/bin/sh\n[ "$1" = -c ] && exit\necho "$*" > %t/arguments\nprintf "# native_arch=$3\\nfmul,double,9.5\\n"\n' > %t/python && chmod +x %t/python
// RUN: printf '# native_arch=generic\nfmul,double,9.5\nfmul,double,2\n' > %t/cm.csv.part
// RUN: %poseidon_calibrate --cpu native --only ops --python %t/python --out %t/cm.csv
// RUN: FileCheck --check-prefix=ARGUMENTS --input-file=%t/arguments %s
// RUN: FileCheck --match-full-lines --input-file=%t/cm.csv %s

// ARGUMENTS: ops_cpu.py --cpu {{[^ ]+}} --device {{.+}} --features={{[+-]}}

// CHECK:      # native_arch={{.+}}
// CHECK-NEXT: fmul,double,9.5
// CHECK-NOT:  {{.+}}
