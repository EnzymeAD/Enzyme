// --only ops --force replaces the headers and the per-op rows, among them a
// tile row the new runs do not write, and keeps the rows the other arms
// measured; a model of another processor is refused before anything runs.
// RUN: rm -rf %t && mkdir -p %t/bin
// RUN: cp %poseidon_calibrate %t/bin/
// RUN: printf '#!/bin/sh\nif [ "$1" = --device ]; then printf "GPU\\tsm_120\\n"; else echo run >> %t/runs; printf "# new\\n# native_arch=sm_120\\nfmul,double,9.5\\n"; fi\n' > %t/bin/poseidon-calibrate-ops-cuda
// RUN: printf '#!/bin/sh\n' > %t/bin/herbie-platform && chmod +x %t/bin/*
// RUN: printf '# old\n# native_arch=sm_120\nfadd,double,1\nfmul,double,2\nwmma_mma_m16n16k16,f16_f32,0.5\nstream_load,double,3\nlibrary_ozaki_rel,nm8,0.25\ninkernel_rel,f16_f32,0.125\n' > %t/cm.csv
// RUN: %t/bin/poseidon-calibrate --gpu 0 --only ops --force --python %t/bin/herbie-platform --out %t/cm.csv
// RUN: FileCheck --match-full-lines --input-file=%t/cm.csv %s
// RUN: sed 's/sm_120/sm_90/' %t/cm.csv > %t/other.csv && cp %t/other.csv %t/other.before && rm %t/runs
// RUN: not %t/bin/poseidon-calibrate --gpu 0 --only ops --force --out %t/other.csv 2>&1 | FileCheck --check-prefix=OTHER %s
// RUN: diff %t/other.before %t/other.csv && not ls %t/runs

// CHECK:      # new
// CHECK-NEXT: # native_arch=sm_120
// CHECK-NEXT: fmul,double,9.5
// CHECK-NEXT: stream_load,double,3
// CHECK-NEXT: library_ozaki_rel,nm8,0.25
// CHECK-NEXT: inkernel_rel,f16_f32,0.125
// CHECK-NOT:  {{.+}}

// OTHER: poseidon-calibrate: {{.*}}other.csv is not a model of sm_120, so its other rows cannot stay; delete it or pass another --out{{$}}
