// --gpu counts among the devices the vendor's variable lists, as every program
// the calibrator runs does; a UUID is taken as it is. The stand-in tool names
// the device after the variable it sees.
// RUN: rm -rf %t && mkdir -p %t/bin
// RUN: cp %poseidon_calibrate %t/bin/
// RUN: printf '#!/bin/sh\nprintf "GPU $CUDA_VISIBLE_DEVICES\\tsm_120\\n"\n' > %t/bin/poseidon-calibrate-ops-cuda && chmod +x %t/bin/poseidon-calibrate-ops-cuda
// RUN: cp %cost_models/cm_sm_120_synthetic_library.csv %t/cm.csv
// RUN: env -u CUDA_VISIBLE_DEVICES %t/bin/poseidon-calibrate --gpu 1 --only ozaki --out %t/cm.csv | FileCheck --check-prefix=ONE %s
// RUN: env CUDA_VISIBLE_DEVICES=2,3 %t/bin/poseidon-calibrate --gpu 1 --only ozaki --out %t/cm.csv | FileCheck --check-prefix=THREE %s
// RUN: env CUDA_VISIBLE_DEVICES=2,3 %t/bin/poseidon-calibrate --only ozaki --out %t/cm.csv | FileCheck --check-prefix=TWO %s
// RUN: env CUDA_VISIBLE_DEVICES=2,3 %t/bin/poseidon-calibrate --gpu GPU-5a --only ozaki --out %t/cm.csv | FileCheck --check-prefix=UUID %s
// RUN: not env CUDA_VISIBLE_DEVICES=2,3 %t/bin/poseidon-calibrate --gpu 2 --only ozaki --out %t/cm.csv 2>&1 | FileCheck --check-prefix=NONE %s

// ONE: poseidon-calibrate: device GPU1 (sm_120, id 1)
// TWO: poseidon-calibrate: device GPU2 (sm_120, id 2)
// THREE: poseidon-calibrate: device GPU3 (sm_120, id 3)
// UUID: poseidon-calibrate: device GPUGPU5a (sm_120, id GPU-5a)
// NONE: poseidon-calibrate: no GPU with id 2 is visible to this build's microbenchmarks:
// NONE-NEXT:   CUDA_VISIBLE_DEVICES=2,3 lists no device 2{{$}}
