// poseidon-explain's source and diff on recorded explanations: each rewrite put
// into the source where clang's AST places it.
// DEFINE: %{dir} = %S/../../../Inputs/explain/formatter
// DEFINE: %{explain} = %poseidon_explain %{dir}/cancellation.explain.json
// RUN: rm -rf %t && mkdir %t
// RUN: %{explain} --format source --source %{dir}/formatter.cpp --clang %clang | FileCheck --check-prefix=SOURCE %s
// RUN: %{explain} --format diff --source %{dir}/formatter.cpp --clang %clang | FileCheck --check-prefix=DIFF %s
// RUN: %poseidon_explain %{dir}/rotation.explain.json --format source --source %{dir}/formatter_rotation.cpp --clang %clang | FileCheck --check-prefix=ROT-SOURCE %s
// RUN: %{explain} %{dir}/overlap.explain.json --format source --source %{dir}/formatter.cpp --clang %clang 2>&1 | FileCheck --check-prefix=OVERLAP %s
// RUN: %poseidon_explain %{dir}/mixed.explain.json --format source --source %{dir}/formatter_rotation.cpp --clang %clang | FileCheck --check-prefix=MIXED %s
// RUN: sed '15s|^    out\[i\] = |/*\o303\o251*/out[i]=|' %{dir}/formatter.cpp > %t/formatter.cpp
// RUN: %{explain} --format source --source %t/formatter.cpp --clang %clang | FileCheck --check-prefix=UTF8 %s

// SOURCE: {{^}}    out[i] = 0.5;  // Poseidon: series approximation of (1.0 - cos(x[i])) / (x[i] * x[i]) [A0_1], modelled error 1.2e-16{{$}}

// DIFF: --- a/formatter.cpp
// DIFF-NEXT: +++ b/formatter.cpp
// DIFF: {{^}}-    out[i] = (1.0 - std::cos(x[i])) / (x[i] * x[i]);
// DIFF-NEXT: {{^}}+    out[i] = 0.5;  // Poseidon

// The two library calls of one FP subgraph move to float, each where it is
// written, with its operands cast.
// ROT-SOURCE: {{^}}    double angle = std::sqrt(x * x + y * y + z * z);{{$}}
// ROT-SOURCE-NEXT: {{^}}    double s = (double)sinf((float)(0.5 * angle)) / angle;  // Poseidon: sin in float [P0_10]{{$}}
// ROT-SOURCE-NEXT: {{^}}    q[4 * i] = (double)cosf((float)(0.5 * angle));  // Poseidon: cos in float [P0_10]{{$}}
// ROT-SOURCE-NEXT: {{^}}    q[4 * i + 1] = s * x;{{$}}

// A second explanation of kernel applies A1_1 to the expression A0_1 rewrote.
// OVERLAP: poseidon-explain: A1_1 overlaps an earlier rewrite; shown as a comment
// OVERLAP: {{^}}    // Poseidon: algebraic rewrite at binary64: not applied, it overlaps an earlier rewrite [A1_1], modelled error 1.2e-16{{$}}
// OVERLAP-NEXT: {{^}}    out[i] = 0.5;  // Poseidon: series approximation of (1.0 - cos(x[i])) / (x[i] * x[i]) [A0_1], modelled error 1.2e-16{{$}}

// Changes to different formats render each operation in its own type.
// MIXED: {{^}}    double s = (double)sinf((float)(0.5 * angle)) / angle;  // Poseidon: sin in float [P0_10]{{$}}
// MIXED-NEXT: {{^}}    q[4 * i] = (double)cosf((_Float16)(0.5 * angle));  // Poseidon: cos in half [P0_10]{{$}}

// Line 15 with a two-byte character in a comment, keeping the byte columns.
// UTF8: {{^}}/*{{.+}}*/out[i]=0.5;  // Poseidon: series approximation
