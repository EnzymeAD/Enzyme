// Under the C name a C input stays C next to a C++ one, whose link gets the C++
// runtime clang++ would take.
// RUN: rm -rf %t && mkdir %t && cp %s %t/new.c
// RUN: printf '#include <string>\nextern "C" int new_value(int);\nint main(int argc, char **argv) { return std::string(argv[0]).empty() + new_value(argc); }\n' > %t/main.cpp
// RUN: %poseidon_clang %t/new.c %t/main.cpp -o %t/exe
// RUN: %t/exe
// RUN: %poseidon_clang -### %t/new.c %t/main.cpp --target=x86_64-unknown-linux-gnu -o %t/exe 2>&1 | FileCheck --check-prefix=LINK %s
// RUN: %poseidon_clang -### %t/new.c %t/main.cpp --target=x86_64-unknown-linux-gnu -stdlib=libc++ -o %t/exe 2>&1 | FileCheck --check-prefix=LIBCXX %s
// RUN: %poseidon_clang -### %t/new.c %t/main.cpp --target=x86_64-unknown-linux-gnu -nostdlib++ -o %t/exe 2>&1 | FileCheck --check-prefix=NONE --implicit-check-not=stdc++ %s
// RUN: %poseidon_clang -### %t/new.c --target=x86_64-unknown-linux-gnu -o %t/exe 2>&1 | FileCheck --check-prefix=C --implicit-check-not=stdc++ %s

int new_value(int new) { return new - 1; }

// LINK: "-cc1"{{.*}} "-x" "c" "{{[^"]*}}new.c"
// LINK: "-cc1"{{.*}} "-x" "c++" "{{[^"]*}}main.cpp"
// LINK: "{{[^"]*}}ld{{(\.lld)?}}"{{.*}} "-lstdc++" "-lm"
// LIBCXX: "{{[^"]*}}ld{{(\.lld)?}}"{{.*}} "-lc++" "-lm"
// NONE: "{{[^"]*}}ld{{(\.lld)?}}"{{.*}} "-lm"
// C: "-cc1"{{.*}} "-x" "c" "{{[^"]*}}new.c"
