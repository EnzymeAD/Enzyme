// Test -enzyme-no-type-error-level={0,1,2,3} for a loose-type fallback site
// (untyped memcpy): errors at levels 2 and 3, warns at level 1, silent at
// level 0.

// RUN: not %clang -std=c11 -g -O2 %s -S -emit-llvm -o /dev/null %loadClangEnzyme 2>&1 | FileCheck %s --check-prefix=ERR
// RUN: not %clang -std=c11 -g -O2 %s -S -emit-llvm -o /dev/null %loadClangEnzyme -mllvm -enzyme-no-type-error-level=2 2>&1 | FileCheck %s --check-prefix=ERR
// RUN: not %clang -std=c11 -g -O2 %s -S -emit-llvm -o /dev/null %loadClangEnzyme -mllvm -enzyme-no-type-error-level=3 2>&1 | FileCheck %s --check-prefix=ERR
// RUN: %clang -std=c11 -g -O2 %s -S -emit-llvm -o /dev/null %loadClangEnzyme -mllvm -enzyme-no-type-error-level=1 2>&1 | FileCheck %s --check-prefix=WARN
// RUN: %clang -std=c11 -g -O2 %s -S -emit-llvm -o /dev/null %loadClangEnzyme -mllvm -enzyme-no-type-error-level=0 2>&1 | FileCheck %s --allow-empty --check-prefix=SILENT

// ERR: error: {{.*}}Enzyme: Cannot deduce type of copy
// WARN: warning: {{.*}}Enzyme: Cannot deduce type of copy
// WARN-NOT: error:
// SILENT-NOT: Cannot deduce type

extern void __enzyme_autodiff(void *, ...);
extern int enzyme_dup;
extern int enzyme_const;

void copy_bytes(void *dst, void *src, unsigned long n) {
  __builtin_memcpy(dst, src, n);
}

void run(void *dst, void *ddst, void *src, void *dsrc, unsigned long n) {
  __enzyme_autodiff((void *)copy_bytes, enzyme_dup, dst, ddst, enzyme_dup, src,
                    dsrc, enzyme_const, n);
}
