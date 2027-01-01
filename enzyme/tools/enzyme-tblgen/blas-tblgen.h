#ifndef ENZYME_TBLGEN_BLAS_TBLGEN_H
#define ENZYME_TBLGEN_BLAS_TBLGEN_H

#include "llvm/ADT/SmallString.h"
#include "llvm/TableGen/Record.h"

class TGPattern;

void emitBlasDerivatives(const llvm::RecordKeeper &RK, llvm::raw_ostream &os);
bool hasActiveRevRule(const TGPattern &pattern);
bool hasDiffeRet(const llvm::Init *resultTree);
std::string shadowUseCond(const TGPattern &pattern, llvm::StringRef argName,
                          bool forward);
/// Whether dag applies the operator named name, at any depth.
bool containsDef(const llvm::DagInit *dag, llvm::StringRef name);
llvm::SmallString<80> ValueType_helper(const TGPattern &pattern, ssize_t actPos,
                                       const llvm::DagInit *ruleDag);

#endif // ENZYME_TBLGEN_BLAS_TBLGEN_H
