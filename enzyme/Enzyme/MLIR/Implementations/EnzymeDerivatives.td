include "Common.td"

def : InactiveOp<"enzyme", "IgnoreDerivativesOp">;
def : InactiveOp<"enzyme", "DumpOp">;

def EnzymeTranspose : Inst<"TransposeOp", "enzyme">;

def TransposeInversePermutation : GlobalExpr</*needsprimal*/0, /*needsshadow*/0, [{
  int64_t offset = gutils->width > 1 ? 1 : 0;
  ArrayRef<int64_t> origPerm = op.getPermutation();
  SmallVector<int64_t> invPerm(origPerm.size() + offset, 0);
  for (auto [i, d] : llvm::enumerate(origPerm))
    invPerm[d + offset] = static_cast<int64_t>(i) + offset;
  return invPerm;
}]>;

def : MemoryIdentityOp<"enzyme", "TransposeOp", [], [0], (Op $x),
                       [
                         (EnzymeTranspose (DiffeRet), (TransposeInversePermutation))
                       ]>;
