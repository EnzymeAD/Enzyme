include "Common.td"

def : InactiveOp<"enzyme", "IgnoreDerivativesOp">;
def : InactiveOp<"enzyme", "DumpOp">;

def EnzymeTranspose : Inst<"TransposeOp", "enzyme">;

def TransposePermutation : GlobalExpr</*needsprimal*/0, /*needsshadow*/0, [{
  int64_t offset = gutils->width > 1 ? 1 : 0;
  SmallVector<int64_t> perm;
  perm.reserve(op.getPermutation().size() + offset);
  if (offset)
    perm.push_back(0);
  for (int64_t d : op.getPermutation())
    perm.push_back(d + offset);
  perm;
}]>;

def TransposeInversePermutation : GlobalExpr</*needsprimal*/0, /*needsshadow*/0, [{
  int64_t offset = gutils->width > 1 ? 1 : 0;
  ArrayRef<int64_t> origPerm = op.getPermutation();
  SmallVector<int64_t> invPerm(origPerm.size() + offset, 0);
  for (auto [i, d] : llvm::enumerate(origPerm))
    invPerm[d + offset] = static_cast<int64_t>(i) + offset;
  invPerm;
}]>;

def : MLIRDerivative<"enzyme", "TransposeOp", (Op $x),
                    [
                      (EnzymeTranspose (DiffeRet), (TransposeInversePermutation))
                    ],
                    (EnzymeTranspose (Shadow $x), (TransposePermutation))
                  >;
