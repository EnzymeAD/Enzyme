include "Common.td"


def : RegionTerminatorOp<"vector", "YieldOp">;


def : MLIRDerivative<"vector", "FMAOp", (Op $x, $y, $z),
                    [
                      (CheckedMulF (DiffeRet), $y),
                      (CheckedMulF (DiffeRet), $x),
                      (DiffeRet)
                    ]
                  >;
