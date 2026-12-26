include "Common.td"

def : MLIRDerivative<"complex", "AddOp", (Op $x, $y),
                    [
                      (DiffeRet),
                      (DiffeRet),
                    ]
                  >;

def : MLIRDerivative<"complex", "SubOp", (Op $x, $y),
                    [
                      (DiffeRet),
                      (ComplexNeg(DiffeRet)),
                    ]
                  >;

def : MLIRDerivative<"complex", "NegOp", (Op $x),
                    [
                      (ComplexNeg (DiffeRet))
                    ]
                  >;

def : MLIRDerivative<"complex", "MulOp", (Op $x, $y),
                    [
                      (CheckedComplexMul (DiffeRet), $y),
                      (CheckedComplexMul (DiffeRet), $x)
                    ]
                  >;

def : MLIRDerivative<"complex", "DivOp", (Op $x, $y),
                    [
                      (CheckedComplexDiv (DiffeRet), $y),
                      (ComplexNeg
                        (ComplexMul
                          (CheckedComplexDiv (DiffeRet), $y),
                          (ComplexDiv $x, $y)
                        )
                      )
                    ],
                    (CheckedComplexDiv
                      (ComplexSub
                        (SelectIfActive $x,
                          (ComplexMul (Shadow $x), $y),
                          (ComplexConstant<"0"> $x)
                        ),
                        (SelectIfActive $y,
                          (ComplexMul (Shadow $y), $x),
                          (ComplexConstant<"0"> $y)
                        )
                      ),
                      (ComplexMul $y, $y)
                    )
                  >;

def : MLIRDerivative<"complex", "ImOp", (Op $x),
                    [
                      (ComplexCreate
                        (TypeOf $x),
                        (ConstantFP<"0", "arith", "ConstantOp">),
                        (NegF (DiffeRet))
                      )
                    ],
                    (ComplexIm (Shadow $x))
                  >;

def : MLIRDerivative<"complex", "ReOp", (Op $x),
                    [
                      (ComplexCreate
                        (TypeOf $x),
                        (DiffeRet),
                        (ConstantFP<"0", "arith", "ConstantOp">)
                      )
                    ],
                    (ComplexRe (Shadow $x))
                  >;

def : MLIRDerivative<"complex", "CreateOp", (Op $re, $im),
                    [
                      (ComplexRe (DiffeRet)),
                      (NegF (ComplexIm (DiffeRet)))
                    ]
                  >;

def : MLIRDerivative<"complex", "SinOp", (Op $x),
                    [
                      (CheckedComplexMul (DiffeRet), (ComplexCos $x))
                    ]
                  >;

def : MLIRDerivative<"complex", "CosOp", (Op $x),
                    [
                      (CheckedComplexMul (DiffeRet), (ComplexNeg (ComplexSin $x)))
                    ]
                  >;

def : MLIRDerivative<"complex", "TanOp", (Op $x),
                    [
                      (CheckedComplexDiv
                        (DiffeRet),
                        (ComplexMul (ComplexCos $x):$c, $c)
                      )
                    ]
                  >;

def : MLIRDerivative<"complex", "Atan2Op", (Op $y, $x),
                    [
                      (CheckedComplexMul
                        (DiffeRet),
                        (ComplexDiv
                          $x,
                          (ComplexAdd (ComplexMul $x, $x), (ComplexMul $y, $y))
                        )
                      ),
                      (CheckedComplexMul
                        (DiffeRet),
                        (ComplexDiv
                          (ComplexNeg $y),
                          (ComplexAdd (ComplexMul $x, $x), (ComplexMul $y, $y))
                        )
                      )
                    ]
                  >;

def : MLIRDerivative<"complex", "TanhOp", (Op $x),
                    [
                      (CheckedComplexMul
                        (DiffeRet),
                        (ComplexSub
                          (ComplexConstant<"1.0"> $x),
                          (ComplexMul (ComplexTanh $x):$t, $t)
                        )
                      )
                    ]
                  >;

def : MLIRDerivative<"complex", "ExpOp", (Op $x),
                    [
                      (CheckedComplexMul (DiffeRet), (ComplexExp $x))
                    ]
                  >;

def : MLIRDerivative<"complex", "Expm1Op", (Op $x),
                    [
                      (CheckedComplexMul (DiffeRet), (ComplexExp $x))
                    ]
                  >;

def : MLIRDerivative<"complex", "RsqrtOp", (Op $x),
                    [
                      (CheckedComplexMul
                        (DiffeRet),
                        (ComplexDiv
                          (ComplexNeg (ComplexRsqrt $x)),
                          (ComplexMul (ComplexConstant<"2.0"> $x), $x)
                        )
                      )
                    ]
                  >;

def : MLIRDerivative<"complex", "SqrtOp", (Op $x),
                    [
                      (Arith_Select
                        (ComplexEq $x, (ComplexConstant<"0"> $x):$zero),
                        $zero,
                        (ComplexDiv
                          (DiffeRet),
                          (ComplexMul (ComplexConstant<"2.0"> $x), (ComplexSqrt $x))
                        )
                      )
                    ]
                  >;

def : MLIRDerivative<"complex", "PowOp", (Op $x, $y),
                    [
                      (CheckedComplexMul
                        (DiffeRet),
                        (ComplexMul
                          $y,
                          (ComplexPow $x, (ComplexSub $y, (ComplexConstant<"1.0"> $y)))
                        )
                      ),
                      (CheckedComplexMul
                        (DiffeRet),
                        (Arith_Select
                          (ComplexEq $x, (ComplexConstant<"0"> $x):$pzero),
                          $pzero,
                          (ComplexMul (ComplexPow $x, $y), (ComplexLog $x))
                        )
                      )
                    ]
                  >;

def : MLIRDerivative<"complex", "PowiOp", (Op $x, $y),
                    [
                      (Arith_Select
                        (CmpI (Arith_EQ), $y, (ConstantInt<"0", "arith", "ConstantOp"> $y)),
                        (ComplexConstant<"0"> $x),
                        (CheckedComplexMul
                          (DiffeRet),
                          (ComplexMul
                            (ComplexCreate
                              (TypeOf $x),
                              (SItoF (ComplexElementType), $y):$n,
                              (ConstantFP<"0", "arith", "ConstantOp"> $n)
                            ),
                            (ComplexPowi
                              $x,
                              (SubI $y, (ConstantInt<"1", "arith", "ConstantOp"> $y)),
                              (NoFastMathAttr)
                            )
                          )
                        )
                      ),
                      (InactiveArg)
                    ]
                  >;

def : MLIRDerivative<"complex", "LogOp", (Op $x), 
                    [
                      (CheckedComplexDiv (DiffeRet), $x)
                    ]
                  >;

def : MLIRDerivative<"complex", "Log1pOp", (Op $x),
                    [
                      (CheckedComplexDiv
                        (DiffeRet),
                        (ComplexAdd $x, (ComplexConstant<"1"> $x)))
                    ]
                  >;

def : MLIRDerivative<"complex", "AbsOp", (Op $x),
                    [
                      (ComplexCreate
                        (TypeOf $x),
                        (MulF (DiffeRet), (ComplexRe (ComplexSign $x):$s)),
                        (NegF (MulF (DiffeRet), (ComplexIm $s)))
                      )
                    ],
                    (AddF
                      (MulF (ComplexRe (Shadow $x)), (ComplexRe (ComplexSign $x):$s)),
                      (MulF (ComplexIm (Shadow $x)), (ComplexIm $s))
                    )
                  >;

def : MLIRDerivative<"complex", "ConjOp", (Op $x),
                    [
                      (ComplexConj (DiffeRet))
                    ]
                  >;

// With s = sign(x), dsign(x) = i * s * Im(conj(s) * dx) / |x|
def : MLIRDerivative<"complex", "SignOp", (Op $x),
                    [
                      (Arith_Select
                        (ComplexEq $x, (ComplexConstant<"0"> $x):$zero),
                        $zero,
                        (ComplexCreate
                          (TypeOf $x),
                          (MulF
                            (DivF
                              (AddF
                                (MulF
                                  (ComplexRe (DiffeRet)),
                                  (ComplexIm
                                    (ComplexCreate
                                      (TypeOf $x),
                                      (DivF (ComplexRe $x), (ComplexAbs $x):$abs),
                                      (DivF (ComplexIm $x), $abs)
                                    ):$sign
                                  )
                                ),
                                (MulF (ComplexIm (DiffeRet)), (ComplexRe $sign))
                              ),
                              $abs
                            ):$k,
                            (ComplexIm $sign)
                          ),
                          (MulF $k, (ComplexRe $sign))
                        )
                      )
                    ],
                    (Arith_Select
                      (ComplexEq $x, (ComplexConstant<"0"> $x):$zero),
                      $zero,
                      (ComplexCreate
                        (TypeOf $x),
                        (MulF
                          (DivF
                            (SubF
                              (MulF
                                (ComplexRe (Shadow $x)),
                                (ComplexIm
                                  (ComplexCreate
                                    (TypeOf $x),
                                    (DivF (ComplexRe $x), (ComplexAbs $x):$abs),
                                    (DivF (ComplexIm $x), $abs)
                                  ):$sign
                                )
                              ),
                              (MulF (ComplexIm (Shadow $x)), (ComplexRe $sign))
                            ),
                            $abs
                          ):$k,
                          (ComplexIm $sign)
                        ),
                        (NegF (MulF $k, (ComplexRe $sign)))
                      )
                    )
                  >;

// angle(x) = Im(log(x)), so dangle(x) = Im(dx / x)
def : MLIRDerivative<"complex", "AngleOp", (Op $x),
                    [
                      (Arith_Select
                        (ComplexEq $x, (ComplexConstant<"0"> $x):$zero),
                        $zero,
                        (ComplexDiv
                          (ComplexCreate
                            (TypeOf $x),
                            (ConstantFP<"0", "arith", "ConstantOp">),
                            (NegF (DiffeRet))
                          ),
                          $x
                        )
                      )
                    ],
                    (Arith_Select
                      (ComplexEq $x, (ComplexConstant<"0"> $x):$zero),
                      (ComplexIm $zero),
                      (ComplexIm (ComplexDiv (Shadow $x), $x))
                    )
                  >;
