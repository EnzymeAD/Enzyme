/*
* Design:
*/

class BLASType<int _n, bit _active> { 
  int nelem = _n; 
  bit active = _active;
}

// scalar types
def len     : BLASType<1, 0>; // num of elements
def hbw     : BLASType<1, 0>; // half matrix-bandwith}
def bw      : BLASType<1, 0>; // matrix-bandwith}
def fp      : BLASType<1, 1>; // floating point (complex for c/z)
def real_fp : BLASType<1, 1>; // real floating point even for complex c/z
def fp_out  : BLASType<1, 1>; // mutable single-element fp output pointer

// packed array of size ( n * (n  + 1) / 2 )
class ap<list<string> _args> : BLASType<1, 1> {
  list<string> args = _args;
}
class vinc<list<string> _args> : BLASType<2, 1> {
  list<string> args = _args;
}
class mld<list<string> _args> : BLASType<2, 1> {
  list<string> args = _args;
}

class blas_modes<list<string> _modes> : BLASType<1, 0> {
  list<string> modes = _modes;
}

// cblas_layout must(!) always be called layout, or the world will burn
def cblas_layout  : blas_modes<["CblasRowMajor","CblasColMajor"]>;
def uplo          : blas_modes<["U","L","G"]> ;
def cblas_uplo    : blas_modes<["CblasUpper","CblasLower"]> ;
def trans         : blas_modes<["N","T","C"]> ;
def cblas_trans   : blas_modes<["CblasNoTrans","CblasTrans","CblasConjTrans"]> ;
def diag          : blas_modes<["U","N"]> ;
def cblas_diag    : blas_modes<["CblasUnit","CblasNonUnit"]> ;
def side          : blas_modes<["L", "R"]> ;
def cblas_side    : blas_modes<["CblasLeft","CblasRight"]>;
def info          : blas_modes<[]>;


class CallBlasPattern<dag patternToMatch, list<string> mutables, list<BLASType> paramTypes, 
                      list<dag> resultOps, dag forwardOps = (AssertingInactiveArg)> {
  dag PatternToMatch = patternToMatch;
  list<BLASType> inputTypes = paramTypes;
  list<dag> ArgDerivatives = resultOps;
  list<string> mutable = mutables;
  dag ArgDuals = forwardOps;
  bit cacheAfterPrimal = 0;
  // Emit reverse-mode ArgDerivatives in reverse argument order.
  bit reverseRuleOrder = 0;
  // Emit reverse-mode ArgDerivatives in this order of the active arguments.
  list<string> ruleOrder = [];
  // Set to 1 once the reverse-mode rules handle complex types (c/z).
  bit supportsComplexReverse = 0;
  // Scalar the routine returns (through a trailing pointer under cuBLAS v2):
  // [fp] for dot/dotu/dotc, [real_fp] for nrm2/asum (real even for c/z).
  list<BLASType> ret = [];
  // Name of the routine in the BLAS library, if it is not the record name
  // (rscal is {cs,zd}scal, trmm_oop is the cuBLAS trmm).
  string symbol = "";
  // Type letters of the c and z symbols, when they also spell the real type
  // (scnrm2/dznrm2, csscal/zdscal).
  list<string> complexLetters = ["c", "z"];
}


class MagicInst : Inst<"blas">;
def Rows : MagicInst; // given a transpose, normal rows, normal cols get the true rows, aka normal rows if N else normal cols
def Concat : MagicInst;

class Binop<string _s, list<string> _tys> {
  string s = _s;
  list<string> tys = _tys;
}
def Add : Binop<"Add", ["intType", "intType"]>;
def BFMul : Binop<"FMul", ["fpType", "fpType"]>;
// Quotient that is zero where the divisor is zero; the divisor is evaluated
// once.
def BFDivOrZero : Binop<"FDivOrZero", ["fpType", "fpType"]>;
def BRealFDivOrZero : Binop<"FDivOrZero", ["realFpType", "realFpType"]>;
def ISelect : Binop<"Select", ["Builder2.getInt1Ty()", "intType", "intType"]>;

// (BlasConj $alpha): conj(alpha) on complex types, alpha on real ones.
// (BlasConj $alpha, $trans): as above, but alpha itself if trans is 'T'.
// (BlasConj $alpha, $trans, $ifN): as above, and alpha itself if ifN is not 'N'.
def BlasConj : MagicInst;
// (BlasConjIfNotC x, $trans): conj(x) on complex types unless $trans is 'C'.
def BlasConjIfNotC : MagicInst;
// (BlasConjIfC dag, $trans): conj(dag) on complex types only if $trans is 'C'.
def BlasConjIfC;
// (RealPart dag): extracts the real part of a complex scalar result.
def RealPart;
// (BlasHalf dag): halves a real or complex scalar result.
def BlasHalf;
def ToComplex : MagicInst;
def IfComplex;
// (KeepResult dag): in a Seq, dag gives the result of the Seq although it is
// not its last element.
def KeepResult;

// (PrimalRet): the scalar the call being differentiated returned, where its
// derivative can read it (the call is kept in forward mode, or its value is
// kept for the reverse pass), and a recomputation of the primal call
// otherwise. A forward rule that reads it is emitted after the call.
def PrimalRet : MagicInst;

// Vector inner product: lowers to BlasCall<"dot"> on real types, and to
// callDotC / callRealDotC on complex types (avoiding the Fortran zdotc_ ABI
// hazard).
class BlasDot<bit _isConj, bit _realPart> {
  bit isConj = _isConj;
  bit realPart = _realPart;
}
class DotC<string _tmp=""> : BlasDot<1, 0> { string unused = _tmp; }
class DotU<string _tmp=""> : BlasDot<0, 0> { string unused = _tmp; }
class RealDotC<string _tmp=""> : BlasDot<1, 1> { string unused = _tmp; }

def side_to_trans : MagicInst;
// (trans_to_side $trans): 'L' if trans is 'N', and 'R' otherwise.
def trans_to_side : MagicInst;

// (HermTrans $trans): the flag of a shadow that a reverse rule applies
// conjugate transposed: 'C' on complex types, and $trans itself on real ones,
// where it is the transpose the rule already passes.
def HermTrans : MagicInst;

def is_left : MagicInst;

def First : MagicInst;
def Lookup : MagicInst;
def LoadLookup : MagicInst;

class FAdd<string _tmp=""> {
  string unused = _tmp;
}

// (ld $A, $transa, $lda, $rowsT, $rowsN): the leading dimension of A as it is
// passed to the derivative. That is $lda, unless A was cached: the cache is
// contiguous, so its leading dimension is the inner dimension of A ($rowsN
// when $transa is 'N' and $rowsT otherwise for ColMajor, swapped for
// CblasRowMajor).
def ld : MagicInst;

// (MatLD $layout, $m, $n): the contiguous leading dimension of an m x n matrix
// ($n for CblasRowMajor, $m otherwise).
def MatLD : MagicInst;

// placeholder name; when guardFlag and guardScalar are set on a forward-mode
// call, skip the CPU call when that FirstUse flag has already been consumed
// and both the scalar and its shadow (if active) are zero.
class BlasCall<string _s, string _guardFlag = "", string _guardScalar = ""> {
  string s = _s;
  string guardFlag = _guardFlag;
  string guardScalar = _guardScalar;
}

// only applicable to arguments being modified
// will cache the input values to be used later
class input<string _name> {
  string name = _name;
}

class Constant<string _value> {
  string value = _value;
}
class RealConstant<string _value> {
  string value = _value;
}
class Char<string _value> {
  string value = _value;
}
class Alloca<int _value> {
  int value = _value;
}

class transpose<string _name> {
  string name = _name;
}

// alsoUpdates is as for BlasHelper below.
class Seq<list<string> _args = [], list<string> _vars = [],
          list<string> _alsoUpdates = []> {
  list<string> args = _args;
  list<string> vars = _vars;
  list<string> alsoUpdates = _alsoUpdates;
}

class For<string idx_, bit offset_> {
  string idx = idx_;
  bit offset = offset_;
}

class FirstUse<string var_> {
  string var = var_;
}

// Forward mode only: emits its operands after the call being differentiated.
def AfterPrimal;

// Emits its operands if all of the arguments named in req are active. In
// reverse mode req is the one vector or matrix whose shadow the operands
// update in place of its own rule (see alsoUpdates), using only arguments that
// this rule uses.
class GuardedSeq<list<string> _req> {
  list<string> req = _req;
}

class use<string _name> {
  string name = _name;
}

class FrobInnerProd<string _tmp> {
  string unused = _tmp;
}

// Helper function in Utils.cpp invoked with the DAG's arguments.
// alsoUpdates lists additional primal arguments whose shadows the helper
// updates in place, so their later standalone reverse rules are skipped when
// this rule's target argument is active.
// consts are extra C++ arguments passed after bundles (and before cond in
// forward mode). returnsScalar marks helpers that return a scalar adjoint.
class BlasHelper<string _fn, list<string> _alsoUpdates = [],
                 list<string> _consts = [], bit _returnsScalar = 0> {
  string fn = _fn;
  list<string> alsoUpdates = _alsoUpdates;
  list<string> consts = _consts;
  bit returnsScalar = _returnsScalar;
  // Emit nothing at all on real types.
  bit complexOnly = 0;
}

// (MatAxpby $layout, $m, $n, alpha, X, ldx, beta, Y):
// Y = beta * Y + alpha * X for m x n matrices.
// (MatAxpby $layout, $m, $n, alpha, X, ldx, Y):
// Y += alpha * X for m x n matrices.
// (MatAxpby $layout, $m, $n, beta, Y):
// Y = beta * Y
// (MatAxpby $layout, $m, $n, alpha, X, ldx, beta, Y, Z):
// Z = beta * Y + alpha * X (cuBLAS C API only)
class MatAxpby<string _tmp> : BlasHelper<"callMatAxpby"> {
  string unused = _tmp;
}

// (VecScal $n, beta, y):
// y = beta * y for the n elements of y. Unlike scal, this clears y without
// reading it if beta is zero, and scales it if its increment is negative.
class VecScal<string _tmp> : BlasHelper<"callVecScal"> {
  string unused = _tmp;
}

// A reverse rule applies the adjoint of the operator it differentiates. For
// op(A) that is A^H for 'N' and A for 'C', which transpose<"trans"> selects,
// but conj(A) for 'T' (and for a complex symmetric A), which BLAS cannot
// apply. Conjugating the whole update supplies it,
//   y += s * conj(A) * x   <=>   conj(y) += conj(s) * A * conj(x),
// so such a rule conjugates the shadows it reads and writes in place around
// the call, and passes the scalar unconjugated. These emit nothing on real
// types, where a rule that uses them is the real rule.
//
// (VecConj $n, x): x = conj(x) for the n elements of x.
// (MatConj $layout, $m, $n, A): A = conj(A) for the m x n matrix A.
// The IfTrans forms take a transpose flag first and act only if it is 'T'.
class ConjInPlace<bit _isMat, bit _ifTrans>
    : BlasHelper<"callConjInPlace", [],
                 [!if(_isMat, "/*isMat=*/true", "/*isMat=*/false"),
                  !if(_ifTrans, "/*ifTrans=*/true", "/*ifTrans=*/false")]> {
  let complexOnly = 1;
}
class VecConj<string _tmp> : ConjInPlace<0, 0> { string unused = _tmp; }
class MatConj<string _tmp> : ConjInPlace<1, 0> { string unused = _tmp; }
class VecConjIfTrans<string _tmp> : ConjInPlace<0, 1> { string unused = _tmp; }
class MatConjIfTrans<string _tmp> : ConjInPlace<1, 1> { string unused = _tmp; }

// (TriConj $layout, $uplo, $n, A): A = conj(A) in the uplo triangle of the
// n x n matrix A, leaving the other triangle untouched.
class TriConj<string _tmp> : BlasHelper<"callTriConjInPlace"> {
  let complexOnly = 1;
  string unused = _tmp;
}

// (ConjAxpy $n, alpha, x, y):
// y += alpha * conj(x) for complex vectors.
class ConjAxpy<string _tmp> : BlasHelper<"callConjAxpy"> {
  string unused = _tmp;
}

// (DotSubAddU/C $n, x, y, accum, res):
// Writes *res = dot(x, y) if accum == 0, else *res += dot(x, y).
class DotSubAddU<string _tmp>
    : BlasHelper<"callDotSubAddImpl", [], ["/*isConj=*/false"]> {
  string unused = _tmp;
}
class DotSubAddC<string _tmp>
    : BlasHelper<"callDotSubAddImpl", [], ["/*isConj=*/true"]> {
  string unused = _tmp;
}

// (ScalarZero res):
// Clears a single scalar output slot *res = 0.
class ScalarZero<string _tmp> : BlasHelper<"callScalarZero"> {
  string unused = _tmp;
}

// (GemvRevA $layout, $transa, $m, $n, alpha, x, dy, dA):
// Complex reverse-mode gemv adjoint w.r.t. A across transa in {N, T, C}.
class GemvRevA<string _tmp> : BlasHelper<"callGemvRevA"> {
  string unused = _tmp;
}

// (LacpyRev $layout, $uplo, $m, $n, dA, dB):
// Accumulates uplo(dA) += uplo(dB) and clears uplo(dB) = 0.
class LacpyRev<string _tmp> : BlasHelper<"callLacpyRev", ["B"]> {
  string unused = _tmp;
}

// (MatZero $layout, $uplo, $m, $n, Y):
// Clears the part of the m x n matrix Y selected by uplo without reading it:
// the upper or the lower trapezoid, or all of Y for any other uplo.
class MatZero<string _tmp> : BlasHelper<"callMatZero"> {
  string unused = _tmp;
}

// (SpmvDiagUpdate $layout, $uplo, $n, $alpha, $x, $y, $ap):
// Subtracts alpha * x_i * y_i from the i-th diagonal element of the packed
// symmetric matrix ap, removing the double-counting from spr2.
class SpmvDiagUpdate<string _tmp> : BlasHelper<"callSpmvDiagUpdate"> {
  string unused = _tmp;
}

// (TriMatMulAdd $layout, side, $uplo, $trans, $diag, $m, $n, alpha, dA, B, ldb, dB[, guardAlpha]):
// dB += alpha * op(tri(dA)) * B if side is left, and
// dB += alpha * B * op(tri(dA)) otherwise, where tri(dA) is the triangle of dA
// selected by uplo, without its diagonal if diag is unit.
class TriMatMulAdd<string _tmp> : BlasHelper<"callTriMatMulAdd"> {
  string unused = _tmp;
}

// (TriVecMulAdd $layout, $uplo, $trans, $diag, $n, alpha, dA, x, dx):
// dx += alpha * op(tri(dA)) * x, where tri(dA) is the triangle of dA selected
// by uplo, without its diagonal if diag is unit.
class TriVecMulAdd<string _tmp> : BlasHelper<"callTriVecMulAdd"> {
  string unused = _tmp;
}

// (TriRank1Update $layout, $uplo, $trans, $diag, $n, alpha, u, v, dA):
// dA += alpha * tri(u * v^T) if trans is normal, and
// dA += alpha * tri(v * u^T) otherwise, accumulating into the uplo triangle of
// dA, skipping the diagonal if diag is unit. On complex types, conjugates the
// appropriate operand for trans in {N, T, C}.
class TriRank1Update<string _tmp> : BlasHelper<"callTriRank1Update"> {
  string unused = _tmp;
}

// (TriMatAxpby $layout, $uplo, $n, alpha, X, ldx, beta, Y):
// tri(Y) = beta * tri(Y) + alpha * tri(X) for the triangle selected by uplo
// of the n x n matrices X and Y.
// (TriMatAxpby $layout, $uplo, $n, alpha, X, ldx, Y):
// tri(Y) += alpha * tri(X).
// (TriMatAxpby $layout, $uplo, $n, beta, Y):
// tri(Y) = beta * tri(Y)
class TriMatAxpby<string _tmp> : BlasHelper<"callTriMatAxpby"> {
  string unused = _tmp;
}

// (SyrkRevA $layout, $uplo, $trans, $n, $k, $alpha, A, lda, dC, dA):
// Updates dA += alpha * (dC + dC^T) * A if trans is normal, and
// dA += alpha * A * (dC + dC^T) otherwise, where dC is stored in its uplo
// triangle (so the diagonal contributes with weight 2). On complex types,
// computes dA += conj(alpha) * (dC + dC^T) * conj(A) by conjugating tri(dC)
// and dA in place around the call.
class SyrkRevA<string _tmp> : BlasHelper<"callSyrkRevA"> {
  string unused = _tmp;
}

class HermZeroDiagImag<string _tmp> : BlasHelper<"callHermZeroDiagImag"> {
  string unused = _tmp;
}
class SymvRevA<string _tmp> : BlasHelper<"callSymvRevA"> {
  string unused = _tmp;
}
class SpmvRevA<string _tmp> : BlasHelper<"callSpmvRevA"> {
  string unused = _tmp;
}
class HemvRevA<string _tmp> : BlasHelper<"callHemvRevA"> {
  string unused = _tmp;
}
class HpmvRevA<string _tmp> : BlasHelper<"callHpmvRevA"> {
  string unused = _tmp;
}
class HemmRevA<string _tmp> : BlasHelper<"callHemmRevA"> {
  string unused = _tmp;
}
class TriInnerProd<string _tmp>
    : BlasHelper<"callTriInnerProdImpl", [], ["/*hermDiag=*/false"], 1> {
  string unused = _tmp;
}
class HermTriInnerProd<string _tmp>
    : BlasHelper<"callTriInnerProdImpl", [], ["/*hermDiag=*/true"], 1> {
  string unused = _tmp;
}

// (TriSolveAdjA $layout, $side, $uplo, $transa, transaT, $diag, $m, $n, $alpha,
//               A, lda, X, ldx, dB, dA):
// Reverse-mode adjoint w.r.t. A and B for op(A) X = alpha B (left) or
// X op(A) = alpha B (right). Solves dB := op(A)^{-T} dB (or dB op(A)^{-T}) in
// place, accumulates dA -= tri(dB X^T) (and transposed/right variants) into the
// uplo triangle of dA (skipping the diagonal if diag is unit), and scales dB
// by alpha.
class TriSolveAdjA<string _tmp> : BlasHelper<"callTriSolveAdjA", ["B"]> {
  string unused = _tmp;
}

// (TriRankKUpdate $layout, side, $uplo, $transa, $diag, $m, $n, alpha,
//                 dB, B, ldb, dA):
// Accumulates alpha * op1 * op2 into the uplo triangle of dA (skipping the
// diagonal if diag is unit), where (op1, op2) is:
//   (L, N): (dB, B^T)   (L, T): (B, dB^T)
//   (R, N): (B^T, dB)   (R, T): (dB^T, B)
class TriRankKUpdate<string _tmp> : BlasHelper<"callTriRankKUpdate"> {
  string unused = _tmp;
}

// (TriSolve $layout, $uplo, trans, $diag, $n, $nrhs, A, lda, dB):
// Solves op(A) X = dB in place in dB, dispatching to trsv when nrhs == 1 and
// trsm otherwise.
class TriSolve<string _tmp> : BlasHelper<"callTriSolve"> {
  string unused = _tmp;
}

// (PotrsSolve $layout, $uplo, $n, $nrhs, A, lda, dB, info):
// Solves (F F^H) X = dB in place in dB, dispatching to two trsv calls when
// nrhs == 1 and potrs otherwise.
class PotrsSolve<string _tmp> : BlasHelper<"callPotrsSolve"> {
  string unused = _tmp;
}

// (TriMatMul / TriMatSolve $layout, $side, $uplo, trans, $diag, $m, $n,
//  alpha, A, lda, dB):
// Computes dB := alpha * op(A) * dB (or dB * op(A)), or solves op(A) X =
// alpha * dB in place, dispatching single-vector shapes to trmv / trsv on CPU.
class TriMatMul<string _tmp> : BlasHelper<"callTriMatOp", [], ["/*isSolve=*/false"]> {
  string unused = _tmp;
}
class TriMatSolve<string _tmp> : BlasHelper<"callTriMatOp", [], ["/*isSolve=*/true"]> {
  string unused = _tmp;
}

// (PotrsRev $layout, $uplo, $n, $nrhs, $A, lda, $B, ldb, dB, dA):
// Combined reverse-mode adjoint w.r.t. A and B for the Cholesky solve
// F F^H X = B (F = L or U^H), using post-primal X stored in B.
class PotrsRev<string _tmp> : BlasHelper<"callPotrsRev", ["B"]> {
  string unused = _tmp;
}

// (PotrsFwd $layout, $uplo, $n, $nrhs, A, lda, dA, X, ldx, dB):
// Forward-mode tangent for potrs with F F^H X = B (F = L if uplo is 'L',
// F = U^H if uplo is 'U'), called after the primal overwrites B with X:
// dX = F^{-H} (F^{-1} (dB - dF (F^H X)) - dF^H X), written in place to dB.
class PotrsFwd<string _tmp> : BlasHelper<"callPotrsFwd"> {
  string unused = _tmp;
}

// (PotrfFwd $layout, $uplo, $n, $A, $lda, (Shadow $A), $info):
// Forward-mode tangent for Cholesky factorization A = L L^H or U^H U,
// computing dL (or dU) in place in the uplo triangle of dA using a blocked
// Murray (2016) algorithm (supports real and complex s/d/c/z).
class PotrfFwd<string _tmp> : BlasHelper<"callPotrfFwd"> {
  string unused = _tmp;
}

// (PotrfRev $layout, $uplo, $n, $A, lda, (Shadow $A)):
// Reverse-mode adjoint for the Cholesky factorization A = L L^H or U^H U,
// updating the uplo triangle of dA in place using a blocked Murray (2016)
// algorithm (triangle-only storage convention matching spotrf_rmd).
class PotrfRev<string _tmp> : BlasHelper<"callPotrfRev"> {
  string unused = _tmp;
}

// General note: If return is scalar, return it. If return is vec, update it.

// x *= alpha
// FWD: x2 = x * alpha, -> fwd is dx2 = dx * alpha + x * dalpha
// Lv 1 \wo rotations
let supportsComplexReverse = 1 in
def scal : CallBlasPattern<(Op $n, $alpha, $x, $incx),
                  ["x"],[len, fp, vinc<["n"]>],
                  [
                  // dot must precede scal, because scal modifies (Shadow $x)
                  (DotC<""> $n, input<"x">, (Shadow $x)),
                  (BlasCall<"scal"> $n, (BlasConj $alpha), (Shadow $x))
                  ],
                  (Seq<[], []> (BlasCall<"scal"> $n, $alpha, (Shadow $x)), (BlasCall<"axpy"> $n, (Shadow $alpha), $x, (Shadow $x)))
                  >;

// x *= alpha with real alpha and complex x (csscal / zdscal)
let supportsComplexReverse = 1, symbol = "scal", complexLetters = ["cs", "zd"] in
def rscal : CallBlasPattern<(Op $n, $alpha, $x, $incx),
                  ["x"],[len, real_fp, vinc<["n"]>],
                  [
                  (RealDotC<""> $n, input<"x">, (Shadow $x)),
                  (BlasCall<"rscal"> $n, $alpha, (Shadow $x))
                  ],
                  (Seq<[], []> (BlasCall<"rscal"> $n, $alpha, (Shadow $x)), (BlasCall<"axpy"> $n, (ToComplex (Shadow $alpha)), $x, (Shadow $x)))
                  >;

// B is dst, A is src, B .= A
// in reverse mode this becomes
// dA .+= dB
// dB  .= 0
let supportsComplexReverse = 1 in
def lacpy : CallBlasPattern<(Op $layout, $uplo, $m, $n, $A, $lda, $B, $ldb),
                  ["B"],[cblas_layout, uplo, len, len, mld<["m", "n"]>, mld<["m", "n"]>],
                  [
                  (LacpyRev<""> $layout, $uplo, $m, $n, (Shadow $A), (Shadow $B)),
                  (MatZero<""> $layout, $uplo, $m, $n, (Shadow $B)),
                  ],
                  (Seq<[], ["copied"]>
                    (BlasCall<"lacpy"> $layout, $uplo, (FirstUse<"copied"> $m, $m), $n, (Shadow $A), (Shadow $B)),
                    (FirstUse<"copied"> (MatZero<""> $layout, $uplo, $m, $n, (Shadow $B)))
                  )
                  >;

def lascl : CallBlasPattern<(Op $layout, $type, $kl, $ku, $cfrom, $cto, $m, $n, $A, $lda, $info),
                  ["A"],[cblas_layout, uplo, len, len, fp, fp, len, len, mld<["m", "n"]>, info],
                  [
                  (AssertingInactiveArg), // cfrom
                  (AssertingInactiveArg), // cto
                  (AssertingInactiveArg)  // A
                  ]
                  >;

// y = alpha * x + y
// FWD: dy = alpha * dx + dalpha * x + dy
let supportsComplexReverse = 1 in
def axpy : CallBlasPattern<(Op $n, $alpha, $x, $incx, $y, $incy),
                  ["y"],[len, fp, vinc<["n"]>, vinc<["n"]>],
                  [
                  (DotC<""> $n, $x, (Shadow $y)),
                  (BlasCall<"axpy"> $n, (BlasConj $alpha), (Shadow $y), (Shadow $x)),
                  (InactiveArg) // y = alpha*x + y, so nothing to do here
                  ],
                  (Seq<[], []> (BlasCall<"axpy"> $n, $alpha, (Shadow $x), (Shadow $y)), (BlasCall<"axpy"> $n, (Shadow $alpha), $x, (Shadow $y)))
                  >;

// y = alpha * x + beta * y
// FWD: dy = beta * dy + dbeta * y + alpha * dx + dalpha * x
let supportsComplexReverse = 1 in
def axpby : CallBlasPattern<
                (Op $n, $alpha, $x, $incx, $beta, $y, $incy), ["y"],
                [len, fp, vinc<["n"]>, fp, vinc<["n"]>],
                [(DotC<""> $n, $x, (Shadow $y)),
                 (BlasCall<"axpy"> $n, (BlasConj $alpha), (Shadow $y), (Shadow $x)),
                 (DotC<""> $n, input<"y">, (Shadow $y)),
                 (VecScal<""> $n, (BlasConj $beta), (Shadow $y))],
                (Seq<[], []> (VecScal<""> $n, $beta, (Shadow $y)),
                    (BlasCall<"axpy"> $n, (Shadow $beta), $y, (Shadow $y)),
                    (BlasCall<"axpy"> $n, $alpha, (Shadow $x), (Shadow $y)),
                    (BlasCall<"axpy"> $n, (Shadow $alpha), $x, (Shadow $y)))>;

// x * y
let ret = [fp] in
def dot : CallBlasPattern<(Op $n, $x, $incx, $y, $incy),
                  [],[len, vinc<["n"]>, vinc<["n"]>],
                  [
                  (BlasCall<"axpy"> $n, DiffeRet, $y, (Shadow $x)),
                  (BlasCall<"axpy"> $n, DiffeRet, $x, (Shadow $y)),
                  ],
                  (FAdd<""> (BlasCall<"dot"> $n, (Shadow $x), $y), (BlasCall<"dot"> $n, $x, (Shadow $y)))
                  >;

// Complex unconjugated dot product: x^T * y
let supportsComplexReverse = 1, ret = [fp] in
def dotu : CallBlasPattern<(Op $n, $x, $incx, $y, $incy),
                  [],[len, vinc<["n"]>, vinc<["n"]>],
                  [
                  (ConjAxpy<""> $n, DiffeRet, $y, (Shadow $x)),
                  (ConjAxpy<""> $n, DiffeRet, $x, (Shadow $y)),
                  ],
                  (FAdd<""> (DotU<""> $n, (Shadow $x), $y), (DotU<""> $n, $x, (Shadow $y)))
                  >;

// Complex conjugated dot product: x^H * y
let supportsComplexReverse = 1, ret = [fp] in
def dotc : CallBlasPattern<(Op $n, $x, $incx, $y, $incy),
                  [],[len, vinc<["n"]>, vinc<["n"]>],
                  [
                  (BlasCall<"axpy"> $n, (BlasConj DiffeRet), $y, (Shadow $x)),
                  (BlasCall<"axpy"> $n, DiffeRet, $x, (Shadow $y)),
                  ],
                  (FAdd<""> (DotC<""> $n, (Shadow $x), $y), (DotC<""> $n, $x, (Shadow $y)))
                  >;

// CBLAS subroutine form: *res = x^T * y
let supportsComplexReverse = 1 in
def dotu_sub : CallBlasPattern<(Op $n, $x, $incx, $y, $incy, $res),
                  ["res"],[len, vinc<["n"]>, vinc<["n"]>, fp_out],
                  [
                  (ConjAxpy<""> $n, (Shadow $res), $y, (Shadow $x)),
                  (ConjAxpy<""> $n, (Shadow $res), $x, (Shadow $y)),
                  (ScalarZero<""> (Shadow $res))
                  ],
                  (Seq<[], ["init"]>
                    (DotSubAddU<""> $n, (Shadow $x), $y, (FirstUse<"init"> ConstantInt<0>, ConstantInt<1>), (Shadow $res)),
                    (DotSubAddU<""> $n, $x, (Shadow $y), (FirstUse<"init"> ConstantInt<0>, ConstantInt<1>), (Shadow $res)),
                    (FirstUse<"init"> (ScalarZero<""> (Shadow $res)))
                  )
                  >;

// CBLAS subroutine form: *res = x^H * y
let supportsComplexReverse = 1 in
def dotc_sub : CallBlasPattern<(Op $n, $x, $incx, $y, $incy, $res),
                  ["res"],[len, vinc<["n"]>, vinc<["n"]>, fp_out],
                  [
                  (BlasCall<"axpy"> $n, (BlasConj (Shadow $res)), $y, (Shadow $x)),
                  (BlasCall<"axpy"> $n, (Shadow $res), $x, (Shadow $y)),
                  (ScalarZero<""> (Shadow $res))
                  ],
                  (Seq<[], ["init"]>
                    (DotSubAddC<""> $n, (Shadow $x), $y, (FirstUse<"init"> ConstantInt<0>, ConstantInt<1>), (Shadow $res)),
                    (DotSubAddC<""> $n, $x, (Shadow $y), (FirstUse<"init"> ConstantInt<0>, ConstantInt<1>), (Shadow $res)),
                    (FirstUse<"init"> (ScalarZero<""> (Shadow $res)))
                  )
                  >;

// The norm is not differentiable at zero; follow ChainRules and take the
// derivative there to be zero rather than dividing zero by zero.
let supportsComplexReverse = 1, ret = [real_fp], complexLetters = ["sc", "dz"] in
def nrm2 : CallBlasPattern<(Op $n, $x, $incx),
                  [],[len, vinc<["n"]>],
                  [
                  (BlasCall<"axpy"> $n, (ToComplex (BRealFDivOrZero DiffeRet, (PrimalRet))), $x, (Shadow $x))
                  ],
                  (BFDivOrZero (RealDotC<""> $n, $x, (Shadow $x)), (PrimalRet))
                  >;


let supportsComplexReverse = 1 in
def copy : CallBlasPattern<(Op $n, $x, $incx, $y, $incy),
                  ["y"],[len, vinc<["n"]>, vinc<["n"]>],
                  [
                  (BlasCall<"axpy"> $n, Constant<"1.0">, (Shadow $y), (Shadow $x)),
                  (VecScal<""> $n, Constant<"0.0">, (Shadow $y))
                  ],
                  (Seq<[], ["beta1"]>
                    (BlasCall<"copy"> (FirstUse<"beta1"> $n, $n), (Shadow $x), (Shadow $y)),
                    (FirstUse<"beta1"> (VecScal<""> $n, Constant<"0.0">, (Shadow $y)))
                  )
                  >;

// def swap : CallBlasPattern<(Op $n, $x, $incx, $y, $incy),
//                   ["x","y"],[len, vinc, vinc],
//                   [
//                   (BlasCall<"swap"> $n, (Shadow $x), $incx, (Shadow $y), $incy),
//                   (InactiveArg),// one swap is enough, will only be used iff x and y active anyway
//                   ]
//                   >;

let ret = [real_fp], complexLetters = ["sc", "dz"] in
def asum : CallBlasPattern<(Op $n, $x, $incx),
                  [],[len, vinc<["n"]>],
                  [(AssertingInactiveArg)]
                  >;

// Lv 2

// y = alpha Ax + beta y
// FWD: dy = dalpha Ax + alpha dA x + alpha A dx + dbeta y + beta dy
let supportsComplexReverse = 1 in
def gemv : CallBlasPattern<(Op $layout, $transa, $m, $n, $alpha, $A, $lda, $x, $incx, $beta, $y, $incy),
                  ["y"], [cblas_layout, trans,  len, len,  fp,   mld<["m", "n"]>,      vinc<["transa", "n", "m"]>,      fp,    vinc<["transa", "m", "n"]>],
                  [
                  /* alpha  */  (Seq<["T", "is_normal", "transa", "n", "m"], [], ["x"]>
                      (VecConjIfTrans<""> $transa, (Rows $transa, $m, $n), (Shadow $y)),
                      (BlasCall<"gemv"> $layout, transpose<"transa">, $m, $n, Constant<"1.0">, $A, (ld $A, Char<"N">, $lda, $n, $m), (Shadow $y), Constant<"0.0">, use<"T">, ConstantInt<1>),
                      (VecConjIfTrans<""> $transa, (Rows $transa, $m, $n), (Shadow $y)),
                      (VecConjIfTrans<""> $transa, (Rows $transa, $n, $m), use<"T">, ConstantInt<1>),
                      (GuardedSeq<["x"]>
                        (BlasCall<"axpy"> (Rows $transa, $n, $m), (BlasConj $alpha), use<"T">, ConstantInt<1>, (Shadow $x))),
                      (IfComplex
                        (DotC<""> (Rows $transa, $n, $m), $x, use<"T">, ConstantInt<1>),
                        (BlasCall<"dot"> (Rows $transa, $n, $m), $x, use<"T">, ConstantInt<1>))),

                  /* A      */  (IfComplex
                      (GemvRevA<""> $layout, $transa, $m, $n, $alpha, $x, (Shadow $y), (Shadow $A)),
                      (BlasCall<"ger">  $layout, $m, $n, $alpha, (Rows $transa, (Concat (Shadow $y), $x), (Concat $x, (Shadow $y))), (Shadow $A))),
                  /* x      */  (Seq<[], []>
                      (VecConjIfTrans<""> $transa, (Rows $transa, $m, $n), (Shadow $y)),
                      (VecConjIfTrans<""> $transa, (Rows $transa, $n, $m), (Shadow $x)),
                      (BlasCall<"gemv"> $layout, transpose<"transa">, $m, $n, (BlasConj $alpha, $transa), $A, (ld $A, Char<"N">, $lda, $n, $m), (Shadow $y), Constant<"1.0">, (Shadow $x)),
                      (VecConjIfTrans<""> $transa, (Rows $transa, $n, $m), (Shadow $x)),
                      (VecConjIfTrans<""> $transa, (Rows $transa, $m, $n), (Shadow $y))),
                  /* beta   */  (IfComplex
                      (DotC<""> (Rows $transa, $m, $n), input<"y">, (Shadow $y)),
                      (BlasCall<"dot"> (Rows $transa, $m, $n), (Shadow $y), input<"y">)),
                  /* y      */  (VecScal<""> (Rows $transa, $m, $n), (BlasConj $beta), (Shadow $y))
                  ],
                  (Seq<[], ["beta1"]>
                    (BlasCall<"gemv"> $layout, $transa, $m, $n, $alpha,                   $A, (ld $A, Char<"N">, $lda, $n, $m),  (Shadow $x), (FirstUse<"beta1"> $beta, Constant<"1">), (Shadow $y)),
                    (BlasCall<"gemv"> $layout, $transa, $m, $n, $alpha,          (Shadow $A),                                             $x, (FirstUse<"beta1"> $beta, Constant<"1">), (Shadow $y)),
                    (BlasCall<"gemv"> $layout, $transa, $m, $n, (Shadow $alpha),          $A, (ld $A, Char<"N">, $lda, $n, $m),           $x, (FirstUse<"beta1"> $beta, Constant<"1">), (Shadow $y)),
                    (FirstUse<"beta1"> (VecScal<""> (Rows $transa, $m, $n), $beta, (Shadow $y))),
                    (BlasCall<"axpy"> (Rows $transa, $m, $n), (Shadow $beta), $y, (Shadow $y))
                  )
                  >;

// x = Ax
// currently assumes for vector dimensions that transa = 'N' and gets dimensions wrong otherwise
let supportsComplexReverse = 1 in
def trmv : CallBlasPattern<(Op $layout, $uplo, $trans, $diag, $n, $A, $lda, $x, $incx),
                  ["x"], [cblas_layout, uplo, trans,  diag, len,  mld<["uplo", "n", "n"]>, vinc<["n"]>],
                  [
                  /* A      */  (TriRank1Update<""> $layout, $uplo, $trans, $diag, $n, Constant<"1.0">, (Shadow $x), input<"x">, (Shadow $A)),
                  /* x      */  (Seq<[], []>
                      (VecConjIfTrans<""> $trans, $n, (Shadow $x)),
                      (BlasCall<"trmv"> $layout, $uplo, transpose<"trans">, $diag, $n, $A, (ld $A, Char<"N">, $lda, $n, $n), (Shadow $x)),
                      (VecConjIfTrans<""> $trans, $n, (Shadow $x)))
                  ],
                  // FWD: dx = op(A) dx + op(tri(dA)) x
                  (Seq<[], []>
                    (BlasCall<"trmv"> $layout, $uplo, $trans, $diag, $n, $A, (ld $A, Char<"N">, $lda, $n, $n), (Shadow $x)),
                    (TriVecMulAdd<""> $layout, $uplo, $trans, $diag, $n, Constant<"1.0">, (Shadow $A), $x, (Shadow $x))
                  )
                  >;

// op(A) x = b (x overwritten with solution)
let cacheAfterPrimal = 1, reverseRuleOrder = 1, supportsComplexReverse = 1 in
def trsv : CallBlasPattern<(Op $layout, $uplo, $trans, $diag, $n, $A, $lda, $x, $incx),
                  ["x"], [cblas_layout, uplo, trans, diag, len, mld<["uplo", "n", "n"]>, vinc<["n"]>],
                  [
                  // Processed in reverse order (x before A): first solve
                  // dx := op(A)^{-H} dx, then accumulate dA -= tri(dx * x^H)
                  // (or tri(x * dx^H) / tri(conj(x) * dx^T) when transposed)
                  // using post-primal x.
                  /* A      */  (TriRank1Update<""> $layout, $uplo, $trans, $diag, $n, Constant<"-1.0">, (Shadow $x), $x, (Shadow $A)),
                  /* x      */  (Seq<[], []>
                      (VecConjIfTrans<""> $trans, $n, (Shadow $x)),
                      (BlasCall<"trsv"> $layout, $uplo, transpose<"trans">, $diag, $n, $A, (ld $A, Char<"N">, $lda, $n, $n), (Shadow $x)),
                      (VecConjIfTrans<""> $trans, $n, (Shadow $x)))
                  ],
                  // FWD, after the primal: dx = op(A) \ (dx - op(tri(dA)) x)
                  (AfterPrimal
                    (TriVecMulAdd<""> $layout, $uplo, $trans, $diag, $n, Constant<"-1.0">, (Shadow $A), $x, (Shadow $x)),
                    (BlasCall<"trsv"> $layout, $uplo, $trans, $diag, $n, $A, (ld $A, Char<"N">, $lda, $n, $n), (Shadow $x))
                  )
                  >;
// 
// A += alpha * x * y^T (real)
def ger : CallBlasPattern<(Op $layout, $m, $n, $alpha, $x, $incx, $y, $incy, $A, $lda),
                  ["A"],[cblas_layout, len, len, fp, vinc<["m"]>, vinc<["n"]>, mld<["m", "n"]>],
                  [
                  /* alpha */ (Seq<["dAy", "vector", "m"], [], ["x"]>
                      (BlasCall<"gemv"> $layout, Char<"N">, $m, $n, Constant<"1.0">, (Shadow $A), $y, Constant<"0.0">, use<"dAy">, ConstantInt<1>),
                      (GuardedSeq<["x"]>
                        (BlasCall<"axpy"> $m, $alpha, use<"dAy">, ConstantInt<1>, (Shadow $x))),
                      (BlasCall<"dot"> $m, $x, use<"dAy">, ConstantInt<1>)),
                  /* x     */ (BlasCall<"gemv"> $layout, Char<"N">, $m, $n, $alpha, (Shadow $A), $y, Constant<"1.0">, (Shadow $x)),
                  /* y     */ (BlasCall<"gemv"> $layout, Char<"T">, $m, $n, $alpha, (Shadow $A), $x, Constant<"1.0">, (Shadow $y)),
                  /* A     */ (InactiveArg)
                  ],
                  (Seq<[], []>
                    (BlasCall<"ger"> $layout, $m, $n, $alpha, (Shadow $x), $y, (Shadow $A)),
                    (BlasCall<"ger"> $layout, $m, $n, $alpha, $x, (Shadow $y), (Shadow $A)),
                    (BlasCall<"ger"> $layout, $m, $n, (Shadow $alpha), $x, $y, (Shadow $A))
                  )
                  >;

// A += alpha * x * y^T (complex unconjugated)
let supportsComplexReverse = 1 in
def geru : CallBlasPattern<(Op $layout, $m, $n, $alpha, $x, $incx, $y, $incy, $A, $lda),
                  ["A"],[cblas_layout, len, len, fp, vinc<["m"]>, vinc<["n"]>, mld<["m", "n"]>],
                  [
                  /* alpha */ (Seq<["dAHx", "vector", "n"], [], ["y"]>
                      (BlasCall<"gemv"> $layout, Char<"C">, $m, $n, Constant<"1.0">, (Shadow $A), $x, Constant<"0.0">, use<"dAHx">, ConstantInt<1>),
                      (GuardedSeq<["y"]>
                        (VecConj<""> $n, (Shadow $y)),
                        (BlasCall<"axpy"> $n, $alpha, use<"dAHx">, ConstantInt<1>, (Shadow $y)),
                        (VecConj<""> $n, (Shadow $y))),
                      (BlasConj (DotU<""> $n, $y, use<"dAHx">, ConstantInt<1>))),
                  // dx += conj(alpha) dA conj(y);
                  // dy += conj(alpha) dA^T conj(x) <=> conj(dy) += alpha dA^H x.
                  /* x     */ (Seq<["cy", "vector", "n"], []>
                      (BlasCall<"copy"> $n, $y, use<"cy">, ConstantInt<1>),
                      (VecConj<""> $n, use<"cy">, ConstantInt<1>),
                      (BlasCall<"gemv"> $layout, Char<"N">, $m, $n, (BlasConj $alpha), (Shadow $A), use<"cy">, ConstantInt<1>, Constant<"1.0">, (Shadow $x))),
                  /* y     */ (Seq<[], []>
                      (VecConj<""> $n, (Shadow $y)),
                      (BlasCall<"gemv"> $layout, Char<"C">, $m, $n, $alpha, (Shadow $A), $x, Constant<"1.0">, (Shadow $y)),
                      (VecConj<""> $n, (Shadow $y))),
                  /* A     */ (InactiveArg)
                  ],
                  (Seq<[], []>
                    (BlasCall<"geru"> $layout, $m, $n, $alpha, (Shadow $x), $y, (Shadow $A)),
                    (BlasCall<"geru"> $layout, $m, $n, $alpha, $x, (Shadow $y), (Shadow $A)),
                    (BlasCall<"geru"> $layout, $m, $n, (Shadow $alpha), $x, $y, (Shadow $A))
                  )
                  >;

// A += alpha * x * y^H (complex conjugated)
let supportsComplexReverse = 1 in
def gerc : CallBlasPattern<(Op $layout, $m, $n, $alpha, $x, $incx, $y, $incy, $A, $lda),
                  ["A"],[cblas_layout, len, len, fp, vinc<["m"]>, vinc<["n"]>, mld<["m", "n"]>],
                  [
                  /* alpha */ (Seq<["dAy", "vector", "m"], [], ["x"]>
                      (BlasCall<"gemv"> $layout, Char<"N">, $m, $n, Constant<"1.0">, (Shadow $A), $y, Constant<"0.0">, use<"dAy">, ConstantInt<1>),
                      (GuardedSeq<["x"]>
                        (BlasCall<"axpy"> $m, (BlasConj $alpha), use<"dAy">, ConstantInt<1>, (Shadow $x))),
                      (DotC<""> $m, $x, use<"dAy">, ConstantInt<1>)),
                  /* x     */ (BlasCall<"gemv"> $layout, Char<"N">, $m, $n, (BlasConj $alpha), (Shadow $A), $y, Constant<"1.0">, (Shadow $x)),
                  /* y     */ (BlasCall<"gemv"> $layout, Char<"C">, $m, $n, $alpha, (Shadow $A), $x, Constant<"1.0">, (Shadow $y)),
                  /* A     */ (InactiveArg)
                  ],
                  (Seq<[], []>
                    (BlasCall<"gerc"> $layout, $m, $n, $alpha, (Shadow $x), $y, (Shadow $A)),
                    (BlasCall<"gerc"> $layout, $m, $n, $alpha, $x, (Shadow $y), (Shadow $A)),
                    (BlasCall<"gerc"> $layout, $m, $n, (Shadow $alpha), $x, $y, (Shadow $A))
                  )
                  >;
//(ld $A, $transa, $lda, $m, $k)
// if (cache_A) {
//   ld_A = (arg_transa == 'N') ? arg_k : arg_m;
// } else {
//   ld_A = arg_lda;
// }

// C := alpha*op( A )*op( B ) + beta*C
let supportsComplexReverse = 1 in
def gemm : CallBlasPattern<(Op $layout, $transa, $transb, $m, $n, $k, $alpha, $A, $lda, $B, $ldb, $beta, $C, $ldc),
                  ["C"],
                  [cblas_layout, trans, trans, len, len, len, fp, mld<["transa", "m", "k"]>, mld<["transb", "k", "n"]>, fp, mld<["m", "n"]>],
                  [
                  
                  /* alpha */ (Seq<["T", "product", "k", "n"], [], ["B"]>
                      (MatConjIfTrans<""> $layout, (Rows $transb, $transa, (HermTrans $transb)), $m, $n, (Shadow $C)),
                      (BlasCall<"gemm"> $layout, (Rows $transb,
                                                    (Concat transpose<"transa">, $transb, $k, $n),
                                                    (Concat (HermTrans $transb), $transa, $n, $k)),
                                                  $m, Constant<"1.0">,
                                                  (Rows $transb,
                                                    (Concat $A, (ld $A, $transa, $lda, $k, $m), (Shadow $C)),
                                                    (Concat (Shadow $C), $A, (ld $A, $transa, $lda, $k, $m))),
                                                  Constant<"0.0">, use<"T">, (MatLD $layout, (Rows $transb, $k, $n), (Rows $transb, $n, $k))),
                      (MatConjIfTrans<""> $layout, (Rows $transb, $transa, (HermTrans $transb)), $m, $n, (Shadow $C)),
                      (MatConjIfTrans<""> $layout, (Rows $transb, $transa, $transb), (Rows $transb, (Concat $k, $n), (Concat $n, $k)), use<"T">, (MatLD $layout, (Rows $transb, $k, $n), (Rows $transb, $n, $k))),
                      (GuardedSeq<["B"]>
                        (MatAxpby<""> $layout, (Rows $transb, (Concat $k, $n), (Concat $n, $k)), (BlasConjIfNotC $alpha, $transb), use<"T">, (MatLD $layout, (Rows $transb, $k, $n), (Rows $transb, $n, $k)), (Shadow $B))),
                      (BlasConjIfNotC (FrobInnerProd<""> $layout, (Rows $transb, $k, $n), (Rows $transb, $n, $k), $B, (ld $B, $transb, $ldb, $n, $k), use<"T">), $transb)),
                  // With H the conjugate transpose (the transpose on real types):
                  //   transa N: dA += conj(alpha) dC op(B)^H, which is the adjoint
                  //             of op(B), conjugated around the call if transb is 'T';
                  //   transa C: dA += alpha op(B) dC^H;
                  //   transa T: conj(dA) += alpha op(B) dC^H, the same call on conj(dA).
                  // dB is symmetric to that, with the operands in the other order.
                  /* A     */ (Seq<[], []>
                      (MatConjIfTrans<""> $layout, (Rows $transa, $transb, (HermTrans $transa)), $m, $n, (Shadow $C)),
                      (MatConjIfTrans<""> $layout, (Rows $transa, $transb, $transa), (Rows $transa, (Concat $m, $k), (Concat $k, $m)), (Shadow $A)),
                      (BlasCall<"gemm"> $layout, (Rows $transa,
                                                    (Concat $transa, transpose<"transb">, $m, $k),
                                                    (Concat $transb, (HermTrans $transa), $k, $m)),
                                                  $n, (BlasConj $alpha, $transb, $transa),
                                                  (Rows $transa,
                                                    (Concat (Shadow $C), $B, (ld $B, $transb, $ldb, $n, $k)),
                                                    (Concat $B, (ld $B, $transb, $ldb, $n, $k), (Shadow $C))),
                                                  Constant<"1.0">, (Shadow $A)),
                      (MatConjIfTrans<""> $layout, (Rows $transa, $transb, $transa), (Rows $transa, (Concat $m, $k), (Concat $k, $m)), (Shadow $A)),
                      (MatConjIfTrans<""> $layout, (Rows $transa, $transb, (HermTrans $transa)), $m, $n, (Shadow $C))),

                  /* B     */ (Seq<[], []>
                      (MatConjIfTrans<""> $layout, (Rows $transb, $transa, (HermTrans $transb)), $m, $n, (Shadow $C)),
                      (MatConjIfTrans<""> $layout, (Rows $transb, $transa, $transb), (Rows $transb, (Concat $k, $n), (Concat $n, $k)), (Shadow $B)),
                      (BlasCall<"gemm"> $layout, (Rows $transb,
                                                    (Concat transpose<"transa">, $transb, $k, $n),
                                                    (Concat (HermTrans $transb), $transa, $n, $k)),
                                                  $m, (BlasConj $alpha, $transa, $transb),
                                                  (Rows $transb,
                                                    (Concat $A, (ld $A, $transa, $lda, $k, $m), (Shadow $C)),
                                                    (Concat (Shadow $C), $A, (ld $A, $transa, $lda, $k, $m))),
                                                  Constant<"1.0">, (Shadow $B)),
                      (MatConjIfTrans<""> $layout, (Rows $transb, $transa, $transb), (Rows $transb, (Concat $k, $n), (Concat $n, $k)), (Shadow $B)),
                      (MatConjIfTrans<""> $layout, (Rows $transb, $transa, (HermTrans $transb)), $m, $n, (Shadow $C))),
                  /* beta  */ (FrobInnerProd<""> $layout, $m, $n, (Shadow $C), input<"C">),
                  /* C     */ (MatAxpby<""> $layout, $m, $n, (BlasConj $beta), (Shadow $C))
                  ],
                  // FWD: dC = dalpha A B + alpha dA B + alpha A dB + dbeta C + beta dC 
                  (Seq<[], ["beta1"]>
                    (BlasCall<"gemm"> $layout, $transa, $transb, $m, $n, $k, $alpha, $A, (ld $A, $transa, $lda, $k, $m),          (Shadow $B),                        (FirstUse<"beta1"> $beta, Constant<"1">), (Shadow $C)),
                    (BlasCall<"gemm"> $layout, $transa, $transb, $m, $n, $k, $alpha, (Shadow $A),                                 $B, (ld $B, $transb, $ldb, $n, $k), (FirstUse<"beta1"> $beta, Constant<"1">), (Shadow $C)),
                    (BlasCall<"gemm"> $layout, $transa, $transb, $m, $n, $k, (Shadow $alpha), $A, (ld $A, $transa, $lda, $k, $m), $B, (ld $B, $transb, $ldb, $n, $k), (FirstUse<"beta1"> $beta, Constant<"1">), (Shadow $C)),
                    (FirstUse<"beta1">
                      (MatAxpby<""> $layout, $m, $n, (Shadow $beta), $C, (ld $C, Char<"N">, $ldc, $n, $m), (FirstUse<"beta1"> $beta, $beta), (Shadow $C)),
                      (MatAxpby<""> $layout, $m, $n, (Shadow $beta), $C, (ld $C, Char<"N">, $ldc, $n, $m), (Shadow $C))
                    ),
                    (FirstUse<"beta1"> (MatAxpby<""> $layout, $m, $n, $beta, (Shadow $C)))
                  )
                  >;

//   B := alpha*op( A )*B,   or   B := alpha*B*op( A ),
let ruleOrder = ["A", "alpha", "B"], supportsComplexReverse = 1 in
def trmm : CallBlasPattern<(Op $layout, $side, $uplo, $transa, $diag, $m, $n, $alpha, $A, $lda, $B, $ldb),
                  ["B"],
                  [cblas_layout, side, uplo, trans, diag, len, len, fp, mld<["side", "m", "n"]>, mld<["m","n"]>],
                  [
                    // Run after A (which reads incoming dB): update dB := op(A)^H dB
                    // in place, take dalpha = <B_in, dB>, then scale dB *= conj(alpha).
                    /*alpha*/ (Seq<[], [], ["B"]>
                        (MatConjIfTrans<""> $layout, $transa, $m, $n, (Shadow $B)),
                        (BlasCall<"trmm"> $layout, $side, $uplo, transpose<"transa">, $diag, $m, $n, Constant<"1.0">, $A, (ld $A, (side_to_trans $side), $lda, $n, $m), (Shadow $B)),
                        (MatConjIfTrans<""> $layout, $transa, $m, $n, (Shadow $B)),
                        (KeepResult (FrobInnerProd<""> $layout, $m, $n, (Shadow $B), input<"B">)),
                        (MatAxpby<""> $layout, $m, $n, (BlasConj $alpha), (Shadow $B))),
                    /* A      */ (TriRankKUpdate<""> $layout, $side, $uplo, $transa, $diag, $m, $n, $alpha, (Shadow $B), input<"B">, (MatLD $layout, $m, $n), (Shadow $A)),
                    /* B   */ (Seq<[], []>
                        (MatConjIfTrans<""> $layout, $transa, $m, $n, (Shadow $B)),
                        (TriMatMul<""> $layout, $side, $uplo, transpose<"transa">, $diag, $m, $n, (BlasConj $alpha, $transa), $A, (ld $A, (side_to_trans $side), $lda, $n, $m), (Shadow $B)),
                        (MatConjIfTrans<""> $layout, $transa, $m, $n, (Shadow $B)))
                  ],
                  // FWD: dB = op(A) (alpha dB + dalpha B) + alpha op(tri(dA)) B
                  // (and multiplied from the right for side 'R').
                  (Seq<[], ["dalpha"]>
                    (MatAxpby<""> $layout, $m, $n, (Shadow $alpha), $B, (ld $B, Char<"N">, $ldb, $n, $m), (FirstUse<"dalpha"> $alpha, $alpha), (Shadow $B)),
                    (BlasCall<"trmm", "dalpha", "alpha"> $layout, $side, $uplo, $transa, $diag, $m, $n, (FirstUse<"dalpha"> $alpha, Constant<"1.0">), $A, (ld $A, (side_to_trans $side), $lda, $n, $m), (Shadow $B)),
                    (TriMatMulAdd<""> $layout, $side, $uplo, $transa, $diag, $m, $n, $alpha, (Shadow $A), $B, (ld $B, Char<"N">, $ldb, $n, $m), (Shadow $B))
                  )
                  >;

// The trmm of the cuBLAS C API: C := alpha*op( A )*B, or C := alpha*B*op( A ),
// where C may be B.
let symbol = "trmm" in
def trmm_oop : CallBlasPattern<(Op $layout, $side, $uplo, $transa, $diag, $m, $n, $alpha, $A, $lda, $B, $ldb, $C, $ldc),
                  ["C"],
                  [cblas_layout, side, uplo, trans, diag, len, len, fp, mld<["side", "m", "n"]>, mld<["m", "n"]>, mld<["m", "n"]>],
                  [
                    /* alpha */ (AssertingInactiveArg),
                    /* A     */ (AssertingInactiveArg),
                    /* B     */ (AssertingInactiveArg),
                    /* C     */ (AssertingInactiveArg)
                  ],
                  // FWD: dC = op(A) (alpha dB + dalpha B) + alpha op(tri(dA)) B
                  // (and multiplied from the right for side 'R'), emitted
                  // before the call so that B is still available if C is B.
                  // The first of the products to be emitted overwrites dC,
                  // which is cleared if there is none.
                  (Seq<[], ["initC"]>
                    (GuardedSeq<["alpha", "B", "C"]>
                      (MatAxpby<""> $layout, $m, $n, (Shadow $alpha), $B, (ld $B, Char<"N">, $ldb, $n, $m), $alpha, (Shadow $B), (FirstUse<"initC"> (Shadow $C), (Shadow $C))),
                      (BlasCall<"trmm_oop"> $layout, $side, $uplo, $transa, $diag, $m, $n, Constant<"1.0">, $A, (ld $A, (side_to_trans $side), $lda, $n, $m), (Shadow $C), (Shadow $C))
                    ),
                    (FirstUse<"initC">
                      (BlasCall<"trmm_oop"> $layout, $side, $uplo, $transa, $diag, $m, $n, $alpha, $A, (ld $A, (side_to_trans $side), $lda, $n, $m), (Shadow $B), (FirstUse<"initC"> (Shadow $C), (Shadow $C)))
                    ),
                    (FirstUse<"initC">
                      (BlasCall<"trmm_oop"> $layout, $side, $uplo, $transa, $diag, $m, $n, (Shadow $alpha), $A, (ld $A, (side_to_trans $side), $lda, $n, $m), $B, (ld $B, Char<"N">, $ldb, $n, $m), (FirstUse<"initC"> (Shadow $C), (Shadow $C)))
                    ),
                    (FirstUse<"initC">
                      (MatAxpby<""> $layout, $m, $n, Constant<"0.0">, (FirstUse<"initC"> (Shadow $C), (Shadow $C)))
                    ),
                    (TriMatMulAdd<""> $layout, $side, $uplo, $transa, $diag, $m, $n, $alpha, (Shadow $A), $B, (ld $B, Char<"N">, $ldb, $n, $m), (Shadow $C))
                  )
                  >;

let supportsComplexReverse = 1 in
def symm: CallBlasPattern<(Op $layout, $side, $uplo, $m, $n, $alpha, $A, $lda, $B, $ldb, $beta, $C, $ldc),
                          ["C"],
                          [cblas_layout, side, uplo, len, len, fp, mld<["side", "m", "n"]>, mld<["m", "n"]>, fp, mld<["m", "n"]>],
                   [
                        /*alpha*/ (Seq<["T", "product", "m", "n"], [], ["B"]>
                            (MatConj<""> $layout, $m, $n, (Shadow $C)),
                            (BlasCall<"symm"> $layout, $side, $uplo, $m, $n, Constant<"1.0">, $A, (ld $A, (side_to_trans $side), $lda, $n, $m), (Shadow $C), Constant<"0.0">, use<"T">, (MatLD $layout, $m, $n)),
                            (MatConj<""> $layout, $m, $n, (Shadow $C)),
                            (MatConj<""> $layout, $m, $n, use<"T">, (MatLD $layout, $m, $n)),
                            (GuardedSeq<["B"]>
                              (MatAxpby<""> $layout, $m, $n, (BlasConj $alpha), use<"T">, (MatLD $layout, $m, $n), (Shadow $B))),
                            (BlasConj (FrobInnerProd<""> $layout, $m, $n, $B, (ld $B, Char<"N">, $ldb, $n, $m), use<"T">))),
                        /*A*/ (Seq<[], []>
                                (TriConj<""> $layout, $uplo, (ISelect (is_left $side), $m, $n), (Shadow $A)),
                                (MatConj<""> $layout, $m, $n, (Shadow $C)),
                                // As for symv: syr2k counts the diagonal twice.
                                (BlasCall<"scal"> (ISelect (is_left $side), $m, $n), Constant<"2.0">, (First (Shadow $A)), (Add $lda, ConstantInt<1>)),
                                (BlasCall<"syr2k">
                                $layout,
                                $uplo,
                                (side_to_trans $side),
                                (ISelect (is_left $side), $m, $n),
                                (ISelect (is_left $side), $n, $m),
                                $alpha,
                                $B, (ld $B, Char<"N">, $ldb, $n, $m),
                                (Shadow $C),
                                Constant<"1.0">,
                                (Shadow $A)
                                ),
                                (BlasCall<"scal"> (ISelect (is_left $side), $m, $n), Constant<"0.5">, (First (Shadow $A)), (Add $lda, ConstantInt<1>)),
                                (MatConj<""> $layout, $m, $n, (Shadow $C)),
                                (TriConj<""> $layout, $uplo, (ISelect (is_left $side), $m, $n), (Shadow $A))
                            ),
                        /*B*/ (Seq<[], []>
                            (MatConj<""> $layout, $m, $n, (Shadow $C)),
                            (MatConj<""> $layout, $m, $n, (Shadow $B)),
                            (BlasCall<"symm"> $layout, $side, $uplo, $m, $n, $alpha, $A, (ld $A, (side_to_trans $side), $lda, $n, $m), (Shadow $C), Constant<"1">, (Shadow $B)),
                            (MatConj<""> $layout, $m, $n, (Shadow $B)),
                            (MatConj<""> $layout, $m, $n, (Shadow $C))),
                        /*beta*/ (FrobInnerProd<""> $layout, $m, $n, (Shadow $C), input<"C">),
                        /*C*/ (MatAxpby<""> $layout, $m, $n, (BlasConj $beta), (Shadow $C))
                   ],
                  // FWD: dC = dalpha A B + alpha dA B + alpha A dB + dbeta C + beta dC
                  (Seq<[], ["beta1"]>
                    (BlasCall<"symm"> $layout, $side, $uplo, $m, $n, $alpha, $A, (ld $A, (side_to_trans $side), $lda, $n, $m),          (Shadow $B),                        (FirstUse<"beta1"> $beta, Constant<"1">), (Shadow $C)),
                    (BlasCall<"symm"> $layout, $side, $uplo, $m, $n, $alpha, (Shadow $A),                                 $B, (ld $B, Char<"N">, $ldb, $n, $m), (FirstUse<"beta1"> $beta, Constant<"1">), (Shadow $C)),
                    (BlasCall<"symm"> $layout, $side, $uplo, $m, $n, (Shadow $alpha), $A, (ld $A, (side_to_trans $side), $lda, $n, $m), $B, (ld $B, Char<"N">, $ldb, $n, $m), (FirstUse<"beta1"> $beta, Constant<"1">), (Shadow $C)),
                    (FirstUse<"beta1">
                      (MatAxpby<""> $layout, $m, $n, (Shadow $beta), $C, (ld $C, Char<"N">, $ldc, $n, $m), (FirstUse<"beta1"> $beta, $beta), (Shadow $C)),
                      (MatAxpby<""> $layout, $m, $n, (Shadow $beta), $C, (ld $C, Char<"N">, $ldc, $n, $m), (Shadow $C))
                    ),
                    (FirstUse<"beta1"> (MatAxpby<""> $layout, $m, $n, $beta, (Shadow $C)))
                  )
                  >;

let supportsComplexReverse = 1 in
def hemm: CallBlasPattern<(Op $layout, $side, $uplo, $m, $n, $alpha, $A, $lda, $B, $ldb, $beta, $C, $ldc),
                          ["C"],
                          [cblas_layout, side, uplo, len, len, fp, mld<["side", "m", "n"]>, mld<["m", "n"]>, fp, mld<["m", "n"]>],
                   [
                        /*alpha*/ (Seq<["T", "product", "m", "n"], [], ["B"]>
                            (BlasCall<"hemm"> $layout, $side, $uplo, $m, $n, Constant<"1.0">, $A, (ld $A, (side_to_trans $side), $lda, $n, $m), (Shadow $C), Constant<"0.0">, use<"T">, (MatLD $layout, $m, $n)),
                            (GuardedSeq<["B"]>
                              (MatAxpby<""> $layout, $m, $n, (BlasConj $alpha), use<"T">, (MatLD $layout, $m, $n), (Shadow $B))),
                            (BlasConj (FrobInnerProd<""> $layout, $m, $n, $B, (ld $B, Char<"N">, $ldb, $n, $m), use<"T">))),
                        /*A*/ (HemmRevA<""> $layout, $side, $uplo, $m, $n, $alpha, $B, (ld $B, Char<"N">, $ldb, $n, $m), (Shadow $C), (Shadow $A)),
                        /*B*/ (BlasCall<"hemm"> $layout, $side, $uplo, $m, $n, (BlasConj $alpha), $A, (ld $A, (side_to_trans $side), $lda, $n, $m), (Shadow $C), Constant<"1.0">, (Shadow $B)),
                        /*beta*/ (FrobInnerProd<""> $layout, $m, $n, (Shadow $C), input<"C">),
                        /*C*/ (MatAxpby<""> $layout, $m, $n, (BlasConj $beta), (Shadow $C))
                   ],
                  (Seq<[], ["beta1"]>
                    (BlasCall<"hemm"> $layout, $side, $uplo, $m, $n, $alpha, $A, (ld $A, (side_to_trans $side), $lda, $n, $m), (Shadow $B), (FirstUse<"beta1"> $beta, Constant<"1">), (Shadow $C)),
                    (BlasCall<"hemm"> $layout, $side, $uplo, $m, $n, $alpha, (Shadow $A), $B, (ld $B, Char<"N">, $ldb, $n, $m), (FirstUse<"beta1"> $beta, Constant<"1">), (Shadow $C)),
                    (BlasCall<"hemm"> $layout, $side, $uplo, $m, $n, (Shadow $alpha), $A, (ld $A, (side_to_trans $side), $lda, $n, $m), $B, (ld $B, Char<"N">, $ldb, $n, $m), (FirstUse<"beta1"> $beta, Constant<"1">), (Shadow $C)),
                    (FirstUse<"beta1">
                      (MatAxpby<""> $layout, $m, $n, (Shadow $beta), $C, (ld $C, Char<"N">, $ldc, $n, $m), (FirstUse<"beta1"> $beta, $beta), (Shadow $C)),
                      (MatAxpby<""> $layout, $m, $n, (Shadow $beta), $C, (ld $C, Char<"N">, $ldc, $n, $m), (Shadow $C))
                    ),
                    (FirstUse<"beta1"> (MatAxpby<""> $layout, $m, $n, $beta, (Shadow $C)))
                  )
                  >;



// A += alpha * x * x^T, written to the uplo triangle of A.
def syr : CallBlasPattern<(Op $layout, $uplo, $n, $alpha, $x, $incx, $A, $lda),
                  ["A"],
                  [cblas_layout, uplo, len, fp, vinc<["n"]>, mld<["uplo", "n", "n"]>],
                  [
                    // With S = dA + dA^T, the stored triangle of dA with its
                    // diagonal doubled: dalpha += x^T S x / 2 and
                    // dx += alpha S x.
                    /* alpha */ (Seq<["Sx", "vector", "n"], [], ["x"]>
                                  (BlasCall<"scal"> $n, Constant<"2.0">, (First (Shadow $A)), (Add $lda, ConstantInt<1>)),
                                  (BlasCall<"symv"> $layout, $uplo, $n, Constant<"1.0">, (Shadow $A), $x, Constant<"0.0">, use<"Sx">, ConstantInt<1>),
                                  (BlasCall<"scal"> $n, Constant<"0.5">, (First (Shadow $A)), (Add $lda, ConstantInt<1>)),
                                  (GuardedSeq<["x"]>
                                    (BlasCall<"axpy"> $n, $alpha, use<"Sx">, ConstantInt<1>, (Shadow $x))),
                                  (BlasHalf (BlasCall<"dot"> $n, $x, use<"Sx">, ConstantInt<1>))),
                    /* x     */ (Seq<[], []>
                                  (BlasCall<"scal"> $n, Constant<"2.0">, (First (Shadow $A)), (Add $lda, ConstantInt<1>)),
                                  (BlasCall<"symv"> $layout, $uplo, $n, $alpha, (Shadow $A), $x, Constant<"1.0">, (Shadow $x)),
                                  (BlasCall<"scal"> $n, Constant<"0.5">, (First (Shadow $A)), (Add $lda, ConstantInt<1>))),
                    /* A     */ (InactiveArg)
                  ],
                  (Seq<[], []>
                    (BlasCall<"syr2"> $layout, $uplo, $n, $alpha, $x, (Shadow $x), (Shadow $A)),
                    (BlasCall<"syr"> $layout, $uplo, $n, (Shadow $alpha), $x, (Shadow $A))
                  )
                  >;

// A += alpha * (x * y^T + y * x^T), written to the uplo triangle of A.
def syr2: CallBlasPattern<(Op $layout, $uplo, $n, $alpha, $x, $incx, $y, $incy, $A, $lda),
                          ["A"],
                          [cblas_layout, uplo, len, fp, vinc<["n"]>, vinc<["n"]>, mld<["uplo", "n", "n"]>],
                  [
                    // With S as for syr: dalpha += x^T S y, dx += alpha S y
                    // and dy += alpha S x.
                    /* alpha */ (Seq<["Sy", "vector", "n"], [], ["x"]>
                                  (BlasCall<"scal"> $n, Constant<"2.0">, (First (Shadow $A)), (Add $lda, ConstantInt<1>)),
                                  (BlasCall<"symv"> $layout, $uplo, $n, Constant<"1.0">, (Shadow $A), $y, Constant<"0.0">, use<"Sy">, ConstantInt<1>),
                                  (BlasCall<"scal"> $n, Constant<"0.5">, (First (Shadow $A)), (Add $lda, ConstantInt<1>)),
                                  (GuardedSeq<["x"]>
                                    (BlasCall<"axpy"> $n, $alpha, use<"Sy">, ConstantInt<1>, (Shadow $x))),
                                  (BlasCall<"dot"> $n, $x, use<"Sy">, ConstantInt<1>)),
                    /* x     */ (Seq<[], []>
                                  (BlasCall<"scal"> $n, Constant<"2.0">, (First (Shadow $A)), (Add $lda, ConstantInt<1>)),
                                  (BlasCall<"symv"> $layout, $uplo, $n, $alpha, (Shadow $A), $y, Constant<"1.0">, (Shadow $x)),
                                  (BlasCall<"scal"> $n, Constant<"0.5">, (First (Shadow $A)), (Add $lda, ConstantInt<1>))),
                    /* y     */ (Seq<[], []>
                                  (BlasCall<"scal"> $n, Constant<"2.0">, (First (Shadow $A)), (Add $lda, ConstantInt<1>)),
                                  (BlasCall<"symv"> $layout, $uplo, $n, $alpha, (Shadow $A), $x, Constant<"1.0">, (Shadow $y)),
                                  (BlasCall<"scal"> $n, Constant<"0.5">, (First (Shadow $A)), (Add $lda, ConstantInt<1>))),
                    /* A     */ (InactiveArg)
                  ],
                  (Seq<[], []>
                    (BlasCall<"syr2"> $layout, $uplo, $n, $alpha, (Shadow $x), $y, (Shadow $A)),
                    (BlasCall<"syr2"> $layout, $uplo, $n, $alpha, $x, (Shadow $y), (Shadow $A)),
                    (BlasCall<"syr2"> $layout, $uplo, $n, (Shadow $alpha), $x, $y, (Shadow $A))
                  )
                  >;


let supportsComplexReverse = 1 in
def symv: CallBlasPattern<(Op $layout, $uplo, $n, $alpha, $A, $lda, $x, $incx, $beta, $y, $incy),
                          ["y"],
                          [cblas_layout, uplo, len, fp, mld<["uplo", "n", "n"]>, vinc<["n"]>, fp, vinc<["n"]>],
                   [
                        /*alpha*/ (Seq<["T", "vector", "n"], [], ["x"]>
                          (VecConj<""> $n, (Shadow $y)),
                          (BlasCall<"symv"> $layout, $uplo, $n, Constant<"1.0">, $A, (ld $A, Char<"N">, $lda, $n, $n), (Shadow $y), Constant<"0.0">, use<"T">, ConstantInt<1>),
                          (VecConj<""> $n, (Shadow $y)),
                          (VecConj<""> $n, use<"T">, ConstantInt<1>),
                          (GuardedSeq<["x"]>
                            (BlasCall<"axpy"> $n, (BlasConj $alpha), use<"T">, ConstantInt<1>, (Shadow $x))),
                          (IfComplex
                            (DotC<""> $n, $x, use<"T">, ConstantInt<1>),
                            (BlasCall<"dot"> $n, $x, use<"T">, ConstantInt<1>))
                          ),
                        /*A*/ (IfComplex
                          (SymvRevA<""> $layout, $uplo, $n, $alpha, $x, (Shadow $y), (Shadow $A)),
                          (Seq<[], []>
                            // syr2 adds alpha * (x * dy^T + dy * x^T), which counts
                            // the diagonal twice: doubling the diagonal before and
                            // halving it after leaves it with a single count.
                            (BlasCall<"scal"> $n, Constant<"2.0">, (First (Shadow $A)), (Add $lda, ConstantInt<1>)),
                            (BlasCall<"syr2"> $layout, $uplo, $n, $alpha, $x, (Shadow $y), (Shadow $A)),
                            (BlasCall<"scal"> $n, Constant<"0.5">, (First (Shadow $A)), (Add $lda, ConstantInt<1>))
                          )),
                        /*x*/ (Seq<[], []>
                          (VecConj<""> $n, (Shadow $y)),
                          (VecConj<""> $n, (Shadow $x)),
                          (BlasCall<"symv"> $layout, $uplo, $n, $alpha, $A, (ld $A, Char<"N">, $lda, $n, $n), (Shadow $y), Constant<"1.0">, (Shadow $x)),
                          (VecConj<""> $n, (Shadow $x)),
                          (VecConj<""> $n, (Shadow $y))),
                        /*beta*/ (IfComplex
                          (DotC<""> $n, input<"y">, (Shadow $y)),
                          (BlasCall<"dot"> $n, (Shadow $y), input<"y">)),
                        /*y*/ (VecScal<""> $n, (BlasConj $beta), (Shadow $y))
                   ],
                  // FWD: dy = dalpha A x + alpha dA x + alpha A dx + dbeta y + beta dy

                  (Seq<[], ["beta1"]>
                    // alpha A dx  (optional + beta dy)
                    (BlasCall<"symv"> $layout, $uplo, $n, $alpha,                   $A, (ld $A, Char<"N">, $lda, $n, $n),  (Shadow $x), (FirstUse<"beta1"> $beta, Constant<"1">), (Shadow $y)),

                    // alpha dA x  (optional + beta dy)
                    (BlasCall<"symv"> $layout, $uplo, $n, $alpha,                   (Shadow $A),                           $x, (FirstUse<"beta1"> $beta, Constant<"1">), (Shadow $y)),

                    // dalpha A x  (optional + beta dy)
                    (BlasCall<"symv"> $layout, $uplo, $n, (Shadow $alpha),                   $A, (ld $A, Char<"N">, $lda, $n, $n),  $x, (FirstUse<"beta1"> $beta, Constant<"1">), (Shadow $y)),

                    // (beta dy)
                    (FirstUse<"beta1"> (VecScal<""> $n, $beta, (Shadow $y))),

                    // dbeta y
                    (BlasCall<"axpy"> $n, (Shadow $beta), $y, (Shadow $y))
                  )
                  >;

let supportsComplexReverse = 1 in
def hemv: CallBlasPattern<(Op $layout, $uplo, $n, $alpha, $A, $lda, $x, $incx, $beta, $y, $incy),
                          ["y"],
                          [cblas_layout, uplo, len, fp, mld<["uplo", "n", "n"]>, vinc<["n"]>, fp, vinc<["n"]>],
                   [
                        /*alpha*/ (Seq<["T", "vector", "n"], [], ["x"]>
                          (BlasCall<"hemv"> $layout, $uplo, $n, Constant<"1.0">, $A, (ld $A, Char<"N">, $lda, $n, $n), (Shadow $y), Constant<"0.0">, use<"T">, ConstantInt<1>),
                          (GuardedSeq<["x"]>
                            (BlasCall<"axpy"> $n, (BlasConj $alpha), use<"T">, ConstantInt<1>, (Shadow $x))),
                          (DotC<""> $n, $x, use<"T">, ConstantInt<1>)
                          ),
                        /*A*/ (HemvRevA<""> $layout, $uplo, $n, $alpha, $x, (Shadow $y), (Shadow $A)),
                        /*x*/ (BlasCall<"hemv"> $layout, $uplo, $n, (BlasConj $alpha), $A, (ld $A, Char<"N">, $lda, $n, $n), (Shadow $y), Constant<"1.0">, (Shadow $x)),
                        /*beta*/ (DotC<""> $n, input<"y">, (Shadow $y)),
                        /*y*/ (VecScal<""> $n, (BlasConj $beta), (Shadow $y))
                   ],
                  (Seq<[], ["beta1"]>
                    (BlasCall<"hemv"> $layout, $uplo, $n, $alpha, $A, (ld $A, Char<"N">, $lda, $n, $n), (Shadow $x), (FirstUse<"beta1"> $beta, Constant<"1">), (Shadow $y)),
                    (BlasCall<"hemv"> $layout, $uplo, $n, $alpha, (Shadow $A), $x, (FirstUse<"beta1"> $beta, Constant<"1">), (Shadow $y)),
                    (BlasCall<"hemv"> $layout, $uplo, $n, (Shadow $alpha), $A, (ld $A, Char<"N">, $lda, $n, $n), $x, (FirstUse<"beta1"> $beta, Constant<"1">), (Shadow $y)),
                    (FirstUse<"beta1"> (VecScal<""> $n, $beta, (Shadow $y))),
                    (BlasCall<"axpy"> $n, (Shadow $beta), $y, (Shadow $y))
                  )
                  >;

let supportsComplexReverse = 1 in
def her : CallBlasPattern<(Op $layout, $uplo, $n, $alpha, $x, $incx, $A, $lda),
                  ["A"],
                  [cblas_layout, uplo, len, real_fp, vinc<["n"]>, mld<["uplo", "n", "n"]>],
                  [
                    // With H = dA + dA^H, the stored triangle of dA with its
                    // diagonal doubled: dalpha = Re(x^H H x) / 2 and
                    // dx += alpha H x.
                    /* alpha */ (Seq<["Hx", "vector", "n"], [], ["x"]>
                                  (BlasCall<"rscal"> $n, RealConstant<"2.0">, (First (Shadow $A)), (Add $lda, ConstantInt<1>)),
                                  (BlasCall<"hemv"> $layout, $uplo, $n, Constant<"1.0">, (Shadow $A), $x, Constant<"0.0">, use<"Hx">, ConstantInt<1>),
                                  (BlasCall<"rscal"> $n, RealConstant<"0.5">, (First (Shadow $A)), (Add $lda, ConstantInt<1>)),
                                  (GuardedSeq<["x"]>
                                    (BlasCall<"axpy"> $n, (ToComplex $alpha), use<"Hx">, ConstantInt<1>, (Shadow $x))),
                                  (BlasHalf (RealDotC<""> $n, $x, use<"Hx">, ConstantInt<1>))),
                    /* x     */ (Seq<[], []>
                                  (BlasCall<"rscal"> $n, RealConstant<"2.0">, (First (Shadow $A)), (Add $lda, ConstantInt<1>)),
                                  (BlasCall<"hemv"> $layout, $uplo, $n, (ToComplex $alpha), (Shadow $A), $x, Constant<"1.0">, (Shadow $x)),
                                  (BlasCall<"rscal"> $n, RealConstant<"0.5">, (First (Shadow $A)), (Add $lda, ConstantInt<1>))),
                    /* A     */ (HermZeroDiagImag<""> $layout, $n, (Shadow $A))
                  ],
                  (Seq<[], []>
                    (BlasCall<"her2"> $layout, $uplo, $n, (ToComplex $alpha), $x, (Shadow $x), (Shadow $A)),
                    (BlasCall<"her"> $layout, $uplo, $n, (Shadow $alpha), $x, (Shadow $A)),
                    (HermZeroDiagImag<""> $layout, $n, (Shadow $A))
                  )
                  >;

let supportsComplexReverse = 1 in
def her2 : CallBlasPattern<(Op $layout, $uplo, $n, $alpha, $x, $incx, $y, $incy, $A, $lda),
                  ["A"],
                  [cblas_layout, uplo, len, fp, vinc<["n"]>, vinc<["n"]>, mld<["uplo", "n", "n"]>],
                  [
                    // With H as for her: dalpha = (H x)^H y,
                    // dx += conj(alpha) H y and dy += alpha H x.
                    /* alpha */ (Seq<["Hx", "vector", "n"], [], ["y"]>
                                  (BlasCall<"rscal"> $n, RealConstant<"2.0">, (First (Shadow $A)), (Add $lda, ConstantInt<1>)),
                                  (BlasCall<"hemv"> $layout, $uplo, $n, Constant<"1.0">, (Shadow $A), $x, Constant<"0.0">, use<"Hx">, ConstantInt<1>),
                                  (BlasCall<"rscal"> $n, RealConstant<"0.5">, (First (Shadow $A)), (Add $lda, ConstantInt<1>)),
                                  (GuardedSeq<["y"]>
                                    (BlasCall<"axpy"> $n, $alpha, use<"Hx">, ConstantInt<1>, (Shadow $y))),
                                  (DotC<""> $n, use<"Hx">, ConstantInt<1>, $y)),
                    /* x     */ (Seq<[], []>
                                  (BlasCall<"rscal"> $n, RealConstant<"2.0">, (First (Shadow $A)), (Add $lda, ConstantInt<1>)),
                                  (BlasCall<"hemv"> $layout, $uplo, $n, (BlasConj $alpha), (Shadow $A), $y, Constant<"1.0">, (Shadow $x)),
                                  (BlasCall<"rscal"> $n, RealConstant<"0.5">, (First (Shadow $A)), (Add $lda, ConstantInt<1>))),
                    /* y     */ (Seq<[], []>
                                  (BlasCall<"rscal"> $n, RealConstant<"2.0">, (First (Shadow $A)), (Add $lda, ConstantInt<1>)),
                                  (BlasCall<"hemv"> $layout, $uplo, $n, $alpha, (Shadow $A), $x, Constant<"1.0">, (Shadow $y)),
                                  (BlasCall<"rscal"> $n, RealConstant<"0.5">, (First (Shadow $A)), (Add $lda, ConstantInt<1>))),
                    /* A     */ (HermZeroDiagImag<""> $layout, $n, (Shadow $A))
                  ],
                  (Seq<[], []>
                    (BlasCall<"her2"> $layout, $uplo, $n, $alpha, (Shadow $x), $y, (Shadow $A)),
                    (BlasCall<"her2"> $layout, $uplo, $n, $alpha, $x, (Shadow $y), (Shadow $A)),
                    (BlasCall<"her2"> $layout, $uplo, $n, (Shadow $alpha), $x, $y, (Shadow $A)),
                    (HermZeroDiagImag<""> $layout, $n, (Shadow $A))
                  )
                  >;

let supportsComplexReverse = 1 in
def syr2k : CallBlasPattern<(Op $layout, $uplo, $trans, $n, $k, $alpha, $A, $lda, $B, $ldb, $beta, $C, $ldc),
                  ["C"],
                  [cblas_layout, uplo, trans, len, len, fp, mld<["trans", "n", "k"]>, mld<["trans", "n", "k"]>, fp, mld<["n", "n"]>],
                  [
                    // With S = dC + dC^T, compute W = S * conj(B) (or conj(B) * S
                    // for 'T') by conjugating tri(dC) around symm and W after:
                    // dA += conj(alpha) * W and dalpha = conj(<W, A>).
                    /* alpha */ (Seq<["W", "product", "n", "k"], [], ["A"]>
                                  (TriConj<""> $layout, $uplo, $n, (Shadow $C)),
                                  (BlasCall<"scal"> $n, Constant<"2.0">, (First (Shadow $C)), (Add $ldc, ConstantInt<1>)),
                                  (BlasCall<"symm"> $layout, (trans_to_side $trans), $uplo, (Rows $trans, (Concat $n, $k), (Concat $k, $n)), Constant<"1.0">, (Shadow $C), $B, (ld $B, $trans, $ldb, $k, $n), Constant<"0.0">, use<"W">, (MatLD $layout, (Rows $trans, $n, $k), (Rows $trans, $k, $n))),
                                  (BlasCall<"scal"> $n, Constant<"0.5">, (First (Shadow $C)), (Add $ldc, ConstantInt<1>)),
                                  (TriConj<""> $layout, $uplo, $n, (Shadow $C)),
                                  (MatConj<""> $layout, (Rows $trans, (Concat $n, $k), (Concat $k, $n)), use<"W">, (MatLD $layout, (Rows $trans, $n, $k), (Rows $trans, $k, $n))),
                                  (GuardedSeq<["A"]>
                                    (MatAxpby<""> $layout, (Rows $trans, (Concat $n, $k), (Concat $k, $n)), (BlasConj $alpha), use<"W">, (MatLD $layout, (Rows $trans, $n, $k), (Rows $trans, $k, $n)), (Shadow $A))),
                                  (BlasConj (FrobInnerProd<""> $layout, (Rows $trans, $n, $k), (Rows $trans, $k, $n), $A, (ld $A, $trans, $lda, $k, $n), use<"W">))),
                    /* A     */ (SyrkRevA<""> $layout, $uplo, $trans, $n, $k, $alpha, $B, (ld $B, $trans, $ldb, $k, $n), (Shadow $C), (Shadow $A)),
                    /* B     */ (SyrkRevA<""> $layout, $uplo, $trans, $n, $k, $alpha, $A, (ld $A, $trans, $lda, $k, $n), (Shadow $C), (Shadow $B)),
                    /* beta  */ (TriInnerProd<""> $layout, $uplo, $n, (Shadow $C), input<"C">),
                    /* C     */ (TriMatAxpby<""> $layout, $uplo, $n, (BlasConj $beta), (Shadow $C))
                  ],
                  (Seq<[], ["beta1"]>
                    (BlasCall<"syr2k"> $layout, $uplo, $trans, $n, $k, $alpha, (Shadow $A), $B, (ld $B, $trans, $ldb, $k, $n), (FirstUse<"beta1"> $beta, Constant<"1">), (Shadow $C)),
                    (BlasCall<"syr2k"> $layout, $uplo, $trans, $n, $k, $alpha, $A, (ld $A, $trans, $lda, $k, $n), (Shadow $B), (FirstUse<"beta1"> $beta, Constant<"1">), (Shadow $C)),
                    (BlasCall<"syr2k"> $layout, $uplo, $trans, $n, $k, (Shadow $alpha), $A, (ld $A, $trans, $lda, $k, $n), $B, (ld $B, $trans, $ldb, $k, $n), (FirstUse<"beta1"> $beta, Constant<"1">), (Shadow $C)),
                    (FirstUse<"beta1">
                      (TriMatAxpby<""> $layout, $uplo, $n, (Shadow $beta), $C, (ld $C, Char<"N">, $ldc, $n, $n), (FirstUse<"beta1"> $beta, $beta), (Shadow $C)),
                      (TriMatAxpby<""> $layout, $uplo, $n, (Shadow $beta), $C, (ld $C, Char<"N">, $ldc, $n, $n), (Shadow $C))
                    ),
                    (FirstUse<"beta1"> (TriMatAxpby<""> $layout, $uplo, $n, $beta, (Shadow $C)))
                  )
                  >;

let supportsComplexReverse = 1 in
def syrk : CallBlasPattern<(Op $layout, $uplo, $trans, $n, $k, $alpha, $A, $lda, $beta, $C, $ldc),
                  ["C"],
                  [cblas_layout, uplo, trans, len, len, fp, mld<["trans", "n", "k"]>, fp, mld<["n", "n"]>],
                  [
                  // With S = dC + dC^T, compute W = S * conj(A) (or conj(A) * S
                  // for 'T') as for syr2k: dA += conj(alpha) * W and
                  // dalpha = conj(<W, A>) / 2.
                  /* alpha */ (Seq<["W", "product", "n", "k"], [], ["A"]>
                                (TriConj<""> $layout, $uplo, $n, (Shadow $C)),
                                (BlasCall<"scal"> $n, Constant<"2.0">, (First (Shadow $C)), (Add $ldc, ConstantInt<1>)),
                                (BlasCall<"symm"> $layout, (trans_to_side $trans), $uplo, (Rows $trans, (Concat $n, $k), (Concat $k, $n)), Constant<"1.0">, (Shadow $C), $A, (ld $A, $trans, $lda, $k, $n), Constant<"0.0">, use<"W">, (MatLD $layout, (Rows $trans, $n, $k), (Rows $trans, $k, $n))),
                                (BlasCall<"scal"> $n, Constant<"0.5">, (First (Shadow $C)), (Add $ldc, ConstantInt<1>)),
                                (TriConj<""> $layout, $uplo, $n, (Shadow $C)),
                                (MatConj<""> $layout, (Rows $trans, (Concat $n, $k), (Concat $k, $n)), use<"W">, (MatLD $layout, (Rows $trans, $n, $k), (Rows $trans, $k, $n))),
                                (GuardedSeq<["A"]>
                                  (MatAxpby<""> $layout, (Rows $trans, (Concat $n, $k), (Concat $k, $n)), (BlasConj $alpha), use<"W">, (MatLD $layout, (Rows $trans, $n, $k), (Rows $trans, $k, $n)), (Shadow $A))),
                                (BlasHalf (BlasConj (FrobInnerProd<""> $layout, (Rows $trans, $n, $k), (Rows $trans, $k, $n), $A, (ld $A, $trans, $lda, $k, $n), use<"W">)))),
                  /* A     */
                  (SyrkRevA<""> $layout, $uplo, $trans, $n, $k, $alpha, $A, (ld $A, $trans, $lda, $k, $n), (Shadow $C), (Shadow $A)),
                  /* beta  */ (TriInnerProd<""> $layout, $uplo, $n, (Shadow $C), input<"C">),
                  /* C     */ (TriMatAxpby<""> $layout, $uplo, $n, (BlasConj $beta), (Shadow $C))
                  ],
                  (Seq<[], ["beta1"]>
                    (BlasCall<"syr2k"> $layout, $uplo, $trans, $n, $k, $alpha, $A, (ld $A, $trans, $lda, $k, $n), (Shadow $A), (FirstUse<"beta1"> $beta, Constant<"1">), (Shadow $C)),
                    (BlasCall<"syrk"> $layout, $uplo, $trans, $n, $k, (Shadow $alpha), $A, (ld $A, $trans, $lda, $k, $n), (FirstUse<"beta1"> $beta, Constant<"1">), (Shadow $C)),
                    (FirstUse<"beta1">
                      (TriMatAxpby<""> $layout, $uplo, $n, (Shadow $beta), $C, (ld $C, Char<"N">, $ldc, $n, $n), (FirstUse<"beta1"> $beta, $beta), (Shadow $C)),
                      (TriMatAxpby<""> $layout, $uplo, $n, (Shadow $beta), $C, (ld $C, Char<"N">, $ldc, $n, $n), (Shadow $C))
                    ),
                    (FirstUse<"beta1"> (TriMatAxpby<""> $layout, $uplo, $n, $beta, (Shadow $C)))
                  )
                  >;

let supportsComplexReverse = 1 in
def herk : CallBlasPattern<(Op $layout, $uplo, $trans, $n, $k, $alpha, $A, $lda, $beta, $C, $ldc),
                  ["C"],
                  [cblas_layout, uplo, trans, len, len, real_fp, mld<["trans", "n", "k"]>, real_fp, mld<["uplo", "n", "n"]>],
                  [
                    // With H = dC + dC^H, the stored triangle of dC with its
                    // diagonal doubled: W = H A (or A H for 'C'),
                    // dA += alpha W and dalpha = Re(<W, A>) / 2.
                    /* alpha */ (Seq<["W", "product", "n", "k"], [], ["A"]>
                                  (BlasCall<"rscal"> $n, RealConstant<"2.0">, (First (Shadow $C)), (Add $ldc, ConstantInt<1>)),
                                  (BlasCall<"hemm"> $layout, (trans_to_side $trans), $uplo, (Rows $trans, (Concat $n, $k), (Concat $k, $n)), Constant<"1.0">, (Shadow $C), $A, (ld $A, $trans, $lda, $k, $n), Constant<"0.0">, use<"W">, (MatLD $layout, (Rows $trans, $n, $k), (Rows $trans, $k, $n))),
                                  (BlasCall<"rscal"> $n, RealConstant<"0.5">, (First (Shadow $C)), (Add $ldc, ConstantInt<1>)),
                                  (GuardedSeq<["A"]>
                                    (MatAxpby<""> $layout, (Rows $trans, (Concat $n, $k), (Concat $k, $n)), (ToComplex $alpha), use<"W">, (MatLD $layout, (Rows $trans, $n, $k), (Rows $trans, $k, $n)), (Shadow $A))),
                                  (BlasHalf (RealPart (FrobInnerProd<""> $layout, (Rows $trans, $n, $k), (Rows $trans, $k, $n), $A, (ld $A, $trans, $lda, $k, $n), use<"W">)))),
                    /* A     */ (Seq<[], []>
                                  (BlasCall<"rscal"> $n, RealConstant<"2.0">, (First (Shadow $C)), (Add $ldc, ConstantInt<1>)),
                                  (BlasCall<"hemm"> $layout, (trans_to_side $trans), $uplo, (Rows $trans, (Concat $n, $k), (Concat $k, $n)), (ToComplex $alpha), (Shadow $C), $A, (ld $A, $trans, $lda, $k, $n), Constant<"1.0">, (Shadow $A)),
                                  (BlasCall<"rscal"> $n, RealConstant<"0.5">, (First (Shadow $C)), (Add $ldc, ConstantInt<1>))),
                    /* beta  */ (HermTriInnerProd<""> $layout, $uplo, $n, (Shadow $C), input<"C">),
                    /* C     */ (Seq<[], []>
                      (TriMatAxpby<""> $layout, $uplo, $n, (ToComplex $beta), (Shadow $C)),
                      (HermZeroDiagImag<""> $layout, $n, (Shadow $C)))
                  ],
                  (Seq<[], ["beta1"]>
                    (BlasCall<"her2k"> $layout, $uplo, $trans, $n, $k, (ToComplex $alpha), $A, (ld $A, $trans, $lda, $k, $n), (Shadow $A), (FirstUse<"beta1"> $beta, RealConstant<"1">), (Shadow $C)),
                    (BlasCall<"herk"> $layout, $uplo, $trans, $n, $k, (Shadow $alpha), $A, (ld $A, $trans, $lda, $k, $n), (FirstUse<"beta1"> $beta, RealConstant<"1">), (Shadow $C)),
                    (FirstUse<"beta1">
                      (TriMatAxpby<""> $layout, $uplo, $n, (ToComplex (Shadow $beta)), $C, (ld $C, Char<"N">, $ldc, $n, $n), (FirstUse<"beta1"> (ToComplex $beta), (ToComplex $beta)), (Shadow $C)),
                      (TriMatAxpby<""> $layout, $uplo, $n, (ToComplex (Shadow $beta)), $C, (ld $C, Char<"N">, $ldc, $n, $n), (Shadow $C))
                    ),
                    (FirstUse<"beta1"> (TriMatAxpby<""> $layout, $uplo, $n, (ToComplex $beta), (Shadow $C))),
                    (HermZeroDiagImag<""> $layout, $n, (Shadow $C))
                  )
                  >;

let supportsComplexReverse = 1 in
def her2k : CallBlasPattern<(Op $layout, $uplo, $trans, $n, $k, $alpha, $A, $lda, $B, $ldb, $beta, $C, $ldc),
                  ["C"],
                  [cblas_layout, uplo, trans, len, len, fp, mld<["trans", "n", "k"]>, mld<["trans", "n", "k"]>, real_fp, mld<["uplo", "n", "n"]>],
                  [
                    // With H as for herk: W = H A (or A H for 'C'),
                    // dB += alpha W (or conj(alpha) W for 'C'),
                    // dalpha = <W, B> (or conj(<W, B>) for 'C'), and
                    // dA += conj(alpha) H B (or alpha B H for 'C').
                    /* alpha */ (Seq<["W", "product", "n", "k"], [], ["B"]>
                                  (BlasCall<"rscal"> $n, RealConstant<"2.0">, (First (Shadow $C)), (Add $ldc, ConstantInt<1>)),
                                  (BlasCall<"hemm"> $layout, (trans_to_side $trans), $uplo, (Rows $trans, (Concat $n, $k), (Concat $k, $n)), Constant<"1.0">, (Shadow $C), $A, (ld $A, $trans, $lda, $k, $n), Constant<"0.0">, use<"W">, (MatLD $layout, (Rows $trans, $n, $k), (Rows $trans, $k, $n))),
                                  (BlasCall<"rscal"> $n, RealConstant<"0.5">, (First (Shadow $C)), (Add $ldc, ConstantInt<1>)),
                                  (GuardedSeq<["B"]>
                                    (MatAxpby<""> $layout, (Rows $trans, (Concat $n, $k), (Concat $k, $n)), (Rows $trans, $alpha, (BlasConj $alpha)), use<"W">, (MatLD $layout, (Rows $trans, $n, $k), (Rows $trans, $k, $n)), (Shadow $B))),
                                  (BlasConjIfC (FrobInnerProd<""> $layout, (Rows $trans, $n, $k), (Rows $trans, $k, $n), $B, (ld $B, $trans, $ldb, $k, $n), use<"W">), $trans)),
                    /* A     */ (Seq<[], []>
                                  (BlasCall<"rscal"> $n, RealConstant<"2.0">, (First (Shadow $C)), (Add $ldc, ConstantInt<1>)),
                                  (BlasCall<"hemm"> $layout, (trans_to_side $trans), $uplo, (Rows $trans, (Concat $n, $k), (Concat $k, $n)), (Rows $trans, (BlasConj $alpha), $alpha), (Shadow $C), $B, (ld $B, $trans, $ldb, $k, $n), Constant<"1.0">, (Shadow $A)),
                                  (BlasCall<"rscal"> $n, RealConstant<"0.5">, (First (Shadow $C)), (Add $ldc, ConstantInt<1>))),
                    /* B     */ (Seq<[], []>
                                  (BlasCall<"rscal"> $n, RealConstant<"2.0">, (First (Shadow $C)), (Add $ldc, ConstantInt<1>)),
                                  (BlasCall<"hemm"> $layout, (trans_to_side $trans), $uplo, (Rows $trans, (Concat $n, $k), (Concat $k, $n)), (Rows $trans, $alpha, (BlasConj $alpha)), (Shadow $C), $A, (ld $A, $trans, $lda, $k, $n), Constant<"1.0">, (Shadow $B)),
                                  (BlasCall<"rscal"> $n, RealConstant<"0.5">, (First (Shadow $C)), (Add $ldc, ConstantInt<1>))),
                    /* beta  */ (HermTriInnerProd<""> $layout, $uplo, $n, (Shadow $C), input<"C">),
                    /* C     */ (Seq<[], []>
                      (TriMatAxpby<""> $layout, $uplo, $n, (ToComplex $beta), (Shadow $C)),
                      (HermZeroDiagImag<""> $layout, $n, (Shadow $C)))
                  ],
                  (Seq<[], ["beta1"]>
                    (BlasCall<"her2k"> $layout, $uplo, $trans, $n, $k, $alpha, (Shadow $A), $B, (ld $B, $trans, $ldb, $k, $n), (FirstUse<"beta1"> $beta, RealConstant<"1">), (Shadow $C)),
                    (BlasCall<"her2k"> $layout, $uplo, $trans, $n, $k, $alpha, $A, (ld $A, $trans, $lda, $k, $n), (Shadow $B), (FirstUse<"beta1"> $beta, RealConstant<"1">), (Shadow $C)),
                    (BlasCall<"her2k"> $layout, $uplo, $trans, $n, $k, (Shadow $alpha), $A, (ld $A, $trans, $lda, $k, $n), $B, (ld $B, $trans, $ldb, $k, $n), (FirstUse<"beta1"> $beta, RealConstant<"1">), (Shadow $C)),
                    (FirstUse<"beta1">
                      (TriMatAxpby<""> $layout, $uplo, $n, (ToComplex (Shadow $beta)), $C, (ld $C, Char<"N">, $ldc, $n, $n), (FirstUse<"beta1"> (ToComplex $beta), (ToComplex $beta)), (Shadow $C)),
                      (TriMatAxpby<""> $layout, $uplo, $n, (ToComplex (Shadow $beta)), $C, (ld $C, Char<"N">, $ldc, $n, $n), (Shadow $C))
                    ),
                    (FirstUse<"beta1"> (TriMatAxpby<""> $layout, $uplo, $n, (ToComplex $beta), (Shadow $C))),
                    (HermZeroDiagImag<""> $layout, $n, (Shadow $C))
                  )
                  >;

let supportsComplexReverse = 1 in
def spmv : CallBlasPattern<(Op $layout, $uplo, $n, $alpha, $ap, $x, $incx, $beta, $y, $incy),
                  ["y"],
                  [cblas_layout, uplo, len, fp, ap<["n"]>, vinc<["n"]>, fp, vinc<["n"]>],
                  [
                  /* alpha */ (Seq<["T", "vector", "n"], [], ["x"]>
                    (VecConj<""> $n, (Shadow $y)),
                    (BlasCall<"spmv"> $layout, $uplo, $n, Constant<"1.0">, $ap, (Shadow $y), Constant<"0.0">, use<"T">, ConstantInt<1>),
                    (VecConj<""> $n, (Shadow $y)),
                    (VecConj<""> $n, use<"T">, ConstantInt<1>),
                    (GuardedSeq<["x"]>
                      (BlasCall<"axpy"> $n, (BlasConj $alpha), use<"T">, ConstantInt<1>, (Shadow $x))),
                    (IfComplex
                      (DotC<""> $n, $x, use<"T">, ConstantInt<1>),
                      (BlasCall<"dot"> $n, $x, use<"T">, ConstantInt<1>))),
                  /* ap    */ (IfComplex
                    (SpmvRevA<""> $layout, $uplo, $n, $alpha, $x, (Shadow $y), (Shadow $ap)),
                    (Seq<[], []>
                      (BlasCall<"spr2"> $layout, $uplo, $n, $alpha, $x, (Shadow $y), (Shadow $ap)),
                      (SpmvDiagUpdate<""> $layout, $uplo, $n, $alpha, $x, (Shadow $y), (Shadow $ap)))),
                  /* x     */ (Seq<[], []>
                    (VecConj<""> $n, (Shadow $y)),
                    (VecConj<""> $n, (Shadow $x)),
                    (BlasCall<"spmv"> $layout, $uplo, $n, $alpha, $ap, (Shadow $y), Constant<"1.0">, (Shadow $x)),
                    (VecConj<""> $n, (Shadow $x)),
                    (VecConj<""> $n, (Shadow $y))),
                  /* beta  */ (IfComplex
                    (DotC<""> $n, input<"y">, (Shadow $y)),
                    (BlasCall<"dot"> $n, (Shadow $y), input<"y">)),
                  /* y     */ (VecScal<""> $n, (BlasConj $beta), (Shadow $y))
                  ],
                  (Seq<[], ["beta1"]>
                    (BlasCall<"spmv"> $layout, $uplo, $n, $alpha,          $ap,           (Shadow $x), (FirstUse<"beta1"> $beta, Constant<"1">), (Shadow $y)),
                    (BlasCall<"spmv"> $layout, $uplo, $n, $alpha,          (Shadow $ap),           $x, (FirstUse<"beta1"> $beta, Constant<"1">), (Shadow $y)),
                    (BlasCall<"spmv"> $layout, $uplo, $n, (Shadow $alpha), $ap,                    $x, (FirstUse<"beta1"> $beta, Constant<"1">), (Shadow $y)),
                    (FirstUse<"beta1"> (VecScal<""> $n, $beta, (Shadow $y))),
                    (BlasCall<"axpy"> $n, (Shadow $beta), $y, (Shadow $y))
                  )
                  >;

let supportsComplexReverse = 1 in
def hpmv : CallBlasPattern<(Op $layout, $uplo, $n, $alpha, $ap, $x, $incx, $beta, $y, $incy),
                  ["y"],
                  [cblas_layout, uplo, len, fp, ap<["n"]>, vinc<["n"]>, fp, vinc<["n"]>],
                  [
                  /* alpha */ (Seq<["T", "vector", "n"], [], ["x"]>
                    (BlasCall<"hpmv"> $layout, $uplo, $n, Constant<"1.0">, $ap, (Shadow $y), Constant<"0.0">, use<"T">, ConstantInt<1>),
                    (GuardedSeq<["x"]>
                      (BlasCall<"axpy"> $n, (BlasConj $alpha), use<"T">, ConstantInt<1>, (Shadow $x))),
                    (DotC<""> $n, $x, use<"T">, ConstantInt<1>)),
                  /* ap    */ (HpmvRevA<""> $layout, $uplo, $n, $alpha, $x, (Shadow $y), (Shadow $ap)),
                  /* x     */ (BlasCall<"hpmv"> $layout, $uplo, $n, (BlasConj $alpha), $ap, (Shadow $y), Constant<"1.0">, (Shadow $x)),
                  /* beta  */ (DotC<""> $n, input<"y">, (Shadow $y)),
                  /* y     */ (VecScal<""> $n, (BlasConj $beta), (Shadow $y))
                  ],
                  (Seq<[], ["beta1"]>
                    (BlasCall<"hpmv"> $layout, $uplo, $n, $alpha,          $ap,           (Shadow $x), (FirstUse<"beta1"> $beta, Constant<"1">), (Shadow $y)),
                    (BlasCall<"hpmv"> $layout, $uplo, $n, $alpha,          (Shadow $ap),           $x, (FirstUse<"beta1"> $beta, Constant<"1">), (Shadow $y)),
                    (BlasCall<"hpmv"> $layout, $uplo, $n, (Shadow $alpha), $ap,                    $x, (FirstUse<"beta1"> $beta, Constant<"1">), (Shadow $y)),
                    (FirstUse<"beta1"> (VecScal<""> $n, $beta, (Shadow $y))),
                    (BlasCall<"axpy"> $n, (Shadow $beta), $y, (Shadow $y))
                  )
                  >;

def hpr2 : CallBlasPattern<(Op $layout, $uplo, $n, $alpha, $x, $incx, $y, $incy, $ap),
                  ["ap"],
                  [cblas_layout, uplo, len, fp, vinc<["n"]>, vinc<["n"]>, ap<["n"]>],
                  [
                  /* alpha */ (AssertingInactiveArg),
                  /* x     */ (AssertingInactiveArg),
                  /* y     */ (AssertingInactiveArg),
                  /* ap    */ (AssertingInactiveArg),
                  ]
                  >;

// B2 = inv(A^T) B
// dB = inv(A^T) dB2
// d(A^T) −= dB B2^T
let cacheAfterPrimal = 1, reverseRuleOrder = 1, supportsComplexReverse = 1 in
def trtrs : CallBlasPattern<(Op $layout, $uplo, $trans, $diag, $n, $nrhs, $A, $lda, $B, $ldb, $info),
                  ["B"],
                  [cblas_layout, uplo, trans, diag, len, len, mld<["uplo", "n", "n"]>, mld<["n", "nrhs"]>, info],
                  [
                  /* a     */ (TriRankKUpdate<""> $layout, Char<"L">, $uplo, $trans, $diag, $n, $nrhs, Constant<"-1.0">, (Shadow $B), $B, (ld $B, Char<"N">, $ldb, $nrhs, $n), (Shadow $A)),
                  /* b     */ (Seq<[], []>
                      (MatConjIfTrans<""> $layout, $trans, $n, $nrhs, (Shadow $B)),
                      (TriSolve<""> $layout, $uplo, transpose<"trans">, $diag, $n, $nrhs, $A, (ld $A, Char<"N">, $lda, $n, $n), (Shadow $B)),
                      (MatConjIfTrans<""> $layout, $trans, $n, $nrhs, (Shadow $B))),
                  ],
                  // FWD, after the primal: dX = op(A) \ (dB - op(tri(dA)) X)
                  (AfterPrimal
                    (TriMatMulAdd<""> $layout, Char<"L">, $uplo, $trans, $diag, $n, $nrhs, Constant<"-1.0">, (Shadow $A), $B, (ld $B, Char<"N">, $ldb, $nrhs, $n), (Shadow $B)),
                    (TriSolve<""> $layout, $uplo, $trans, $diag, $n, $nrhs, $A, (ld $A, Char<"N">, $lda, $n, $n), (Shadow $B))
                  )
                  >;

def spr2 : CallBlasPattern<(Op $layout, $uplo, $n, $alpha, $x, $incx, $y, $incy, $ap),
                  ["ap"],
                  [cblas_layout, uplo, len, fp, vinc<["n"]>, vinc<["n"]>, ap<["n"]>],
                  [
                  /* alpha */ (AssertingInactiveArg),
                  /* x     */ (AssertingInactiveArg),
                  /* y     */ (AssertingInactiveArg),
                  /* ap    */ (AssertingInactiveArg),
                  ]
                  >;

// def spr : CallBlasPattern<(Op $layout, $uplo, $n, $alpha, $x, $incx, $v, $ld),
//                   [cblas_layout, uplo, len, fp, vinc, vld],
//                   []
//                   >;
// 
// def gbmv : CallBlasPattern<(Op $layout, $transa, $m, $n, $ml, $mu, $alpha, $v, $ld, $x, $incx, $beta, $y, $incy),
//                   [cblas_layout, trans, len, len, bw, bw, fp, vld, vinc, fp, vinc],
//                   []
//                   >;
// 
// def sbmv : CallBlasPattern<(Op $layout, $uplo, $n, $k, $alpha, $v, $ld, $x, $incx, $beta, $y, $incy),
//                   [cblas_layout, uplo, len, hbw, fp, vld, vinc, fp, vinc],
//                   []
//                   >;
// 
// def tbmv : CallBlasPattern<(Op $layout, $uplo, $transa, $diag, $n, $k, $v, $ld, $x, $incx),
//                   [cblas_layout, uplo, trans, diag, len, bw, vld, vinc],
//                   []
//                   >;
// 
// def tbsv : CallBlasPattern<(Op $layout, $uplo, $transa, $diag, $n, $k, $v, $ld, $x, $incx),
//                   [cblas_layout, uplo, trans, diag, len, bw, vld, vinc],
//                   []
//                   >;
// 
// // Lv 3
// 
// 

//  Solve op( A )*X = alpha*B,   or   X*op( A ) = alpha*B,
let cacheAfterPrimal = 1, supportsComplexReverse = 1 in
def trsm: CallBlasPattern<(Op $layout, $side, $uplo, $transa, $diag, $m, $n, $alpha, $A, $lda, $B, $ldb),
                  ["B"],
                  [cblas_layout, side, uplo, trans, diag, len, len, fp, mld<["side", "m", "n"]>, mld<["m","n"]>],
                  [
                    // dalpha += <op(A)^{-1} B, dB>, solving with alpha = 1 in
                    // a temporary from the B that the call was given (exact at
                    // alpha == 0).
                    /* alpha */ (Seq<["AB", "product", "m", "n"], []>
                        (MatAxpby<""> $layout, $m, $n, Constant<"1.0">, input<"B">, (MatLD $layout, $m, $n), Constant<"0.0">, use<"AB">, (MatLD $layout, $m, $n)),
                        (BlasCall<"trsm"> $layout, $side, $uplo, $transa, $diag, $m, $n, Constant<"1.0">, $A, (ld $A, (side_to_trans $side), $lda, $n, $m), use<"AB">, (MatLD $layout, $m, $n)),
                        (FrobInnerProd<""> $layout, $m, $n, (Shadow $B), use<"AB">)),
                    /* A     */ (TriSolveAdjA<""> $layout, $side, $uplo, $transa, transpose<"transa">, $diag, $m, $n, $alpha, $A, (ld $A, (side_to_trans $side), $lda, $n, $m), $B, (ld $B, Char<"N">, $ldb, $n, $m), (Shadow $B), (Shadow $A)),
                    /* B     */ (Seq<[], []>
                        (MatConjIfTrans<""> $layout, $transa, $m, $n, (Shadow $B)),
                        (TriMatSolve<""> $layout, $side, $uplo, transpose<"transa">, $diag, $m, $n, (BlasConj $alpha, $transa), $A, (ld $A, (side_to_trans $side), $lda, $n, $m), (Shadow $B)),
                        (MatConjIfTrans<""> $layout, $transa, $m, $n, (Shadow $B))),
                  ],
                  // FWD: dX = op(A) \ (alpha dB + dalpha B - op(tri(dA)) X)
                  // (and divided from the right for side 'R'). B is scaled
                  // before the call overwrites it with X. If only B is active
                  // the scaling is left to the solve.
                  (Seq<[], ["scaled"]>
                    (MatAxpby<""> $layout, $m, $n, (Shadow $alpha), $B, (ld $B, Char<"N">, $ldb, $n, $m), (FirstUse<"scaled"> $alpha, $alpha), (Shadow $B)),
                    (FirstUse<"scaled">
                      (GuardedSeq<["A", "B"]>
                        (MatAxpby<""> $layout, $m, $n, (FirstUse<"scaled"> $alpha, $alpha), (Shadow $B))
                      )
                    ),
                    (AfterPrimal
                      (TriMatMulAdd<""> $layout, $side, $uplo, $transa, $diag, $m, $n, Constant<"-1.0">, (Shadow $A), $B, (ld $B, Char<"N">, $ldb, $n, $m), (Shadow $B), $alpha),
                      (BlasCall<"trsm", "scaled", "alpha"> $layout, $side, $uplo, $transa, $diag, $m, $n, (FirstUse<"scaled"> $alpha, Constant<"1.0">), $A, (ld $A, (side_to_trans $side), $lda, $n, $m), (Shadow $B))
                    )
                  )
                  >;

let cacheAfterPrimal = 1, supportsComplexReverse = 1 in
def potrf: CallBlasPattern<(Op $layout, $uplo, $n, $A, $lda, $info),
                  ["A"],
                  [cblas_layout, uplo, len, mld<["uplo", "n", "n"]>, info],
                  [
                    /* A     */ (PotrfRev<""> $layout, $uplo, $n, $A, (ld $A, Char<"N">, $lda, $n, $n), (Shadow $A))
                  ],
                  (AfterPrimal
                    (PotrfFwd<""> $layout, $uplo, $n, $A, (ld $A, Char<"N">, $lda, $n, $n), (Shadow $A), $info)
                  )
                  >;


let cacheAfterPrimal = 1, supportsComplexReverse = 1 in
def potrs: CallBlasPattern<(Op $layout, $uplo, $n, $nrhs, $A, $lda, $B, $ldb, $info),
                  ["B"],
                  [cblas_layout, uplo, len, len, mld<["uplo", "n", "n"]>, mld<["n", "nrhs"]>, info],
                  [
                    /* A */ (PotrsRev<""> $layout, $uplo, $n, $nrhs, $A, (ld $A, Char<"N">, $lda, $n, $n), $B, (ld $B, Char<"N">, $ldb, $nrhs, $n), (Shadow $B), (Shadow $A)),
                    /* B */ (PotrsSolve<""> $layout, $uplo, $n, $nrhs, $A, (ld $A, Char<"N">, $lda, $n, $n), (Shadow $B), Alloca<1>)
                  ],
                  // FWD, after the primal (with F = L for 'L', F = U^H for 'U'):
                  // dX = F^{-H} (F^{-1} (dB - dF (F^H X)) - dF^H X)
                  (AfterPrimal
                    (Seq<[], ["solved"]>
                      (GuardedSeq<["A", "B"]>
                        (PotrsFwd<""> $layout, $uplo, $n, $nrhs, $A, (ld $A, Char<"N">, $lda, $n, $n), (Shadow $A), $B, (ld $B, Char<"N">, $ldb, $nrhs, $n), (FirstUse<"solved"> (Shadow $B), (Shadow $B)))
                      ),
                      (FirstUse<"solved">
                        (PotrsSolve<""> $layout, $uplo, $n, $nrhs, $A, (ld $A, Char<"N">, $lda, $n, $n), (Shadow $B), Alloca<1>)
                      )
                    )
                  )
                  >;
