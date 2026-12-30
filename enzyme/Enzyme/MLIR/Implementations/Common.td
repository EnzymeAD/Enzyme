#ifndef ENZYME_MLIR_IMPLEMENTATIONS_COMMON
#define ENZYME_MLIR_IMPLEMENTATIONS_COMMON

class InactiveOp<string dialect_, string opName_> {
  string dialect = dialect_;
  string opName = opName_;
}

class AllocationOp<string dialect_, string opName_> {
  string dialect = dialect_;
  string opName = opName_;
}

class ControlFlowOp<string dialect_, string opName_, string impl_> {
  string dialect = dialect_;
  string opName = opName_;
  string impl = impl_;
}

class SingleRegionControlFlowOp<string dialect_, string opName_>
    : ControlFlowOp<dialect_, opName_,
        "Operation *createWithShadows(Operation *op, OpBuilder &builder, "
        "MGradientUtils *gutils, Operation *original, "
        "ValueRange remappedOperands, TypeRange rettys) const { "
        "return " # dialect_ # "::" # opName_ #
        "::create(builder, op->getLoc(), rettys, remappedOperands, "
        "original->getAttrs()); }">;

class InactiveArgSpec {
  bit asserting;
}
def InactiveArg : InactiveArgSpec {
  bit asserting = 0;
}
def AssertingInactiveArg : InactiveArgSpec {
  bit asserting = 1;
}

class Variadic<string getter_> {
  string getter = getter_;
}

def Unimplemented {

}

class MemoryIdentityOp<string dialect_, string opName_, list<int> ptrargs_, list<int> storedargs_ = [], dag patternToMatch=(Unimplemented), list<dag> reverse_ = []> {
  string dialect = dialect_;
  string opName = opName_;
  dag PatternToMatch = patternToMatch;
  list<int> ptrargs = ptrargs_;
  list<int> storedargs = storedargs_;
  list<dag> reverse = reverse_;
}

class ReadOnlyIdentityOp<string dialect_, string opName_, list<int> ptrargs_, dag patternToMatch=(Unimplemented), list<dag> reverse_ = []> : MemoryIdentityOp<dialect_, opName_, ptrargs_, [], patternToMatch, reverse_>;

// A read-only identity op whose results are views of the memory its ptrargs
// point to. It has no adjoint; in reverse mode the shadow of a result is the
// op applied to the shadows of the ptrargs.
class MemoryViewIdentityOp<string dialect_, string opName_, list<int> ptrargs_> : ReadOnlyIdentityOp<dialect_, opName_, ptrargs_>;

class ReturnOp<string dialect_, string opName_> {
  string dialect = dialect_;
  string opName = opName_;
}

class CallOp<string dialect_, string opName_> {
  string dialect = dialect_;
  string opName = opName_;
}

class BranchOp<string dialect_, string opName_> {
  string dialect = dialect_;
  string opName = opName_;
}

class RegionTerminatorOp<string dialect_, string opName_> {
  string dialect = dialect_;
  string opName = opName_;
}

class ForwardFromSummedReverseInternal<int unused_> {
  int unused = unused_;
}
def ForwardFromSummedReverse : ForwardFromSummedReverseInternal<0>;


class MLIRDerivative<string dialect_, string opName_, dag patternToMatch, list<dag> resultOps, dag forwardOps=(ForwardFromSummedReverse)> {
  string dialect = dialect_;
  string opName = opName_;
  dag PatternToMatch = patternToMatch;
  list<dag> ArgDerivatives = resultOps;
  dag ArgDuals = forwardOps;
}

class Operation<bit usesPrimal_, bit usesShadow_, bit usesCustom_=0> {
  bit usesPrimal = usesPrimal_;
  bit usesShadow = usesShadow_;
  bit usesCustom = usesCustom_;
}

class DiffeRetIndex<list<int> indices_> {
  list<int> indices = indices_;
}
def DiffeRet : DiffeRetIndex<[-1]>;

def Shadow : Operation</*primal*/0, /*shadow*/1> {
}

class MultiReturn : Operation</*primal*/1, /*shadow*/0>;

def ArrayRet : MultiReturn;

class GlobalExpr<bit uses_primal, bit uses_shadow, string val> : Operation<uses_primal, uses_shadow> {
  string value = val;
}

// Class for a dag operator that generates either a or b
// It can then be used with a two or three arguments.
// The two arguments version is (StaticSelect a, b)
// The three arguments version accepts a name as a first argument
// which is then available in the condition as a `Value` under the
// variable `imVal`.
class StaticSelect<string condition_> : Operation</*usesPrimal*/0, /*usesShadow*/0, /*usesCustom*/0> {
  string condition = condition_;
}

def SelectIfAllResultsActive : StaticSelect<
  "mlir::enzyme::allResultsActive(op, gutils)">;

class Inst<string mnemonic, string dialect_, string postop_="", string preop_="">  : Operation</*primal*/1, /*shadow*/0> {
  string name = mnemonic;
  string dialect = dialect_;
  string postop = postop_;
  string preop = preop_;
}

def Op {
}

class SubRoutine<dag patternToMatch, dag insts_> : Operation</*primal*/1,/*shadow*/0> {
  dag PatternToMatch = patternToMatch;
  dag insts = insts_;
}

def SelectIfStrongZero : StaticSelect<"gutils->strongZero">;
def SelectIfActive : StaticSelect<"!gutils->isConstantValue(imVal)">;

def SelectIfComplex : StaticSelect<[{
  auto ty = imVal.getType();
  isa<ComplexType>(ty) ||
    (isa<TensorType>(ty) &&
      isa<ComplexType>(cast<TensorType>(ty).getElementType()));
}]>;

class ConstantFP<string val, string dialect_, string op_, string type_=""> : Operation</*primal*/0, /*shadow*/0> {
  string value = val;
  string dialect = dialect_;
  string opName = op_;
  string type = type_;
}

// Integer constant with the type of the given operand. Generated exactly
// like ConstantFP, because getConstantAttr picks the attribute from the type.
// But communicates the intention of the rule better.
class ConstantInt<string val, string dialect_, string op_, string type_="">
    : ConstantFP<val, dialect_, op_, type_>;

class ConstantCFP<string re, string im, string dialect_, string op_, string type_="">
    : ConstantFP<re, dialect_, op_, type_> {
  string imag = im;
}

class ComplexConstant<string re, string im="0">
    : ConstantCFP<re, im, "complex", "ConstantOp", "mlir::ArrayAttr">;

def ResultTypes : GlobalExpr</*needsprimal*/0, /*needsshadow*/0, "op->getResultTypes()">;
def ResultShadowTypes : GlobalExpr</*needsprimal*/0, /*needsshadow*/0, [{
  SmallVector<Type> shadowTypes(op->getResultTypes());
  for (Type &ty : shadowTypes)
    ty = cast<AutoDiffTypeInterface>(ty).getShadowType(gutils->width);
  shadowTypes;
}]>;

def TypeOf : Operation</*primal*/0, /*shadow*/0> {
}

// Element type of the op's first operand, which must be of complex type.
def ComplexElementType : GlobalExpr</*needsprimal*/0, /*needsshadow*/0,
  "cast<ComplexType>(op->getOperand(0).getType()).getElementType()">;

class ComplexInst<string m> : Inst<m, "complex">;
class ArithInst<string m> : Inst<m, "arith">;
class LlvmInst<string m> : Inst<m, "LLVM">;
class MathInst<string m> : Inst<m, "math">;

def AddF : ArithInst<"AddFOp">;
def SubF : ArithInst<"SubFOp">;
def SubI : ArithInst<"SubIOp">;
def NegF : ArithInst<"NegFOp">;
def MulF : ArithInst<"MulFOp">;
def DivF : ArithInst<"DivFOp">;
def RemF : ArithInst<"RemFOp">;
def CmpF : ArithInst<"CmpFOp">;
def CmpI : ArithInst<"CmpIOp">;
def Arith_Select : ArithInst<"SelectOp">;
def Llvm_Select : LlvmInst<"SelectOp">;

def AndI : ArithInst<"AndIOp">;
def OrI : ArithInst<"OrIOp">;


def SItoF : ArithInst<"SIToFPOp">;

def Arith_OEQ : GlobalExpr</*needsprimal*/0, /*needsshadow*/0, "arith::CmpFPredicate::OEQ">;
def Arith_OGE : GlobalExpr</*needsprimal*/0, /*needsshadow*/0, "arith::CmpFPredicate::OGE">;
def Arith_OLT : GlobalExpr</*needsprimal*/0, /*needsshadow*/0, "arith::CmpFPredicate::OLT">;
def Arith_OGT : GlobalExpr</*needsprimal*/0, /*needsshadow*/0, "arith::CmpFPredicate::OGT">;
def Arith_EQ : GlobalExpr</*needsprimal*/0, /*needsshadow*/0, "arith::CmpIPredicate::eq">;

def CheckedMulF : SubRoutine<(Op $diffret, $x),
                  (
                    SelectIfStrongZero
                    (Arith_Select (CmpF (Arith_OEQ), $diffret, (ConstantFP<"0","arith", "ConstantOp"> $diffret):$zero), $zero, (MulF $diffret, $x)),
                    (MulF $diffret, $x)
                  )>;

def CheckedDivF : SubRoutine<(Op $diffret, $x),
                  (
                    SelectIfStrongZero
                    (Arith_Select (CmpF (Arith_OEQ), $diffret, (ConstantFP<"0","arith", "ConstantOp"> $diffret):$zero), $zero, (DivF $diffret, $x)),
                    (DivF $diffret, $x)
                  )>;

def LlvmCheckedMulF : LlvmInst<"FMulOp">;
def LlvmExpF : LlvmInst<"ExpOp">;

def ComplexCreate : ComplexInst<"CreateOp">;
def ComplexRe : ComplexInst<"ReOp">;
def ComplexIm : ComplexInst<"ImOp">;
def ComplexMul : ComplexInst<"MulOp">;
def ComplexDiv : ComplexInst<"DivOp">;
def ComplexEq : ComplexInst<"EqualOp">;
def ComplexSub : ComplexInst<"SubOp">;
def ComplexNeg : ComplexInst<"NegOp">;
def ComplexSin : ComplexInst<"SinOp">;
def ComplexCos : ComplexInst<"CosOp">;
def ComplexAdd : ComplexInst<"AddOp">;
def ComplexTanh : ComplexInst<"TanhOp">;
def ComplexExp : ComplexInst<"ExpOp">;
def ComplexSqrt : ComplexInst<"SqrtOp">;
def ComplexRsqrt : ComplexInst<"RsqrtOp">;
def ComplexPow : ComplexInst<"PowOp">;
def ComplexPowi : ComplexInst<"PowiOp">;
// complex::PowiOp has no builder that defaults its optional fastmath attribute,
// so it has to be passed explicitly as the last argument of ComplexPowi.
def NoFastMathAttr : GlobalExpr</*needsprimal*/0, /*needsshadow*/0, "arith::FastMathFlagsAttr()">;
def ComplexLog : ComplexInst<"LogOp">;
def ComplexSign : ComplexInst<"SignOp">;


def CheckedComplexMul : SubRoutine<(Op $diffret, $x),
                  (
                    SelectIfStrongZero
                    (Arith_Select (ComplexEq $diffret, (ComplexConstant<"0"> $diffret):$zero), $zero, (ComplexMul $diffret, $x)),
                    (ComplexMul $diffret, $x)
                  )>;

def CheckedComplexDiv : SubRoutine<(Op $diffret, $x),
                  (
                    SelectIfStrongZero
                    (Arith_Select (ComplexEq $diffret, (ComplexConstant<"0"> $diffret):$zero), $zero, (ComplexDiv $diffret, $x)),
                    (ComplexDiv $diffret, $x)
                  )>;

def CosF : MathInst<"CosOp">;
def SinF : MathInst<"SinOp">;
def CoshF : MathInst<"CoshOp">;
def SinhF : MathInst<"SinhOp">;
def ExpF : MathInst<"ExpOp">;
def Exp2F : MathInst<"Exp2Op">;
def SqrtF : MathInst<"SqrtOp">;
def AbsF : MathInst<"AbsFOp">;
def PowF : MathInst<"PowFOp">;
def LogF : MathInst<"LogOp">;
def TanhF : MathInst<"TanhOp">;
def CbrtF : MathInst<"CbrtOp">;
def CopySignF : MathInst<"CopySignOp">;
def IsNanF : MathInst<"IsNaNOp">;
def FloorF : MathInst<"FloorOp">;
def RsqrtF : MathInst<"RsqrtOp">;
def SincosSinF : Inst<"SincosOp", "math", ".getSin()">;
def SincosCosF : Inst<"SincosOp", "math", ".getCos()">;
def FPowI : MathInst<"FPowIOp">;

#endif // ENZYME_MLIR_IMPLEMENTATIONS_COMMON
