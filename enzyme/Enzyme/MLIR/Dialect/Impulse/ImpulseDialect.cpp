#include "Dialect/Dialect.h"
#include "Dialect/Impulse/Impulse.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectImplementation.h"
#include "llvm/ADT/TypeSwitch.h"

using namespace mlir;
using namespace mlir::impulse;

#include "Dialect/Impulse/ImpulseEnums.cpp.inc"
#include "Dialect/Impulse/ImpulseOpsDialect.cpp.inc"

/// Symbol name only, so the operand list's `(` is not parsed as an attribute.
static ParseResult parseOptionalCallee(OpAsmParser &parser,
                                       FlatSymbolRefAttr &fn) {
  StringAttr name;
  if (succeeded(parser.parseOptionalSymbolName(name)))
    fn = FlatSymbolRefAttr::get(name);
  return success();
}

/// Prints `fn`, if set, as parseOptionalCallee reads it.
static void printOptionalCallee(OpAsmPrinter &printer, Operation *,
                                FlatSymbolRefAttr fn) {
  if (!fn)
    return;
  printer << ' ';
  printer.printAttributeWithoutType(fn);
}

#define GET_OP_CLASSES
#include "Dialect/Impulse/ImpulseOps.cpp.inc"

/// Parses `(, lower = x)? (, upper = y)? (, event_size = k)?`, the parts of a
/// SupportAttr after its kind.
static ParseResult parseSupportParams(AsmParser &parser, FloatAttr &lower,
                                      FloatAttr &upper,
                                      IntegerAttr &eventSize) {
  bool more = succeeded(parser.parseOptionalComma());
  if (more && succeeded(parser.parseOptionalKeyword("lower"))) {
    if (parser.parseEqual() || parser.parseCustomAttributeWithFallback(lower))
      return failure();
    more = succeeded(parser.parseOptionalComma());
  }
  if (more && succeeded(parser.parseOptionalKeyword("upper"))) {
    if (parser.parseEqual() || parser.parseCustomAttributeWithFallback(upper))
      return failure();
    more = succeeded(parser.parseOptionalComma());
  }
  if (!more)
    return success();
  return failure(parser.parseKeyword("event_size") || parser.parseEqual() ||
                 parser.parseCustomAttributeWithFallback(eventSize));
}

/// Prints what parseSupportParams reads.
static void printSupportParams(AsmPrinter &printer, FloatAttr lower,
                               FloatAttr upper, IntegerAttr eventSize) {
  if (lower) {
    printer << ", lower = ";
    printer.printStrippedAttrOrType(lower);
  }
  if (upper) {
    printer << ", upper = ";
    printer.printStrippedAttrOrType(upper);
  }
  if (eventSize) {
    printer << ", event_size = ";
    printer.printStrippedAttrOrType(eventSize);
  }
}

#define GET_ATTRDEF_CLASSES
#include "Dialect/Impulse/ImpulseAttributes.cpp.inc"

void mlir::impulse::ImpulseDialect::initialize() {
  addOperations<
#define GET_OP_LIST
#include "Dialect/Impulse/ImpulseOps.cpp.inc"
      >();
  addAttributes<
#define GET_ATTRDEF_LIST
#include "Dialect/Impulse/ImpulseAttributes.cpp.inc"
      >();
}

//===----------------------------------------------------------------------===//
// SupportAttr
//===----------------------------------------------------------------------===//

int64_t SupportAttr::getUnconstrainedSize(int64_t constrainedSize) const {
  if (getKind() != SupportKind::SIMPLEX)
    return constrainedSize;
  int64_t eventSize = getEventSize().getInt();
  return constrainedSize / eventSize * (eventSize - 1);
}
