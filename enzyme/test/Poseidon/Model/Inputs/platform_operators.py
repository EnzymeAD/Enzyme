"""platform_operators.py <platform.rkt>: a module whose !poseidon.test.fpcore
applies every operator the Herbie platform declares to values of its operand
types."""
import re
import sys

VALUES = {"binary32": "#s(literal 1/2 binary32)",
          "binary64": "#s(literal 1/2 binary64)", "bool": "(TRUE)"}

# An operator's name and operand types, from (define-operation (<name> <args>)
# <result> or, for each [<name> ...] line, (define-operations (<args>) <result>.
exprs = []
args = result = None
for line in open(sys.argv[1]):
    name = None
    if one := re.match(r"\(define-operation \((\S+)(.*)\) <(\w+)>", line):
        name, args, result = one.groups()
    elif many := re.match(r"\(define-operations \((.*?)\) <(\w+)>", line):
        args, result = many.groups()
    elif row := re.match(r"  \[(\S+)", line):
        name = row.group(1)
    if name:
        operands = [VALUES[t] for t in re.findall(r"<(\w+)>", args)]
        expr = "(%s)" % " ".join([name] + operands)
        if result == "bool":
            expr = "(if %s %s (PI.f64))" % (expr, VALUES["binary64"])
        exprs.append(expr)

print("!poseidon.test.fpcore = !{%s}" %
      ", ".join("!%d" % i for i in range(len(exprs))))
for i, expr in enumerate(exprs):
    print('!%d = !{!"%s"}' % (i, expr))
