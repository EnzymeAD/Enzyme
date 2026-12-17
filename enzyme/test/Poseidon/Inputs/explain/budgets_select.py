"""budgets_select.py BUDGETS CMD [ARG...]: each budget of the comma-separated
list in BUDGETS (poseidon-explain --format budgets) selects its frontier point:
CMD -poseidon-cost-budget=<b> succeeds and reports the budget it used as
<b>. Exits 1 at the first budget that does not."""

import subprocess
import sys

for b in open(sys.argv[1]).read().split(","):
    b = b.strip()
    run = subprocess.run(sys.argv[2:] + ["-poseidon-cost-budget=" + b],
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         universal_newlines=True)
    used = "[poseidon] Computation cost budget used: %e" % float(b)
    if run.returncode or used not in run.stdout.splitlines():
        sys.exit("budget %s does not select its point" % b)
