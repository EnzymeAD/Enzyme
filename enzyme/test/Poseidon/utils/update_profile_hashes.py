#!/usr/bin/env python3
"""Rewrite the CanonicalHash of the checked-in profile fixtures after a change
to the canonical form (an LLVM update, a change to Sites/Canonicalize.cpp).

Gives every fixture, and every hash a test writes into a copy of one, a hash
of its own, runs the suite of a build, and replaces each by the one the
"recorded against a different canonical form" failures report for it, until a
run reports no new one; then lists the tests that still fail. The hashes the
tests check, and those of the tests that need a device, which do not run,
follow the fixture that carried them. Only the hash is rewritten: a form change
that renumbers slots leaves a failing test, whose fixture has to be recorded
again from its program.
No fixture carries the hash that Integration/Sites/deferred_jvp_call_site.cu checks:
update it by hand.

  update_profile_hashes.py --build <build dir> [test path ...]

The build needs clang. Test paths are relative to test/Poseidon (default: all).
"""
import argparse
import os
import re
import subprocess
import sys

MISMATCH = re.compile(
    r"was recorded against a different canonical form "
    r"\(profile CanonicalHash ([0-9a-f]{16}), this compile ([0-9a-f]{16})\)")
RECORDED = re.compile(
    r"(^CanonicalHash = |CanonicalHash = \.\*/CanonicalHash = |"
    r"^CANONICAL_HASH = \")([0-9a-f]{16})(?=$|/|\")", re.M)
TEST_SUFFIXES = (".ll", ".c", ".cpp", ".cu", ".hip", ".py")


def files(root, pred):
    for dirpath, _, names in os.walk(root):
        for name in names:
            if pred(name):
                yield os.path.join(dirpath, name)


def separate(test_root):
    """Replace every recorded hash by one of its own; returns the hash each
    stands for and whether a fixture carries it. A test that checks the refusal
    of a hash keeps it."""
    recorded = {}

    def own(match):
        name = "%016x" % ((0xf1c << 52) + len(recorded))
        recorded[name] = (match.group(2), path.endswith(".fpprofile"))
        return match.group(1) + name

    for path in sorted(files(test_root, lambda n: n.endswith(
            TEST_SUFFIXES + (".fpprofile",)))):
        text = open(path).read()
        if "different canonical form" in text:
            continue
        new = RECORDED.sub(own, text)
        if new != text:
            open(path, "w").write(new)
    return recorded


def run_lit(lit, build_root, tests):
    # lit cuts what a command prints at 10 KB by default.
    cmd = [sys.executable, lit, "-v", "-D", "output_limit=%d" % (1 << 30)]
    cmd += [os.path.join(build_root, t) for t in tests] or [build_root]
    # A test that pipes a compile's errors into FileCheck reports them only in
    # FileCheck's input dump, which FileCheck otherwise leaves out when its
    # checks pass and the compile's exit status fails the test.
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", HIP_VISIBLE_DEVICES="",
               FILECHECK_OPTS="-dump-input=always")
    out = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, env=env).stdout
    failing = re.findall(r"^FAIL: Enzyme :: Poseidon/(\S+)", out, re.M)
    # A test that sends a compile's errors to a file of its own leaves them in
    # its temporary files, which lit keeps after a failure.
    for test in failing:
        output = os.path.join(build_root, os.path.dirname(test), "Output")
        stem = os.path.basename(test) + ".tmp"
        if not os.path.isdir(output):
            continue
        for name in os.listdir(output):
            if not name.startswith(stem):
                continue
            path = os.path.join(output, name)
            paths = [path]
            if os.path.isdir(path):
                paths = files(path, lambda n: True)
            for p in paths:
                with open(p, errors="replace") as f:
                    out += f.read()
    return out, failing


def rewrite(test_root, renames):
    for path in files(test_root, lambda n: n.endswith(TEST_SUFFIXES +
                                                      (".fpprofile",))):
        text = open(path).read()
        new = text
        for old, fresh in renames.items():
            new = new.replace(old, fresh)
        if new != text:
            open(path, "w").write(new)


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--build", required=True,
                    help="the build directory the suite runs from")
    ap.add_argument("--lit", default=None,
                    help="llvm-lit (default: the one the build's CMake "
                         "cache names)")
    ap.add_argument("tests", nargs="*")
    args = ap.parse_args()

    test_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    build_root = os.path.join(args.build, "test", "Poseidon")
    lit = args.lit
    if not lit:
        for line in open(os.path.join(args.build, "CMakeCache.txt")):
            if line.startswith("LLVM_EXTERNAL_LIT:"):
                lit = line.split("=", 1)[1].strip()
    if not lit:
        sys.exit("give --lit: the build's CMake cache names no llvm-lit")

    subprocess.run(["cmake", "--build", args.build, "--target",
                    "poseidon-test-deps"], check=True)
    tests = args.tests
    recorded = separate(test_root)
    fresh = {}
    try:
        while True:
            out, failing = run_lit(lit, build_root, tests)
            renames = {}
            for old, new in set(MISMATCH.findall(out)):
                if old in fresh.values():
                    print("one copy of a fixture is read by sites of two "
                          "forms, %s and %s" % (old, new))
                elif old in recorded and old not in fresh:
                    renames[old] = new
            if not renames:
                break
            fresh.update(renames)
            rewrite(test_root, renames)
            tests = failing
    finally:
        rewrite(test_root, {name: old for name, (old, _) in recorded.items()
                            if name not in fresh})
    # What else names an old hash means a fixture's, or a copy's if no fixture
    # carried it.
    for old in {old for old, _ in recorded.values()}:
        found = [{fresh[n] for n, (o, fixture) in recorded.items()
                  if n in fresh and o == old and fixture == want}
                 for want in (True, False)]
        news = found[0] or found[1]
        if len(news) == 1:
            rewrite(test_root, {old: news.pop()})
        elif news:
            for path in files(test_root, lambda n: True):
                if old in open(path, errors="replace").read():
                    print("%s names %s, which became %s" % (
                        os.path.relpath(path, test_root), old,
                        " and ".join(sorted(news))))
    if failing:
        print("still failing:")
        for t in failing:
            print("  " + t)
    return 1 if failing else 0


if __name__ == "__main__":
    sys.exit(main())
