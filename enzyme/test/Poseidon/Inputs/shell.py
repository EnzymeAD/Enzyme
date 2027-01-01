"""What the tests take from a POSIX shell that lit's internal shell lacks.

  shell.py status CMD [ARG...]
    (CMD 2>&1; echo "exit status $?"): CMD's output, its stderr included, then
    its exit status, 128 + N for a CMD that signal N ends.
  shell.py together ERR CMD [ARG...] [-- ERR CMD [ARG...]]...
    CMD 2> ERR & ...; wait: the commands at the same time, each with its
    stderr in its file ERR; fails unless every one succeeds.
"""
import subprocess
import sys


def status(argv):
    code = subprocess.call(argv, stderr=subprocess.STDOUT)
    print("exit status %d" % (128 - code if code < 0 else code))


def together(argv):
    jobs = []
    while argv:
        cmd = argv[:argv.index("--")] if "--" in argv else argv
        argv = argv[len(cmd) + 1:]
        jobs.append(subprocess.Popen(cmd[1:], stderr=open(cmd[0], "w")))
    sys.exit(max(job.wait() != 0 for job in jobs))


{"status": status, "together": together}[sys.argv[1]](sys.argv[2:])
