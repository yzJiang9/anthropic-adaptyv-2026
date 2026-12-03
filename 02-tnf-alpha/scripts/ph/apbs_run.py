"""Run APBS from the cluster module tree (small, single process).

The module APBS/3.4.1.Linux needs GLIBC>=2.30 but this node has glibc 2.28 (binary does not start: verified, see report).
The module APBS/1.4.2.1-1-linux64 starts only after providing a libreadline.so.6 soname: we put a symlink
libreadline.so.6 -> /usr/lib64/libreadline.so.7 into targets/ph/electrostatics/apbs_shim and prepend it to LD_LIBRARY_PATH for
the APBS child process only (nothing is installed system-wide).  Because this is a soname workaround, every use is accompanied by an
analytic benchmark (scripts/ph/s08a_apbs_benchmark.py).
"""
import os
import subprocess
import time

APBS_ROOT = "/vast/palmer/apps/avx2/software/APBS/1.4.2.1-1-linux64"
SHIM = "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha/targets/ph/electrostatics/apbs_shim"


def apbs_env():
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = f"{APBS_ROOT}/lib:{SHIM}:" + env.get("LD_LIBRARY_PATH", "")
    env["OMP_NUM_THREADS"] = "1"
    return env


def run_apbs(inp, cwd, log):
    t0 = time.time()
    with open(log, "w") as fh:
        p = subprocess.run(["nice", "-n", "10", f"{APBS_ROOT}/bin/apbs", inp], cwd=cwd, env=apbs_env(), stdout=fh, stderr=subprocess.STDOUT)
    return p.returncode, time.time() - t0


def apbs_version():
    p = subprocess.run([f"{APBS_ROOT}/bin/apbs", "--version"], env=apbs_env(), capture_output=True, text=True)
    return (p.stdout + p.stderr).strip().split("\n")[0]
