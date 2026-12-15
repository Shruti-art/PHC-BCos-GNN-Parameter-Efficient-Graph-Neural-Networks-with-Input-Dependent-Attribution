# Runs a job list (lines "name|command" or "name|memory_MB|command") from the repository root.
# Jobs already finished (outputs/logs/<list>/<name>.exit holds 0) are skipped; GPU jobs are spread over the given GPUs.
import argparse, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor


# Reads the job list and returns (name, command) pairs.
def read_jobs(path):
    jobs = []
    for line in open(path):
        line = line.strip()
        if line and "|" in line:
            p = line.split("|")
            jobs.append((p[0], p[-1]))
    return jobs


# Runs one job, writes its log and exit code.
def run(job, logdir, gpu):
    name, cmd = job
    ex = os.path.join(logdir, name + ".exit")
    if os.path.isfile(ex) and open(ex).read().strip() == "0":
        return 0
    env = dict(os.environ)
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    with open(os.path.join(logdir, name + ".log"), "w") as log:
        rc = subprocess.call(cmd, shell=True, cwd=os.environ["PHC_ROOT"], env=env, stdout=log, stderr=subprocess.STDOUT)
    open(ex, "w").write(str(rc))
    print("%s  %-45s exit %d" % (time.strftime("%H:%M:%S"), name, rc), flush=True)
    return rc


ap = argparse.ArgumentParser()
ap.add_argument("joblist")
ap.add_argument("--jobs", type=int, default=1, help="jobs run at the same time")
ap.add_argument("--gpus", default="0", help="GPU ids, e.g. '0 1 2 3'")
a = ap.parse_args()
gpus = a.gpus.split()
logdir = os.path.join(os.environ["PHC_ROOT"], "outputs", "logs", os.path.splitext(os.path.basename(a.joblist))[0])
os.makedirs(logdir, exist_ok=True)
jobs = read_jobs(a.joblist)
with ThreadPoolExecutor(a.jobs) as pool:
    rcs = list(pool.map(lambda ij: run(ij[1], logdir, gpus[ij[0] % len(gpus)] if "cuda" in ij[1][1] else None), enumerate(jobs)))
bad = sum(1 for r in rcs if r != 0)
print("%s: %d jobs, %d failed (logs in %s)" % (os.path.basename(a.joblist), len(jobs), bad, logdir))
sys.exit(1 if bad else 0)
