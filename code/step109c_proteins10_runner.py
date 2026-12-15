# Runs the PROTEINS 10-seed timing jobs.

import glob
import os
import shutil
import subprocess
import time
H = os.environ['PHC_ROOT']
RE = os.path.join(H, 'experiments')
LOGD = os.path.join(RE, 'cost_proteins10_runner')
PY = 'python3'
OUT = {'PROTEINS': os.path.join(RE, 'cost_proteins_10')}
SEEDS = {'PROTEINS': [42, 123, 2024, 7, 999, 11, 13, 17, 19, 3407]}
POSTHOC = 'saliency,ig,gnnexp,pg,idea,gsiq,sgx'

def log(msg):
    with open(os.path.join(LOGD, 'runner.log'), 'a') as fh:
        fh.write('%s  %s\n' % (time.strftime('%F %T'), msg))

def load1():
    return os.getloadavg()[0]

def job_cmd(ds, s):
    o = OUT[ds]
    parts = []
    for (m, meth) in (('PHC-BCOS', 'ours,ours_frozen'), ('BCOS', 'ours,ours_frozen'), ('Baseline', POSTHOC)):
        parts.append('%s -u step109_time_p10.py --dataset %s --model %s --seed %d --methods %s --timing-only --out %s' % (PY, ds, m, s, meth, o))
    return ' && '.join(parts)

def outputs(ds, s):
    return [os.path.join(OUT[ds], 'time_%s_seed%d_%s.csv' % (ds, s, m)) for m in ('PHC-BCOS', 'BCOS', 'Baseline')]

# Block until the 1-min load has stayed below 30 for 15 continuous minutes (no deadline).
def wait_low(reason):
    log('waiting for load < 30 for 15 min (%s); load now %.1f' % (reason, load1()))
    below_since = None
    while True:
        now = time.time()
        if load1() < 30:
            below_since = below_since or now
            if now - below_since >= 15 * 60:
                return
        else:
            below_since = None
        time.sleep(30)

# Command-line entry point.
def main():
    import signal
    os.makedirs(LOGD, exist_ok=True)
    for o in OUT.values():
        os.makedirs(o, exist_ok=True)
    jobs = [('PROTEINS', s) for s in SEEDS['PROTEINS']]
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--slots', type=int, default=9)
    slots = ap.parse_args().slots
    log('runner started; %d jobs (one per dataset x seed); at most %d jobs x 2 threads' % (len(jobs), slots))
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', PYTHONDONTWRITEBYTECODE='1')
    (pending, running, tries, done, failed) = (list(jobs), {}, {}, [], [])
    dep = os.path.join(RE, 'frozen_tables3to6', 'logs', 'ALL_DONE')
    if not os.path.isfile(dep):
        log('waiting for the Tables III-VI CPU recompute to finish (%s)' % dep)
        while not os.path.isfile(dep):
            time.sleep(120)
    wait_low('first start')
    log('START (load %.1f)' % load1())
    open(os.path.join(LOGD, 'STARTED'), 'w').write(time.strftime('%F %T') + '\n')
    while pending or running:
        while pending and len(running) < slots:
            (ds, s) = pending.pop(0)
            tries[ds, s] = tries.get((ds, s), 0) + 1
            lf = open(os.path.join(LOGD, '%s_seed%d_try%d.log' % (ds, s, tries[ds, s])), 'w')
            p = subprocess.Popen(['bash', '-c', job_cmd(ds, s)], cwd=H, env=env, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
            running[ds, s] = (p, lf)
            log('launch %s seed %d (try %d), load %.1f' % (ds, s, tries[ds, s], load1()))
        time.sleep(30)
        if running and load1() > 30:
            l = load1()
            for (k, (p, lf)) in list(running.items()):
                try:
                    os.killpg(p.pid, signal.SIGTERM)
                except Exception:
                    pass
                p.wait()
                lf.close()
                d = os.path.join(OUT[k[0]], 'discarded_load_%s_seed%d_%s' % (k[0], k[1], time.strftime('%Y%m%d_%H%M%S')))
                os.makedirs(d, exist_ok=True)
                for f in outputs(*k):
                    if os.path.isfile(f):
                        shutil.move(f, d)
                pending.insert(0, k)
                tries[k] -= 1
                log('PAUSE: load %.1f > 30 -> %s seed %d stopped, timings discarded (%s)' % (l, k[0], k[1], os.path.basename(d)))
            running = {}
            wait_low('after pause')
            log('RESUME (load %.1f)' % load1())
            continue
        for (k, (p, lf)) in list(running.items()):
            if p.poll() is None:
                continue
            lf.close()
            del running[k]
            ok = p.returncode == 0 and all((os.path.isfile(f) for f in outputs(*k)))
            if ok:
                done.append(k)
                log('done %s seed %d (rc 0)' % k)
                continue
            bad = os.path.join(OUT[k[0]], 'failed_run_%s_seed%d_%s' % (k[0], k[1], time.strftime('%Y%m%d_%H%M%S')))
            os.makedirs(bad, exist_ok=True)
            for f in outputs(*k):
                if os.path.isfile(f):
                    shutil.move(f, bad)
            log('FAILED %s seed %d (rc %s); its CSVs moved to %s' % (k[0], k[1], p.returncode, os.path.basename(bad)))
            if tries[k] < 2:
                pending.append(k)
            else:
                failed.append(k)
    log('all jobs finished: %d done, %d failed %s' % (len(done), len(failed), failed))
    for (ds, pack) in (('PROTEINS', 'cost_proteins_10'),):
        r = subprocess.run([PY, '-u', 'step102b_cost_tables.py', '--dataset', ds, '--out', 'cost_proteins_10', '--seeds', '10', '--fid-dirs', 'proteins_seeds10/cost_fid'] + (['--allow-partial'] if failed else []), cwd=H, capture_output=True, text=True)
        open(os.path.join(OUT[ds], 'tables_log.txt'), 'w').write(r.stdout + '\n' + r.stderr)
        log('tables %s: rc %d' % (ds, r.returncode))
        files = [os.path.relpath(f, H) for f in glob.glob(os.path.join(OUT[ds], '*')) if not os.path.basename(f).startswith('smoke')]
        subprocess.run(['tar', 'czf', os.path.join(os.environ['PHC_ROOT'], 'outputs', '%s.tgz' % pack)] + files + [os.path.relpath(LOGD, H), 'step109_time_p10.py', 'step102b_cost_tables.py', 'step109c_proteins10_runner.py', 'proteins10_paths.py', 'experiments/proteins_seeds10'], cwd=H)
        tg = os.path.join(os.environ['PHC_ROOT'], 'outputs', '%s.tgz' % pack)
        if os.path.getsize(tg) > 30 * 2 ** 20:
            subprocess.run(['split', '-b', '29m', '-d', tg, tg + '.part'], check=True)
            log('packed ~/%s.tgz (%.1f MB) and split into 29 MB parts (%s.part*)' % (pack, os.path.getsize(tg) / 2 ** 20, tg))
        else:
            log('packed ~/%s.tgz (%.1f MB)' % (pack, os.path.getsize(tg) / 2 ** 20))
    open(os.path.join(LOGD, 'ALL_DONE'), 'w').write(time.strftime('%F %T') + '\n')
if __name__ == '__main__':
    main()
