import json, subprocess, sys, time
from pathlib import Path
cfg = json.loads(Path(sys.argv[1]).read_text())
out_dir = Path(cfg['out_dir'])
state_path = out_dir / 'runner.state.json'
cmd = [
    sys.executable, '-u', '/content/workplace/a-Diffmax/icml_colab/remote_runner.py',
    '--batch_file', cfg['batch_file'],
    '--out_dir', cfg['out_dir'],
    '--start_k', cfg['start_k'],
    '--max_k', cfg['max_k'],
    '--fixed_k', cfg['fixed_k'],
    '--ramp_probe_sec', cfg['ramp_probe_sec'],
    '--cu_rate_per_hr', cfg['cu_rate_per_hr'],
]
t0 = time.time()
with (out_dir / 'runner.log').open('a') as lf:
    p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)
    (out_dir / 'runner.pid').write_text(str(p.pid))
    st = {
        'status': 'RUNNING',
        'pid': p.pid,
        'batch_file': cfg['batch_file'],
        'started_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(t0)),
        'started_epoch': round(t0, 2),
    }
    state_path.with_suffix('.tmp').write_text(json.dumps(st, indent=2))
    state_path.with_suffix('.tmp').replace(state_path)
    rc = p.wait()
t1 = time.time()
(out_dir / 'runner.exitcode').write_text(str(rc))
st_done = {
    'status': 'DONE' if rc == 0 else 'FAILED',
    'pid': p.pid,
    'exitcode': rc,
    'batch_file': cfg['batch_file'],
    'started_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(t0)),
    'finished_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(t1)),
    'wall_sec': round(t1 - t0, 1),
}
state_path.with_suffix('.tmp').write_text(json.dumps(st_done, indent=2))
state_path.with_suffix('.tmp').replace(state_path)
