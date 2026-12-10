'''Run the lexicon validation rerun: a CPU driver and GPU workers sharing a
run folder on /vol (see docs/PLAN_rerun_pipeline.md).

    python -m lexicon_validation.run_pipeline init RUN_DIR --store PATH
    python -m lexicon_validation.run_pipeline drive RUN_DIR
    python -m lexicon_validation.run_pipeline gpu RUN_DIR      # per GPU
    python -m lexicon_validation.run_pipeline status RUN_DIR
    python -m lexicon_validation.run_pipeline reset RUN_DIR    # after a stop

The run folder holds control state only: run.json, status/, logs/,
queue/, held/, dispatch/ and the files stop and gpu_done. Results go to
the workspace in its normal layout.
'''

import argparse
from importlib import import_module, metadata
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time
import traceback

DEFAULTS = dict(poll_seconds=30, heartbeat_seconds=60, stale_seconds=600,
    worker_poll_seconds=60, max_one_thread=16, max_heavy=2, budget_gb=350,
    commit_margin_gb=0)
RESERVE_GB = dict(one_thread=8, light=8, heavy=60, joint=40)
THREADS = dict(one_thread=1, light=4, heavy=8, joint=8, exclusive=1, gpu=4)
PACKAGES = ('phraser', 'echoframe', 'dutch-text-clean', 'syllabifier',
    'to-vector', 'speech-vector-search', 'torch', 'transformers')
DEFAULT_STEPS = 'lexicon_validation.pipeline_steps:build_steps'
FOLDERS = ('status', 'logs', 'queue', 'held', 'dispatch')


# run folder

def init(run_dir, store, workspace=None, steps=DEFAULT_STEPS, **settings):
    '''Create the run folder and run.json for one store release.
    run_dir:    new run folder
    store:      store release directory (with a sibling .manifest.json)
    workspace:  validation workspace; default lv_locations.workspace
    steps:      module:function returning the steps, e.g.
                lexicon_validation.checkpoints.steps:build_steps
    settings:   overrides of DEFAULTS
    '''
    run_dir, store = Path(run_dir), Path(store).resolve()
    if run_dir.exists(): raise FileExistsError(run_dir)
    if workspace is None:
        from . import lv_locations
        workspace = lv_locations.workspace
    config = dict(DEFAULTS, **settings, store=str(store),
        workspace=str(Path(workspace).resolve()), steps=steps,
        versions=_versions(), fiemrok_commit=_git_commit())
    config.update(_store_identity(store))
    for name in FOLDERS: (run_dir / name).mkdir(parents=True)
    _write_json(run_dir / 'run.json', config)
    return config


def _store_identity(store):
    '''Release and sha256 of a store: checked against its manifest when it
    has one (a release), otherwise computed (a subset store).'''
    from .pipeline_steps import sha256_file
    data = store / 'data.mdb'
    if not data.exists(): return dict(release=None, sha256=None)
    digest = sha256_file(data)
    manifest = store.with_name(store.name + '.manifest.json')
    if not manifest.exists(): return dict(release=None, sha256=digest)
    info = json.loads(manifest.read_text())
    if digest != info['data_file']['sha256']:
        raise ValueError(f'{store} sha256 {digest} differs from manifest')
    return dict(release=info['release'], sha256=digest)


def load_config(run_dir):
    return json.loads((Path(run_dir) / 'run.json').read_text())


def load_steps(config):
    module, function = config['steps'].split(':')
    return getattr(import_module(module), function)()


def _versions():
    versions = {}
    for name in PACKAGES:
        try: versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError: versions[name] = None
    return versions


def _git_commit():
    repo = Path(__file__).resolve().parents[1]
    result = subprocess.run(['git', '-C', str(repo), 'rev-parse', 'HEAD'],
        capture_output=True, text=True)
    return result.stdout.strip() or None


def _write_json(path, content):
    '''Write JSON atomically: temporary file, then rename.'''
    temporary = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(content, indent=1))
    temporary.replace(path)


def _name(step_id):
    return step_id.replace(':', '.')


def status_path(run_dir, step_id):
    return Path(run_dir) / 'status' / f'{_name(step_id)}.json'


def read_status(run_dir, step_id):
    path = status_path(run_dir, step_id)
    if not path.exists(): return None
    return json.loads(path.read_text())


def write_status(run_dir, step_id, phase, **details):
    content = dict(phase=phase, step=step_id, host=socket.gethostname(),
        time=time.time(), **details)
    _write_json(status_path(run_dir, step_id), content)
    return content


def phase(run_dir, step_id):
    status = read_status(run_dir, step_id)
    return None if status is None else status['phase']


def log_path(run_dir, step_id):
    return Path(run_dir) / 'logs' / f'{_name(step_id)}.log'


# running one step (in its own process)

def run_step(run_dir, step_id):
    '''Clean an incomplete step's outputs, run it and check its outputs.
    Called in a child process; the parent records the status from the
    exit code.
    '''
    config = load_config(run_dir)
    step = load_steps(config)[step_id]
    workspace = Path(config['workspace'])
    started = time.time()
    print(f'step {step_id} on {socket.gethostname()}', flush=True)
    remove_outputs(step, workspace, config)
    step.run(workspace, config)
    step.check(workspace, config)
    print(f'step {step_id} complete in {time.time() - started:.0f}s; '
        f'peak resident memory {_peak_memory()}', flush=True)


def _peak_memory():
    path = Path('/proc/self/status')
    if not path.exists(): return 'unknown'
    for line in path.read_text().splitlines():
        if line.startswith('VmHWM'): return line.split(':')[1].strip()
    return 'unknown'


def _kept(step, workspace):
    kept = set()
    for function in step.keep: kept.update(map(Path, function(workspace)))
    return kept


def remove_outputs(step, workspace, config):
    '''Delete a step's outputs and their temporary files, never kept ones.'''
    kept = _kept(step, workspace)
    for path in map(Path, step.outputs(workspace, config)):
        if path in kept: continue
        if path.is_dir(): shutil.rmtree(path)
        elif path.exists(): path.unlink()
        for temporary in temporary_files(path):
            if temporary not in kept: _remove(temporary)


def temporary_files(path):
    '''Temporary files the writers leave next to a final path.'''
    if not path.parent.is_dir(): return []
    found = set(path.parent.glob(f'.{path.stem}*'))
    found.update(path.parent.glob(f'.{path.name}*'))
    found.update(path.parent.glob(f'{path.stem}.tmp*'))
    return sorted(found)


def _remove(path):
    if path.is_dir(): shutil.rmtree(path)
    elif path.exists(): path.unlink()


def _child_command(run_dir, step_id):
    return [sys.executable, '-u', '-m', 'lexicon_validation.run_pipeline',
        'step', str(run_dir), step_id]


def _child_env(resource):
    env = dict(os.environ)
    threads = str(THREADS[resource])
    for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
        'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        env[name] = threads
    repo = str(Path(__file__).resolve().parents[1])
    env['PYTHONPATH'] = os.pathsep.join(filter(None,
        [repo, env.get('PYTHONPATH')]))
    return env


def start_child(run_dir, step):
    log = log_path(run_dir, step.id).open('a')
    process = subprocess.Popen(_child_command(run_dir, step.id),
        stdout=log, stderr=subprocess.STDOUT, env=_child_env(step.resource),
        cwd=str(Path(__file__).resolve().parents[1]))
    log.close()
    return process


# driver

class Driver:
    '''Walks the step graph; runs CPU steps; publishes GPU jobs.'''

    def __init__(self, run_dir):
        self.run_dir = Path(run_dir)
        self.config = load_config(run_dir)
        self.steps = load_steps(self.config)
        self.running = {}
        self.first_seen = {}

    def drive(self):
        '''Run until every step is complete (0) or a step failed (1).'''
        self._refuse_stale_state()
        while True:
            self._reap()
            self._watch_gpu()
            failed = self._failed()
            if failed: return self._stop(failed)
            if all(self._phase(s) == 'complete' for s in self.steps):
                print('all steps complete', flush=True)
                return 0
            self._publish_gpu_jobs()
            self._start_cpu_steps()
            time.sleep(self.config['poll_seconds'])

    def _phase(self, step_id):
        return phase(self.run_dir, step_id)

    def _refuse_stale_state(self):
        stale = [s for s in self.steps
            if self._phase(s) in ('running', 'failed')]
        if stale or (self.run_dir / 'stop').exists():
            message = f'run reset first: {len(stale)} running or failed '
            message += 'steps or a stop file from an earlier drive'
            raise RuntimeError(message)

    def _failed(self):
        return [s for s in self.steps if self._phase(s) == 'failed']

    def _ready(self, step):
        if self._phase(step.id) is not None: return False
        return all(self._phase(need) == 'complete' for need in step.needs)

    def _reap(self):
        for step_id, process in list(self.running.items()):
            code = process.poll()
            if code is None: continue
            del self.running[step_id]
            if code == 0: write_status(self.run_dir, step_id, 'complete')
            else: write_status(self.run_dir, step_id, 'failed', exit=code)

    def _watch_gpu(self):
        '''Fail GPU steps whose worker stopped sending heartbeats, and
        claims that never got a status.'''
        now, stale = time.time(), self.config['stale_seconds']
        for step in self.steps.values():
            if not step.gpu: continue
            status = read_status(self.run_dir, step.id)
            if status and status['phase'] == 'running':
                if now - status.get('heartbeat', status['time']) > stale:
                    write_status(self.run_dir, step.id, 'failed',
                        reason='worker heartbeat stopped')
        for claim in (self.run_dir / 'queue').glob('*.claimed.*'):
            step_id = claim.name.split('.claimed.')[0].replace('.', ':')
            if self._phase(step_id) is not None: continue
            first = self.first_seen.setdefault(claim.name, now)
            if now - first > stale:
                write_status(self.run_dir, step_id, 'failed',
                    reason='claimed but never started')

    def _publish_gpu_jobs(self):
        for step in self.steps.values():
            if not step.gpu or not self._ready(step): continue
            record = self.run_dir / 'dispatch' / _name(step.id)
            if record.exists(): continue
            record.write_text(f'{time.time()}\n')
            publish(self.run_dir, step.id)
        gpu = [s for s in self.steps.values() if s.gpu]
        if all(self._phase(s.id) == 'complete' for s in gpu):
            (self.run_dir / 'gpu_done').touch()

    def _start_cpu_steps(self):
        for step in self.steps.values():
            if step.gpu or not self._ready(step): continue
            if not self._admit(step): continue
            write_status(self.run_dir, step.id, 'running')
            self.running[step.id] = start_child(self.run_dir, step)
            print(f'started {step.id}', flush=True)

    def _admit(self, step):
        '''Concurrency and memory rules for starting one CPU step.'''
        resources = [self.steps[s].resource for s in self.running]
        if 'exclusive' in resources: return False
        if step.resource == 'exclusive': return not resources
        if step.resource == 'one_thread':
            if resources.count('one_thread') >= self.config['max_one_thread']:
                return False
        heavy = sum(r in ('heavy', 'joint') for r in resources)
        if step.resource in ('heavy', 'joint'):
            if heavy >= self.config['max_heavy']: return False
        reserved = sum(RESERVE_GB[r] for r in resources)
        new = RESERVE_GB[step.resource]
        if reserved + new > self.config['budget_gb']: return False
        return commit_headroom_gb() is None or (commit_headroom_gb()
            - self.config['commit_margin_gb'] > reserved + new)

    def _stop(self, failed):
        stop_queue(self.run_dir)
        print(f'stopping: {", ".join(failed)} failed; waiting for '
            f'{len(self.running)} running CPU steps', flush=True)
        while self.running:
            self._reap()
            time.sleep(1)
        for step_id in failed:
            print(f'  {step_id}: log {log_path(self.run_dir, step_id)}')
        return 1


def commit_headroom_gb():
    '''CommitLimit minus Committed_AS in GB; None without /proc/meminfo.'''
    path = Path('/proc/meminfo')
    if not path.exists(): return None
    values = {}
    for line in path.read_text().splitlines():
        name, value = line.split(':', 1)
        values[name] = int(value.split()[0])
    return (values['CommitLimit'] - values['Committed_AS']) / 1024 ** 2


def publish(run_dir, step_id):
    '''Write a job file atomically into the queue.'''
    queue = Path(run_dir) / 'queue'
    temporary = queue / f'{_name(step_id)}.tmp'
    temporary.write_text(step_id + '\n')
    temporary.replace(queue / f'{_name(step_id)}.job')


def stop_queue(run_dir):
    '''Move queued jobs out of reach, then write stop.'''
    run_dir = Path(run_dir)
    for job in (run_dir / 'queue').glob('*.job'):
        try: job.replace(run_dir / 'held' / job.name)
        except FileNotFoundError: pass
    (run_dir / 'stop').touch()


# GPU worker

def gpu_worker(run_dir):
    '''Claim and run GPU jobs until the queue is done or stopped.'''
    run_dir = Path(run_dir)
    config = load_config(run_dir)
    steps = load_steps(config)
    owner = f'{socket.gethostname()}.{os.environ.get("CUDA_VISIBLE_DEVICES", "")}'
    owner += f'.{os.getpid()}'
    while True:
        if (run_dir / 'stop').exists(): return 0
        claimed = claim_job(run_dir, owner)
        if claimed is None:
            if (run_dir / 'gpu_done').exists(): return 0
            time.sleep(config['worker_poll_seconds'])
            continue
        if not run_gpu_job(run_dir, steps[claimed], config): return 1


def claim_job(run_dir, owner):
    '''Claim the first queued job by rename; return its step id or None.'''
    queue = Path(run_dir) / 'queue'
    for job in sorted(queue.glob('*.job')):
        target = queue / f'{job.stem}.claimed.{owner}'
        try: job.rename(target)
        except OSError: pass
        if target.exists(): return target.name.split('.claimed.')[0] \
            .replace('.', ':')
    return None


def run_gpu_job(run_dir, step, config):
    '''Run one GPU job in a child process with heartbeats.'''
    details = dict(gpu=os.environ.get('CUDA_VISIBLE_DEVICES'))
    write_status(run_dir, step.id, 'running', heartbeat=time.time(),
        **details)
    process = start_child(run_dir, step)
    while process.poll() is None:
        time.sleep(min(config['heartbeat_seconds'], 5))
        status = read_status(run_dir, step.id)
        if time.time() - status['heartbeat'] >= config['heartbeat_seconds']:
            write_status(run_dir, step.id, 'running', heartbeat=time.time(),
                pid=process.pid, **details)
    if process.returncode == 0:
        write_status(run_dir, step.id, 'complete', **details)
        return True
    write_status(run_dir, step.id, 'failed', exit=process.returncode,
        **details)
    return False


# reset and status

def reset(run_dir):
    '''Prepare a stopped run for a new drive. Run only when no driver or
    worker of this run is still running.'''
    run_dir = Path(run_dir)
    config = load_config(run_dir)
    steps = load_steps(config)
    queue = run_dir / 'queue'
    complete = {s for s in steps if phase(run_dir, s) == 'complete'}
    for job in (run_dir / 'held').glob('*.job'): job.replace(queue / job.name)
    for claim in queue.glob('*.claimed.*'):
        step_id = claim.name.split('.claimed.')[0].replace('.', ':')
        if step_id in complete: continue
        claim.replace(queue / f'{_name(step_id)}.job')
    for temporary in queue.glob('*.tmp'): temporary.unlink()
    for record in (run_dir / 'dispatch').iterdir():
        step_id = record.name.replace('.', ':')
        job = queue / f'{record.name}.job'
        if step_id not in complete and not job.exists():
            publish(run_dir, step_id)
    stamp = time.strftime('%Y%m%d_%H%M%S')
    workspace = Path(config['workspace'])
    for step_id, step in steps.items():
        if phase(run_dir, step_id) in ('running', 'failed'):
            status_path(run_dir, step_id).unlink()
            log = log_path(run_dir, step_id)
            if log.exists(): log.rename(log.with_name(f'{log.stem}.{stamp}.log'))
        if step_id not in complete: _remove_temporaries(step, workspace, config)
    for name in ('stop', 'gpu_done'):
        path = run_dir / name
        if path.exists(): path.unlink()


def _remove_temporaries(step, workspace, config):
    kept = _kept(step, workspace)
    for path in map(Path, step.outputs(workspace, config)):
        for temporary in temporary_files(path):
            if temporary not in kept: _remove(temporary)


def status_table(run_dir):
    run_dir = Path(run_dir)
    config = load_config(run_dir)
    lines = [f'run {run_dir} | release {config.get("release")} | '
        f'workspace {config["workspace"]}']
    counts = {}
    for step_id in load_steps(config):
        status = read_status(run_dir, step_id)
        current = status['phase'] if status else 'waiting'
        counts[current] = counts.get(current, 0) + 1
        if current in ('running', 'failed'):
            age = time.time() - status['time']
            lines.append(f'  {step_id:42s} {current:8s} {status["host"]} '
                f'gpu={status.get("gpu")} pid={status.get("pid")} '
                f'{age:.0f}s ago')
    claims = sorted(p.name for p in (run_dir / 'queue').glob('*.claimed.*'))
    lines.append('  ' + ', '.join(f'{k} {v}' for k, v in sorted(counts.items())))
    lines.append(f'  queued {len(list((run_dir / "queue").glob("*.job")))}, '
        f'held {len(list((run_dir / "held").glob("*.job")))}, '
        f'claims {len(claims)}, stop {(run_dir / "stop").exists()}')
    return '\n'.join(lines)


# command line

def main(argv=None):
    parser = argparse.ArgumentParser(prog='run_pipeline')
    parser.add_argument('command',
        choices=('init', 'drive', 'gpu', 'status', 'reset', 'step'))
    parser.add_argument('run_dir')
    parser.add_argument('step_id', nargs='?')
    parser.add_argument('--store')
    parser.add_argument('--workspace')
    parser.add_argument('--steps', default=DEFAULT_STEPS)
    arguments = parser.parse_args(argv)
    run_dir = arguments.run_dir
    if arguments.command == 'init':
        init(run_dir, arguments.store, arguments.workspace, arguments.steps)
        print(status_table(run_dir))
        return 0
    if arguments.command == 'drive': return Driver(run_dir).drive()
    if arguments.command == 'gpu': return gpu_worker(run_dir)
    if arguments.command == 'status':
        print(status_table(run_dir))
        return 0
    if arguments.command == 'reset':
        reset(run_dir)
        print(status_table(run_dir))
        return 0
    try: run_step(run_dir, arguments.step_id)
    except BaseException:
        traceback.print_exc()
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
