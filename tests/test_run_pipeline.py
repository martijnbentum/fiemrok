'''Run-pipeline driver, GPU worker, queue and reset with fake steps.'''

import json
import os
from pathlib import Path
import sys
import tempfile
import textwrap
import threading
import time
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lexicon_validation import run_pipeline as rp

FAKE_STEPS = textwrap.dedent('''
    from pathlib import Path
    from lexicon_validation.pipeline_steps import Step

    def _writer(name):
        def run(workspace, config):
            if (Path(workspace) / f'fail_{name}').exists():
                raise RuntimeError(f'{name} told to fail')
            with (Path(workspace) / 'order.txt').open('a') as handle:
                handle.write(name + '\\n')
            (Path(workspace) / f'{name}.out').write_text(name)
        return run

    def _outputs(name):
        return lambda workspace, config: [Path(workspace) / f'{name}.out']

    def _check(name):
        def check(workspace, config):
            if not (Path(workspace) / f'{name}.out').exists():
                raise RuntimeError(f'{name} output missing')
        return check

    def build_steps():
        specs = [('a', (), 'heavy'), ('g1', ('a',), 'gpu'),
            ('g2', ('a',), 'gpu'), ('b', ('g1', 'g2'), 'one_thread'),
            ('x', ('a',), 'exclusive')]
        return {name: Step(name, needs, resource, _writer(name),
            _outputs(name), _check(name)) for name, needs, resource in specs}
''')
TIMING = dict(poll_seconds=0.05, worker_poll_seconds=0.05,
    heartbeat_seconds=1, stale_seconds=30)


class RunPipelineTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        (self.root / 'fake_steps.py').write_text(FAKE_STEPS)
        self.workspace = self.root / 'workspace'
        self.workspace.mkdir()
        self.run_dir = self.root / 'run'
        path = os.environ.get('PYTHONPATH', '')
        os.environ['PYTHONPATH'] = os.pathsep.join(filter(None,
            [str(self.root), path]))
        self.addCleanup(os.environ.__setitem__, 'PYTHONPATH', path)
        sys.path.insert(0, str(self.root))
        self.addCleanup(sys.path.remove, str(self.root))
        store = self.root / 'store'
        store.mkdir()
        rp.init(self.run_dir, store, self.workspace,
            steps='fake_steps:build_steps', **TIMING)

    def drive_with_worker(self):
        result = {}
        worker = threading.Thread(target=lambda: result.update(
            worker=rp.gpu_worker(self.run_dir)))
        worker.start()
        code = rp.Driver(self.run_dir).drive()
        worker.join(timeout=60)
        return code, result.get('worker')

    def phases(self):
        steps = rp.load_steps(rp.load_config(self.run_dir))
        return {s: rp.phase(self.run_dir, s) for s in steps}

    def test_full_run_completes_in_dependency_order(self):
        code, worker = self.drive_with_worker()
        self.assertEqual((code, worker), (0, 0))
        self.assertEqual(set(self.phases().values()), {'complete'})
        order = (self.workspace / 'order.txt').read_text().split()
        self.assertEqual(order[0], 'a')
        self.assertLess(max(order.index('g1'), order.index('g2')),
            order.index('b'))
        self.assertTrue((self.run_dir / 'gpu_done').exists())
        dispatched = sorted(p.name for p in (self.run_dir / 'dispatch').iterdir())
        self.assertEqual(dispatched, ['g1', 'g2'])
        claims = list((self.run_dir / 'queue').glob('*.claimed.*'))
        self.assertEqual(len(claims), 2)

    def test_failure_stops_and_reset_resumes_without_republishing(self):
        (self.workspace / 'fail_g1').touch()
        code, worker = self.drive_with_worker()
        self.assertEqual((code, worker), (1, 1))
        self.assertTrue((self.run_dir / 'stop').exists())
        self.assertEqual(self.phases()['g1'], 'failed')
        self.assertIsNone(self.phases()['b'])
        with self.assertRaises(RuntimeError): rp.Driver(self.run_dir).drive()
        rp.reset(self.run_dir)
        self.assertFalse((self.run_dir / 'stop').exists())
        self.assertIsNone(self.phases()['g1'])
        queued = [p.name for p in (self.run_dir / 'queue').glob('*.job')]
        self.assertIn('g1.job', queued)
        (self.workspace / 'fail_g1').unlink()
        code, worker = self.drive_with_worker()
        self.assertEqual((code, worker), (0, 0))
        order = (self.workspace / 'order.txt').read_text().split()
        self.assertEqual(order.count('g1'), 1)
        self.assertEqual(order.count('g2'), 1)
        self.assertEqual(order.count('a'), 1)

    def test_cpu_failure_moves_queued_jobs_to_held(self):
        rp.write_status(self.run_dir, 'a', 'complete')
        (self.workspace / 'a.out').write_text('a')
        (self.workspace / 'fail_x').touch()
        code = rp.Driver(self.run_dir).drive()
        self.assertEqual(code, 1)
        held = sorted(p.name for p in (self.run_dir / 'held').glob('*.job'))
        self.assertEqual(held, ['g1.job', 'g2.job'])
        self.assertEqual(list((self.run_dir / 'queue').glob('*.job')), [])
        self.assertIsNone(rp.claim_job(self.run_dir, 'late.0.1'))

    def test_two_claims_never_share_a_job(self):
        rp.publish(self.run_dir, 'g1')
        first = rp.claim_job(self.run_dir, 'host1.0.1')
        second = rp.claim_job(self.run_dir, 'host2.0.2')
        self.assertEqual((first, second), ('g1', None))

    def test_admission_rules(self):
        driver = rp.Driver(self.run_dir)
        steps = driver.steps
        fake = lambda: None
        driver.running = {'x': fake}
        self.assertFalse(driver._admit(steps['a']))
        driver.running = {'a': fake}
        self.assertFalse(driver._admit(steps['x']))
        driver.config['max_heavy'] = 1
        self.assertFalse(driver._admit(steps['a']))
        driver.running = {}
        self.assertTrue(driver._admit(steps['x']))
        driver.config['budget_gb'] = 1
        self.assertFalse(driver._admit(steps['b']))

    def test_watchdog_fails_lost_workers_and_ignores_complete_claims(self):
        driver = rp.Driver(self.run_dir)
        driver.config['stale_seconds'] = 10
        queue = self.run_dir / 'queue'
        (queue / 'g1.claimed.host.0.1').touch()
        (queue / 'g2.claimed.host.0.2').touch()
        rp.write_status(self.run_dir, 'g2', 'complete')
        driver._watch_gpu()
        self.assertIsNone(rp.phase(self.run_dir, 'g1'))
        for name in driver.first_seen: driver.first_seen[name] -= 20
        driver._watch_gpu()
        self.assertEqual(rp.phase(self.run_dir, 'g1'), 'failed')
        self.assertEqual(rp.phase(self.run_dir, 'g2'), 'complete')
        rp.write_status(self.run_dir, 'g1', 'running',
            heartbeat=time.time() - 20)
        driver._watch_gpu()
        self.assertEqual(rp.phase(self.run_dir, 'g1'), 'failed')

    def test_reset_republishes_dispatched_jobs_without_a_job_file(self):
        (self.run_dir / 'dispatch' / 'g1').write_text('0\n')
        (self.run_dir / 'queue' / 'g1.tmp').write_text('g1\n')
        rp.write_status(self.run_dir, 'a', 'failed')
        rp.reset(self.run_dir)
        self.assertTrue((self.run_dir / 'queue' / 'g1.job').exists())
        self.assertFalse((self.run_dir / 'queue' / 'g1.tmp').exists())
        self.assertIsNone(rp.phase(self.run_dir, 'a'))

    def test_remove_outputs_keeps_shared_files_and_removes_temporaries(self):
        from lexicon_validation.pipeline_steps import Step
        out = self.workspace / 'result.h5'
        shared = self.workspace / 'mapping.npz'
        for path in (out, shared, self.workspace / '.result.h5.abc.tmp',
            self.workspace / 'result.tmp.npz'):
            path.write_text('x')
        step = Step('s', (), 'light', None,
            lambda w, c: [out, shared], None, keep=(lambda w: [shared],))
        rp.remove_outputs(step, self.workspace, {})
        self.assertEqual(sorted(p.name for p in self.workspace.iterdir()),
            ['mapping.npz'])


class StoreIdentityTests(unittest.TestCase):
    def test_release_checked_against_manifest_or_computed(self):
        import hashlib
        with tempfile.TemporaryDirectory() as directory:
            store = Path(directory) / 'store'
            store.mkdir()
            (store / 'data.mdb').write_bytes(b'abc')
            digest = hashlib.sha256(b'abc').hexdigest()
            self.assertEqual(rp._store_identity(store),
                dict(release=None, sha256=digest))
            manifest = Path(directory) / 'store.manifest.json'
            manifest.write_text(json.dumps(dict(release='r1',
                data_file=dict(sha256=digest))))
            self.assertEqual(rp._store_identity(store),
                dict(release='r1', sha256=digest))
            manifest.write_text(json.dumps(dict(release='r1',
                data_file=dict(sha256='0' * 64))))
            with self.assertRaises(ValueError): rp._store_identity(store)


class PipelineStepsTests(unittest.TestCase):
    def test_graph_is_complete_and_ordered(self):
        from lexicon_validation import pipeline_steps as ps
        steps = ps.build_steps()
        seen = set()
        for step_id, step in steps.items():
            for need in step.needs:
                self.assertIn(need, seen, f'{step_id} needs {need}')
            seen.add(step_id)
        gpu = [s for s in steps.values() if s.gpu]
        self.assertEqual(len(gpu), 16)
        self.assertEqual(sum(s.id.startswith('index:') for s in steps.values()),
            32)
        self.assertEqual(len(steps), 1 + 1 + 1 + 2 + 4 + 64 + 12 + 2 + 2
            + 2)
        self.assertIn('main_models:mean', steps)
        self.assertIn('joint:mean', steps['main_models:mean'].needs)


if __name__ == '__main__':
    unittest.main()
