"""Run the C3 lifecycle through an in-process VM with no Colab executable."""
import io
import json
import subprocess
import sys
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'docs/validation/gpu/g5'))
import c3_gate as gate
import c3_speed as speed
from chatcarlo.gpu import colab_driver


@pytest.fixture(scope='module')
def staged(tmp_path_factory):
    work = tmp_path_factory.mktemp('c3-payload')
    old = work/'old_full'
    old.mkdir()
    archived = subprocess.check_output(['git', 'archive', '19c281e', 'chatcarlo',
                                        'docs/validation/gpu/g2'], cwd=gate.ROOT)
    subprocess.run(['tar', '-xf', '-', '-C', str(old)], input=archived, check=True)
    frozen = work/'frozen'
    subprocess.run([sys.executable, str(gate.HERE/'a1_old_bundles.py'), str(gate.ROOT),
                    str(gate.HERE/'a1_speed_configs.json'), str(frozen)],
                   cwd=old, env={'PYTHONPATH': str(old)}, check=True, capture_output=True)
    base = work/'base'
    base.mkdir()
    # The real command requires the H6 archive manifest. The fake uses bundles
    # built from the same frozen source commit with this test host's dependencies.
    from unittest.mock import patch
    with patch('a3_t4_gates.verify_old_diagnostic'):
        job = speed.prepare(base, frozen)
    gate.write(base/'job.json', job)
    gate.write(work/'job.json', job)
    gate.write(work/'transfer.json', speed.pack_payload(work, base))
    return work, job


def native(inventory):
    return dict(sources={'expanded_cuda': inventory['source_sha256']}, flags=inventory['flags'],
                flags_sha256=inventory['flags_sha256'])


def fake_r4(base, job, cp):
    after = native(job['compile_inventory']['local-deposition legacy=0'])
    rows = {}
    for cfg in job['config']['configurations']:
        n = 2
        arrays = dict(i=np.zeros((n, 9), int), d=np.ones((n, 3)), endings=np.array([0, n, 0]),
                      escaped_spectrum=np.array([n]), completed=np.array(n), created=np.array(n),
                      scatter_sum=np.array(0), n_fluorescence=np.array(0),
                      terminals=np.array([[0., -1., 0., 10.], [1., -1., 0., 11.]]))
        if cfg['grid']:
            arrays.update(kerma=np.ones(2), h10=np.ones(2), grid_additions=np.ones(2))
        if cfg['detector']:
            arrays.update(images=np.ones((7, 1, 1)), category_count=np.ones((4, 1, 1)))
        other = dict(arrays, terminals=arrays['terminals'][::-1])
        if cfg['detector']:
            other['images'] = arrays['images'].copy()
            other['images'][0, 0, 0] += 1e-11
        rows[cfg['id']] = dict(speed.compare_transport(arrays, other, cfg), config=cfg, n=gate.N,
                               source_sha256=['x']*3, native=[{}, after])
    return dict(status='pass', coefficients={k: dict(status='pass') for k in job['names']},
                scenes=rows, native=after, selection=dict(water=True, water_reversed=True, lead=True, synthetic=True))


def fake_speed(base, job, cp):
    labels = dict(old='old', before='before', after='local-deposition legacy=0')
    diagnostics = {}
    configs = {c['id']: c for c in job['config']['configurations']}
    for v, key in labels.items():
        for cid in configs:
            diagnostics[v+'-'+cid] = dict(native=native(job['compile_inventory'][key]))
    rows = []
    for repeat, version, task in speed.ordered_cases(job['config']):
        cid, count = task.split(':')
        c = configs[cid]
        n = int(count)
        rows.append(dict(repeat=repeat, version=version, task=task, n=n, seed=c['seed'],
                         source_seed=c['source_seed'], config_sha256=job['config_sha256'],
                         health=dict(status='pass', histories=n), kernel_s=1., call_s=2.))
    return dict(rows=rows, diagnostics=diagnostics, host_entries=job['entries'])


class FakeVM:
    def __init__(self, failure, monkeypatch):
        self.calls = []
        self.failure = failure
        self.monkeypatch = monkeypatch

    def call(self, action, *args, code=None, retry=True):
        self.calls.append(action)
        if action == 'upload':
            Path(args[1]).write_bytes(Path(args[0]).read_bytes())
        elif action == 'download':
            Path(args[1]).write_bytes(Path(args[0]).read_bytes())
        elif action == 'exec':
            completed = io.StringIO()

            def popen(command, **kw):
                _, script, worker, remote, stage, sha = command
                assert worker == '_worker' and Path(script).is_file()
                if self.failure == 'launch' and stage == 'r4':
                    raise subprocess.CalledProcessError(1, command)
                speed.worker(Path(remote), stage, sha)
                if self.failure == 'missing' and stage == 'r4':
                    (Path(remote)/'results/r4.json').unlink()
                if self.failure == 'swap' and stage == 'r5':
                    path = Path(remote)/'results'
                    job = json.loads((Path(remote)/'job.json').read_text())
                    report = colab_driver.read_result(path, 'r5.json', speed.result_identity(job, 'r5'))
                    report['diagnostics']['after-g2b'] = report['diagnostics']['before-g2b']
                    colab_driver.write_result(path, 'r5.json', report, speed.result_identity(job, 'r5'))
                # The result receipt is already on disk, so no PID poll is needed.
                return SimpleNamespace(pid=10**9)

            with self.monkeypatch.context() as patch, redirect_stdout(completed):
                patch.setattr(subprocess, 'Popen', popen)
                exec(compile(code, '<fake VM>', 'exec'), {})
            return 'unrelated VM output\n'+completed.getvalue()
        elif action not in ('new', 'stop'):
            raise AssertionError(action)
        return ''


@pytest.mark.parametrize('failure,failed_stage', [(None, None), ('launch', 'r4'),
                                                 ('missing', 'r4'), ('swap', 'r5')])
def test_c3_fake_vm_lifecycle(tmp_path, monkeypatch, staged, failure, failed_stage):
    work, job = staged
    fake = FakeVM(failure, monkeypatch)
    cp = SimpleNamespace(
        cuda=SimpleNamespace(Device=lambda: SimpleNamespace(id=0),
                             runtime=SimpleNamespace(getDeviceProperties=lambda _: dict(name=b'Tesla T4', major=7, minor=5))),
        RawModule=lambda **kw: SimpleNamespace(get_function=lambda _: SimpleNamespace(compile=lambda: None)))
    monkeypatch.setitem(sys.modules, 'cupy', cp)
    monkeypatch.setattr(speed, 'r4', fake_r4)
    monkeypatch.setattr(speed, 'speed', fake_speed)
    out = tmp_path/'out'
    args = (fake.call, work, job, str(tmp_path/'vm'), out)
    if failed_stage:
        with pytest.raises((FileNotFoundError, subprocess.CalledProcessError, ValueError)):
            speed.run_session(*args, poll=0)
        assert json.loads((out/'t4_failure.json').read_text())['stage'] == failed_stage
        assert not (out/f'{failed_stage}_verdict.json').exists()
    else:
        speed.run_session(*args, poll=0)
        for mode in speed.MODES:
            assert json.loads((out/f'{mode}_verdict.json').read_text())['status'] == 'pass'
    assert json.loads((out/'compile_verdict.json').read_text())['status'] == 'pass'
    assert fake.calls[0] == 'new' and fake.calls[-1] == 'stop'
    assert fake.calls.count('new') == fake.calls.count('stop') == 1
