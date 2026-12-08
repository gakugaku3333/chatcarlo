"""Stage, execute, collect and judge B1 jobs using the B0 VM receipt pattern."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
from time import monotonic

MODULE = 'docs.validation.gpu.b.b1'
FILES = {'batches.json', 'scores.npz', 'worker.log'}


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def prepare(staging, bundle=None):
    from chatcarlo.gpu import colab_driver, therapy_bundle
    from ..b0.launch import PART_BYTES
    from . import references, registration

    root = references.ROOT
    reg = registration.read()
    if bundle is not None:
        path = registration.PREREG.relative_to(root)
        committed = subprocess.check_output(['git', 'show', f'HEAD:{path}'], cwd=root)
        if committed != registration.PREREG.read_bytes():
            raise ValueError('B1 requires the committed PREREG.md')
        # Authenticate the historical records before loading a production input.
        references.verify_files(root, references.read_pins(root))
        _, spectra = registration.load_bundle(bundle, reg)
        references.load(reg, spectra)
    registration.verified_masks(reg)

    members = ['chatcarlo', 'docs/validation/gpu/b/b1',
               'docs/validation/gpu/b/b0/worker.py',
               'prototypes/mv_electron/analysis_p7.py', 'prototypes/mv_electron/analysis_p3b3.py']
    members.extend(f'docs/validation/gpu/g5/{name}.py' for name in
                   ('a4u_h4_gate', 'a4u_h5_gate', 'a4u_pdd_gate', 'a4u_pdd_cases'))
    staging.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory() as scratch:
        payload = Path(scratch)
        with tarfile.open(payload / 'b1.tar.gz', 'w:gz', compresslevel=3) as archive:
            for name in members:
                archive.add(root / name, arcname=name, filter=lambda info:
                            None if '__pycache__' in Path(info.name).parts else info)
            if bundle is not None:
                for name in sorted(therapy_bundle.MEMBERS | {'manifest.json'}):
                    archive.add(bundle / name, arcname=f'therapy_bundle/{name}')
        transfer = colab_driver.split_bundle(payload, staging / 'parts', part_bytes=PART_BYTES)
    shutil.copyfile(colab_driver.__file__, staging / 'assembler.py')
    shutil.copyfile(__file__, staging / 'launch.py')
    stage = dict(transfer=transfer, assembler_sha256=sha(staging / 'assembler.py'), fake=bundle is None)
    (staging / 'stage.json').write_text(json.dumps(stage, indent=2) + '\n')
    return sha(staging / 'stage.json')


def assemble(staging, work, expected_sha):
    """Reassemble on the VM with the host's stage digest supplied separately."""
    stage_path = staging / 'stage.json'
    if sha(stage_path) != expected_sha:
        raise ValueError('B1 stage SHA256 mismatch')
    stage = json.loads(stage_path.read_text())
    assembler = staging / 'assembler.py'
    if sha(assembler) != stage['assembler_sha256']:
        raise ValueError('B1 staged assembler SHA256 mismatch')
    spec = importlib.util.spec_from_file_location('b1_colab_assembler', assembler)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    work.mkdir(parents=True, exist_ok=False)
    module.assemble(staging / 'parts', work, stage['transfer'])
    with tarfile.open(work / 'b1.tar.gz') as archive:
        archive.extractall(work, filter='data')
    shutil.copyfile(stage_path, work / 'stage.json')


def vm(work, expected_sha, job, phase):
    """Run one worker in its own process group and emit a completion receipt."""
    if not job.isidentifier():
        raise ValueError('invalid B1 job name')
    stage_path = work / 'stage.json'
    if sha(stage_path) != expected_sha or json.loads(stage_path.read_text())['fake'] != (phase == 'fake'):
        raise ValueError('B1 staged job phase or SHA256 mismatch')
    output = work / 'results' / f'{phase}-{job}'
    output.mkdir(parents=True, exist_ok=False)
    command = [sys.executable, '-m', f'{MODULE}.worker', job, phase,
               str(work / 'therapy_bundle'), str(output)]
    started = monotonic()
    timeout = 120 if phase == 'fake' else 21600 if job.endswith('_cpu') else 3600
    with (output / 'worker.log').open('w') as log:
        proc = subprocess.Popen(command, cwd=work, env={**os.environ, 'PYTHONPATH': str(work)},
                                stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True)
        try:
            code = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            code = proc.wait()
    receipt = dict(stage_sha256=expected_sha, status=code, job=job, phase=phase,
                   seconds=monotonic() - started,
                   outputs={p.name: sha(p) for p in output.iterdir() if p.name in FILES})
    pending = output / 'receipt.pending'
    pending.write_text(json.dumps(receipt, indent=2) + '\n')
    pending.replace(output / 'receipt.json')
    return code


def verify_batches(cond, report, arrays):
    import numpy as np
    from . import registration, worker

    if cond != report['condition']:
        raise ValueError('B1 result condition mismatch')
    expected = registration.identities(cond)
    records = report['batches']
    if [row['identity'] for row in records] != expected:
        raise ValueError('B1 missing, duplicate, or mismatched batch identity')
    if cond['job'] == 'p7':
        batch_shapes = dict(axis_coarse=(120,), profile=(2, 3, 160))
    elif cond['job'] == 'axis_60':
        batch_shapes = dict(axis_1cm=(30,))
    else:
        batch_shapes = dict(regions=(9,))
    shapes = {key: (cond['batches'], *shape) for key, shape in batch_shapes.items()}
    mixed = 'regions' in batch_shapes
    if mixed:
        _, grid, _ = registration.geometry(cond['job'])
        shapes.update({key: grid.shape for key in ('sum', 'sum2', 'contributing')})
    if set(arrays) != set(shapes) or any(a.shape != shapes[k] or not np.isfinite(a).all() or (a < 0).any()
                                         for k, a in arrays.items()):
        raise ValueError('invalid shape or nonfinite/negative B1 compact scores')
    if mixed and (arrays['contributing'].dtype.kind not in 'iu'
                  or (arrays['contributing'] > cond['batches']).any()):
        raise ValueError('B1 invalid contributing-batch counts')
    if worker.score_hashes(arrays) != report['arrays']:
        raise ValueError('B1 compact array SHA256 mismatch')
    for i, row in enumerate(records):
        worker.check_health(row['health'], not mixed)
        if worker.score_hashes({key: arrays[key][i] for key in batch_shapes}) != row['arrays']:
            raise ValueError(f'B1 batch array SHA256 mismatch: {i}')


def collect(expected_sha, source, destination, cond):
    import numpy as np

    receipt = json.loads((source / 'receipt.json').read_text())
    if (receipt['stage_sha256'], receipt['job'], receipt['phase']) != (expected_sha, cond['job'], cond['phase']):
        raise ValueError('B1 receipt stage or job mismatch')
    if receipt['status']:
        raise ValueError(f"B1 worker exit {receipt['status']}: {source / 'worker.log'}")
    if set(receipt['outputs']) != FILES:
        raise ValueError('unexpected or missing B1 result members')
    for name, digest in receipt['outputs'].items():
        if sha(source / name) != digest:
            raise ValueError(f'B1 result SHA256 mismatch: {name}')
    report = json.loads((source / 'batches.json').read_text())
    with np.load(source / 'scores.npz', allow_pickle=False) as stored:
        arrays = dict(stored)
    verify_batches(cond, report, arrays)
    destination.mkdir(parents=True, exist_ok=False)
    for name in (*sorted(FILES), 'receipt.json'):
        shutil.copyfile(source / name, destination / name)
    return arrays


def judge_job(job, arrays, references):
    from . import judge

    if job == 'p7':
        return judge.p7(arrays, references['p7']['main'], references['lock'])
    if job == 'axis_60':
        return judge.axis_60(arrays['axis_1cm'], references['axis'])
    return dict(status='healthy')


def judge_mixed(results, reg, destination, *, phase):
    import numpy as np
    from . import regions, registration

    cases, rows = {}, {}
    for energy in ('60', '4000'):
        cpu, t4 = (results[f'mixed_{energy}_{side}'] for side in ('cpu', 't4'))
        case_rows = regions.compare(cpu['regions'], t4['regions'], reg['incident_MeV'][energy])
        cpu_cond = registration.condition(f'mixed_{energy}_cpu', reg, phase)
        t4_cond = registration.condition(f'mixed_{energy}_t4', reg, phase)
        if cpu_cond['N'] != t4_cond['N']:
            raise ValueError('mixed CPU/T4 registered N mismatch')
        z, coverage = regions.map_report(cpu, t4, cpu_cond['N'] // registration.BATCHES,
                                         case_rows['R1']['cpu'], case_rows['R1']['t4'])
        np.savez_compressed(destination / f'z_{energy}.npz', z=z)
        cases[energy] = dict(regions=case_rows, map=coverage)
        rows.update({(energy, region): row for region, row in case_rows.items()})
    return dict(status=regions.verdict(rows), z_crit=regions.Z_CRIT, cases=cases)


def synthetic_references():
    """Analytic targets for the fake VM, independent of its scoring adapters."""
    import numpy as np
    from prototypes.mv_electron import analysis_p7
    from docs.validation.gpu.g5 import a4u_pdd_gate as pdd

    unit = 1e-6 * analysis_p7.MEV_TO_GY
    profile = np.zeros((100, 2, 3, 160))
    profile[..., 60:100] = 64 * unit
    p7 = dict(axis_coarse=np.full((100, 120), 64 * unit), profile=profile)
    axis = np.zeros((100, 120))
    axis[:, :60] = .001 * pdd.h4.GY_PER_MEV_G / 4
    samples, meta = pdd.candidate_samples(axis, group=4)
    return dict(p7=dict(main=p7), lock=dict(spec=analysis_p7.spec(5.), Dref=64 * unit),
                axis=dict(samples=samples, meta=meta, N=100))


def fake_vm(folder):
    from . import registration
    from ..b0.worker import write_result

    reg = registration.read()
    staging, work, destination = (folder / name for name in ('stage', 'vm', 'collected'))
    digest = prepare(staging)
    boot = [sys.executable, str(staging / 'launch.py')]
    env = {**os.environ, 'PYTHONPATH': ''}
    subprocess.run([*boot, 'assemble', str(staging), str(work), digest],
                   check=True, timeout=120, cwd=folder, env=env)
    refs = synthetic_references()
    results, reports = {}, {}
    for job in registration.JOBS:
        cond = registration.condition(job, reg, 'fake')
        subprocess.run([*boot, 'vm', str(work), digest, job, 'fake'],
                       timeout=130, cwd=folder, env=env)
        results[job] = collect(digest, work / 'results' / f'fake-{job}', destination / job, cond)
        report = judge_job(job, results[job], refs)
        write_result(destination / job, 'judge.json', report)
        reports[job] = report['status']
        if report['status'] not in ('合格', 'pass', 'healthy'):
            return dict(status=report['status'], jobs=reports)
    mixed = judge_mixed(results, reg, destination, phase='fake')
    write_result(destination, 'mixed.json', mixed)
    return dict(status=mixed['status'], jobs=reports)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    stage = commands.add_parser('prepare')
    stage.add_argument('bundle', type=Path)
    stage.add_argument('staging', type=Path)
    unpack = commands.add_parser('assemble')
    unpack.add_argument('staging', type=Path)
    unpack.add_argument('work', type=Path)
    unpack.add_argument('sha')
    run = commands.add_parser('vm')
    run.add_argument('work', type=Path)
    run.add_argument('sha')
    run.add_argument('job')
    run.add_argument('phase', choices=('fake', 'timing', 'main'))
    fake = commands.add_parser('fake-vm')
    fake.add_argument('folder', type=Path)
    args = parser.parse_args()
    if args.command == 'prepare':
        print(prepare(args.staging.resolve(), args.bundle.resolve()))
    elif args.command == 'assemble':
        assemble(args.staging.resolve(), args.work.resolve(), args.sha)
    elif args.command == 'vm':
        return vm(args.work.resolve(), args.sha, args.job, args.phase)
    else:
        report = fake_vm(args.folder.resolve())
        print(json.dumps(report, ensure_ascii=False))
        return int(report['status'] != '合格')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
