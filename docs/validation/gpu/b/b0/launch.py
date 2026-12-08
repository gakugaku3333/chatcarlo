"""Stage a hash-verified B0 payload, run it in a VM, and collect small reports."""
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


MODULE = 'docs.validation.gpu.b.b0.worker'
WORKER = Path('docs/validation/gpu/b/b0/worker.py')
PART_BYTES = 140_000_000
OUTPUT_NAMES = {'compile.json', 'comparison.json', 'timing.json', 'worker.log'}


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def prepare(bundle, staging):
    from chatcarlo.gpu import colab_driver, therapy_bundle

    therapy_bundle.verify(bundle)
    root = Path(__file__).resolve().parents[5]  # only on the host; the staged copy runs shallower on the VM
    with tempfile.TemporaryDirectory() as scratch:
        payload = Path(scratch)
        with tarfile.open(payload/'b0.tar.gz', 'w:gz', compresslevel=3) as archive:
            for rel in (Path('chatcarlo'), WORKER):
                archive.add(root/rel, arcname=str(rel), filter=lambda info:
                            None if '__pycache__' in Path(info.name).parts else info)
            for name in sorted(therapy_bundle.MEMBERS | {'manifest.json'}):
                archive.add(bundle/name, arcname=f'therapy_bundle/{name}')
        transfer = colab_driver.split_bundle(payload, staging/'parts', part_bytes=PART_BYTES)
        job = dict(transfer=transfer, compressed_bytes=(payload/'b0.tar.gz').stat().st_size,
                   bundle_manifest_sha256=sha(bundle/'manifest.json'))
    shutil.copyfile(Path(colab_driver.__file__), staging/'assembler.py')
    shutil.copyfile(Path(__file__), staging/'launch.py')
    job['assembler_sha256'] = sha(staging/'assembler.py')
    (staging/'job.json').write_text(json.dumps(job, indent=2)+'\n')
    return job


def vm(staging, work, device, *, compile_only=False):
    job_path = staging/'job.json'
    job = json.loads(job_path.read_text())
    work.mkdir(parents=True, exist_ok=False)
    assembler = staging/'assembler.py'
    if sha(assembler) != job['assembler_sha256']:
        raise ValueError('staged assembler SHA256 mismatch')
    spec = importlib.util.spec_from_file_location('b0_colab_assembler', assembler)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.assemble(staging/'parts', work, job['transfer'])
    with tarfile.open(work/'b0.tar.gz') as archive:
        archive.extractall(work, filter='data')
    if sha(work/'therapy_bundle/manifest.json') != job['bundle_manifest_sha256']:
        raise ValueError('staged therapy manifest SHA256 mismatch')
    out = work/'results'
    out.mkdir()
    command = [sys.executable, '-m', MODULE, '--device', device, '--bundle', str(work/'therapy_bundle'),
               '--out', str(out)]
    if compile_only:
        command.append('--compile-only')
    env = {**os.environ, 'PYTHONPATH': str(work)}
    with (out/'worker.log').open('w') as log:
        proc = subprocess.Popen(command, cwd=work, env=env, stdout=log, stderr=log, start_new_session=True)
        try:
            code = proc.wait(timeout=7200 if device == 'cuda' else 120)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
            raise
    files = {p.name: sha(p) for p in out.iterdir() if p.name in OUTPUT_NAMES}
    receipt = dict(job_sha256=sha(job_path), status=code, outputs=files)
    (out/'receipt.json').write_text(json.dumps(receipt, indent=2)+'\n')
    return code


def collect(staging, results, destination):
    receipt = json.loads((results/'receipt.json').read_text())
    if receipt['job_sha256'] != sha(staging/'job.json'):
        raise ValueError('result job SHA256 mismatch')
    files = receipt['outputs']
    if not set(files) <= OUTPUT_NAMES or not files:
        raise ValueError('unexpected or missing result members')
    for name, digest in files.items():
        if sha(results/name) != digest:
            raise ValueError(f'result SHA256 mismatch: {name}')
    destination.mkdir(parents=True, exist_ok=True)
    for name in (*files, 'receipt.json'):
        shutil.copyfile(results/name, destination/name)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    stage = commands.add_parser('prepare')
    stage.add_argument('bundle', type=Path)
    stage.add_argument('staging', type=Path)
    run = commands.add_parser('vm')
    run.add_argument('staging', type=Path)
    run.add_argument('work', type=Path)
    run.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    run.add_argument('--compile-only', action='store_true')
    get = commands.add_parser('collect')
    get.add_argument('staging', type=Path)
    get.add_argument('results', type=Path)
    get.add_argument('destination', type=Path)
    a = parser.parse_args()
    if a.command == 'prepare':
        job = prepare(a.bundle.resolve(), a.staging.resolve())
        print(json.dumps(job, indent=2))
        return 0
    if a.command == 'vm':
        return vm(a.staging.resolve(), a.work.resolve(), a.device, compile_only=a.compile_only)
    return collect(a.staging, a.results, a.destination)['status']


if __name__ == '__main__':
    raise SystemExit(main())
