"""Stage B3 J4, run compile-only smoke then comparison on one T4, and collect reports."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import tarfile
import tempfile
import time

# This entry is also copied to staging as a standalone bootstrap.
HERE = Path(__file__).resolve().parent
MODULE = 'docs.validation.gpu.b.b3.launch'
PAYLOAD = 'b3.tar.gz'


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path, value):
    pending = path.with_suffix('.pending')
    pending.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
    pending.replace(path)


def read(path):
    return json.loads(path.read_text())


def prepare(cache, stage, pilot):
    from chatcarlo.gpu import colab_driver, therapy_bundle
    from . import air_bundle, j4_compare, paths

    _, _, _, _, hashes = paths.inputs(cache)
    estimate = read(pilot)
    if (estimate['provisional'] or estimate['bundle_hashes'] != hashes or estimate['seed'] != paths.SEED
            or estimate['method'] != paths.METHOD or set(estimate['cases']) != set(j4_compare.LIMITS)):
        raise ValueError('prepare requires the CPU pilot with the same verified air supplement')
    counts = {name: case['T4_histories'] for name, case in estimate['cases'].items()}
    if any(type(n) is not int or n <= 0 for n in counts.values()):
        raise ValueError('CPU pilot did not estimate histories for every case')
    stage.mkdir(parents=True, exist_ok=False)
    root = air_bundle.ROOT
    with tempfile.TemporaryDirectory(prefix='b3-package-') as tmp:
        payload = Path(tmp)
        with tarfile.open(payload/PAYLOAD, 'w:gz', compresslevel=3) as archive:
            archive.add(root/'chatcarlo', arcname='chatcarlo', filter=lambda info:
                        None if '__pycache__' in Path(info.name).parts else info)
            for source in sorted(set(air_bundle.GENERATOR_PATHS) | {
                'docs/validation/gpu/b/b0/worker.py',
                'prototypes/mv_electron/__init__.py',
                'prototypes/__init__.py',
                *[f'docs/validation/mv/p1/data/{name}' for name in
                  ('metadata.json', 'estar_water.html', 'estar.npz')],
                *[str(file.relative_to(root)) for file in HERE.glob('*.py')],
            }):
                if (root/source).is_file():
                    archive.add(root/source, arcname=source)
            for member in sorted(therapy_bundle.MEMBERS | {'manifest.json'}):
                archive.add(paths.THERAPY/member, arcname=f'therapy_bundle/{member}')
            for member in (*air_bundle.MEMBERS, 'manifest.json'):
                archive.add(cache/'air_bundle'/member, arcname=f'air_bundle/{member}')
            manifest = read(cache/'air_bundle/manifest.json')
            for response in sorted(manifest['responses']):
                archive.add(cache/'air'/response, arcname=f'air/{response}')
        transfer = colab_driver.split_bundle(payload, stage/'parts')
    shutil.copyfile(colab_driver.__file__, stage/'assembler.py')
    shutil.copyfile(__file__, stage/'launch.py')
    job = dict(transfer=transfer, assembler_sha256=sha(stage/'assembler.py'),
               launcher_sha256=sha(stage/'launch.py'), bundle_hashes=hashes,
               seed=paths.SEED, method=paths.METHOD, histories=counts,
               pilot_sha256=sha(pilot), pilot_cases=estimate['cases'], pilot_build=estimate['trace_build'])
    write(stage/'job.json', job)
    return job


def unpack(stage, work):
    job = read(stage/'job.json')
    work.mkdir(parents=True, exist_ok=False)
    assembler = stage/'assembler.py'
    if sha(assembler) != job['assembler_sha256'] or sha(stage/'launch.py') != job['launcher_sha256']:
        raise ValueError('staged assembler/launcher SHA256 mismatch')
    spec = importlib.util.spec_from_file_location('b3_transfer', assembler)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.assemble(stage/'parts', work, job['transfer'])
    with tarfile.open(work/PAYLOAD) as archive:
        archive.extractall(work, filter='data')
    shutil.copyfile(stage/'job.json', work/'job.json')
    return job


def device(cp):
    name = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)['name']
    name = name.decode() if isinstance(name, bytes) else name
    if 'T4' not in name:
        raise ValueError(f'J4 requires T4, got {name}')
    return name


def result(work, name, report):
    target = work/'results'/name
    target.parent.mkdir(exist_ok=True)
    record = dict(report, job_sha256=sha(work/'job.json'))
    write(target, dict(record, record_sha256=record_digest(record)))


def record_digest(record):
    return hashlib.sha256(json.dumps(record, sort_keys=True, allow_nan=False).encode()).hexdigest()


def read_result(path, job_sha):
    record = read(path)
    if record.pop('record_sha256', None) != record_digest(record) or record['job_sha256'] != job_sha:
        raise ValueError('J4 record SHA256 or job mismatch: '+path.name)
    return record


def smoke(work):
    import cupy as cp
    from chatcarlo.gpu import free
    from . import observe

    name = device(cp)
    before = time.monotonic()
    builds = {}
    for entry in ('cpu', 'cuda'):
        try:
            with observe.instrumented():
                if entry == 'cpu':
                    build = free.CPU(work/'build', observe=True).build
                else:
                    source = free.source_text('gpu.cu', True)
                    options = free.cuda_options(True)
                    module = cp.RawModule(code=source, options=options, backend='nvrtc')
                    module.compile()
                    for symbol in ('free_gpu', 'free_score_gpu', 'free_init_gpu'):
                        module.get_function(symbol)
                    build = dict(source_sha256=hashlib.sha256(source.encode()).hexdigest(), flags=options)
            builds[entry] = dict(build, passed=True)
        except Exception as exc:
            builds[entry] = dict(passed=False, error=str(exc))
    passed = all(value['passed'] for value in builds.values())
    result(work, 'j4_smoke.json', dict(passed=passed, device=name, builds=builds, seconds=time.monotonic()-before,
                                       boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip()))
    return int(not passed)


def vm(work):
    import cupy as cp
    from chatcarlo.gpu import free
    from . import j4_compare, observe, paths

    job = read(work/'job.json')
    name = device(cp)
    receipt = read_result(work/'results/j4_smoke.json', sha(work/'job.json'))
    if (not receipt['passed'] or receipt['device'] != name
            or receipt['boot_id'] != Path('/proc/sys/kernel/random/boot_id').read_text().strip()):
        raise ValueError('J4 requires a passing compile-only smoke on this T4')
    materials, air, density, arrays, hashes = paths.inputs(work, work/'therapy_bundle')
    if hashes != job['bundle_hashes'] or job['seed'] != paths.SEED or job['method'] != paths.METHOD:
        raise ValueError('staged J4 inputs do not match the CPU pilot')
    cases = j4_compare.cases(density, arrays)
    for key, case in cases.items():
        p = job['pilot_cases'][key]
        if (p['solids'] != case[0].solids.tolist() or p['source'] != case[0].source.tolist()
                or p['rho'] != case[0].rho.tolist() or p['grid'] != case[1].pack().tolist()):
            raise ValueError('staged J4 case differs from the CPU pilot: '+key)
    before = time.monotonic()
    with observe.instrumented():
        materials = [*materials, air]
        cpu = free.CPU(work/'build', materials, arrays, observe=True)
        gpu = free.CUDA(cp, materials, arrays, observe=True)
        for key, engine in (('cpu', cpu), ('cuda', gpu)):
            expected = receipt['builds'][key]
            if (expected['source_sha256'] != engine.build['source_sha256']
                    or expected['flags'] != list(engine.build['flags'])):
                raise ValueError('transport build differs from smoke: '+key)
        reports = {}
        for key, case in cases.items():
            n = job['histories'][key]
            limits = j4_compare.LIMITS[key]
            attempts = []
            checkpoint = work/'results'/f'j4_{key}.json'
            if checkpoint.exists():
                saved = read_result(checkpoint, sha(work/'job.json'))
                if saved['boot_id'] != receipt['boot_id']:
                    raise ValueError('J4 checkpoint job or VM mismatch')
                attempts = saved['attempts']
            else:
                attempts.append(j4_compare.compare(cpu, gpu, case, n, limits, j4_compare.SCORE_LIMIT.get(key)))
                result(work, checkpoint.name, dict(boot_id=receipt['boot_id'], limits=limits, attempts=attempts))
            first = attempts[0]
            if len(attempts) == 1 and first['numerical_pass'] and not first['coverage_pass']:
                attempts.append(j4_compare.compare(cpu, gpu, case, 2*n, limits, j4_compare.SCORE_LIMIT.get(key)))
                result(work, checkpoint.name, dict(boot_id=receipt['boot_id'], limits=limits, attempts=attempts))
            reports[key] = attempts[-1]['passed']
            if not attempts[-1]['numerical_pass']:
                break
    passed = len(reports) == len(cases) and all(reports.values())
    files = {p.name: sha(p) for p in (work/'results').glob('j4_*.json') if p.name != 'j4_receipt.json'}
    result(work, 'j4_receipt.json', dict(passed=passed, cases=reports, files=files,
                                         bundle_hashes=hashes, device=name, seconds=time.monotonic()-before))
    return int(not passed)


def collect(stage, downloaded, destination):
    job_sha = sha(stage/'job.json')
    allowed = {'j4_smoke.json', 'j4_air_4MeV.json', 'j4_interface_60keV.json', 'j4_interface_4MV.json'}
    final = downloaded/'j4_receipt.json'
    if final.exists():
        receipt = read_result(final, job_sha)
        files = receipt['files']
        if not set(files) <= allowed or 'j4_smoke.json' not in files:
            raise ValueError('J4 unexpected result members or missing smoke')
        for name, digest in files.items():
            if sha(downloaded/name) != digest:
                raise ValueError('J4 output SHA256 mismatch: '+name)
        names = (*files, final.name)
        status = int(not receipt['passed'])
    else:
        # A poll can recover any atomically published smoke/case report before
        # the VM has published the final verdict.
        names = sorted(name for name in allowed if (downloaded/name).is_file())
        status = 2
    for name in names:
        read_result(downloaded/name, job_sha)
    destination.mkdir(parents=True, exist_ok=True)
    for name in names:
        target = destination/name
        temporary = target.with_suffix('.pending')
        shutil.copyfile(downloaded/name, temporary)
        temporary.replace(target)
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    prep = commands.add_parser('prepare')
    prep.add_argument('stage', type=Path)
    prep.add_argument('--cache', type=Path, default=Path.home()/'.cache/chatcarlo/b3')
    prep.add_argument('--pilot', type=Path, default=HERE/'j4_pilot.json')
    compile_only = commands.add_parser('smoke')
    compile_only.add_argument('stage', type=Path)
    compile_only.add_argument('work', type=Path)
    run = commands.add_parser('vm')
    run.add_argument('work', type=Path)
    get = commands.add_parser('collect')
    get.add_argument('stage', type=Path)
    get.add_argument('downloaded', type=Path)
    get.add_argument('--out', type=Path, default=HERE)
    args = parser.parse_args()
    if args.command == 'prepare':
        print(json.dumps(prepare(args.cache.resolve(), args.stage.resolve(), args.pilot.resolve()), indent=2))
        return 0
    if args.command == 'collect':
        return collect(args.stage, args.downloaded, args.out)
    import os
    import subprocess
    import sys

    work = args.work.resolve()
    if args.command == 'smoke':
        unpack(args.stage.resolve(), work)
        code = 'smoke'
    else:
        code = 'vm'
    # The outer command is launched with nohup on the VM. Import the staged
    # source tree in a fresh process so package paths all resolve inside it.
    command = [sys.executable, '-c', f'from {MODULE} import {code}; from pathlib import Path; raise SystemExit({code}(Path.cwd()))']
    return subprocess.call(command, cwd=work, stdin=subprocess.DEVNULL,
                           env=dict(os.environ, PYTHONPATH=str(work)))


if __name__ == '__main__':
    raise SystemExit(main())
