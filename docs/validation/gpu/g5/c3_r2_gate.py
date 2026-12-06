"""R2 statistical regression against the permanent NumPy reference."""
import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

from a4u_gates import DIVERGENT
from a4u_s1_gate1 import collect, inputs, run_transport
from chatcarlo.gpu import bundle, core, validation

HERE = Path(__file__).resolve().parent
N = 1_000_000
BATCH = 200_000
SOURCES = ('transport.py', 'kernel.py', 'physics.py', 'geometry.py',
           'source.py', 'spectrum.py', 'materials.py', 'detector.py', 'tally.py')


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def judge(reference, twin, frozen, offset):
    if set(reference) != set(twin) or set(reference) != set(frozen):
        raise ValueError('R2 quantity keys differ from H3a')
    report = validation.independent_judge(reference, twin)
    quantities = report['quantities']
    invalid = []
    borders = {}
    zs = []
    for key, item in quantities.items():
        if not offset and item['reference_mean'] != frozen[key]['reference_mean']:
            invalid.append(key + ': H3a reference mean differs')
        if item['status'] == 'fail' or (item['z'] is not None and not np.isfinite(item['z'])):
            invalid.append(key + ': invalid observations')
        if key in DIVERGENT:
            continue
        z = item['z']
        if z is not None:
            zs.append(z)
            if abs(z) > 3:
                borders[key] = z
    status = 'fail' if invalid or borders else 'pass'
    if not invalid and not offset and len(borders) == 1 and max(map(abs, borders.values())) <= 3.5:
        status = 'retry'
    return dict(status=status, K=len(zs), max_abs_z=max(map(abs, zs)),
                sum_z2_over_K=float(np.mean(np.square(zs))), outside=borders,
                invalid=invalid, d13=sorted(DIVERGENT), quantities=quantities)


def calculate(out, offset, frozen):
    reference = {}
    twin = {}
    reference_sources = {k: bundle.sha(ROOT/'chatcarlo'/k) for k in SOURCES}
    for sid in ('s1', 's2', 's3'):
        scene, plane, sha = inputs(sid)
        with tempfile.TemporaryDirectory(prefix='chatcarlo-c3-r2-') as temp:
            bundle.create(scene, plane, temp)
            arrays, _, _, _, manifest = bundle.load(temp)
            driver = core.Core(arrays, build_dir=Path(temp)/'build')
            native = dict(sources={k: bundle.sha(core.HERE/k) for k in core.SOURCES},
                          flags=core.CPU_FLAGS + driver.cpu_flags)
            if any(manifest['files'][k] != v for k, v in native['sources'].items()):
                raise ValueError('R2 sealed and compiled native sources differ')
            native['flags'] = list(native['flags'])
            native['flags_sha256'] = hashlib.sha256(json.dumps(native['flags']).encode()).hexdigest()
        for i in range(10):
            for engine, acc, seed in (('numpy', reference, 5000+i+offset),
                                      ('gpu', twin, 6000+i+offset)):
                source_seed = 7000+i+offset if engine == 'gpu' else None
                identity = dict(scene=sid, scene_sha256=sha, bundle=manifest,
                                c3_sha256=manifest['files']['c3_totals.npz'],
                                reference_sources=reference_sources, native=native,
                                n_histories=N, batch_size=BATCH, seed=seed,
                                source_seed=source_seed, engine=engine, n_workers=4 if engine == 'numpy' else 1)
                path = out/f'{offset:04d}_{sid}_{engine}_{i:02d}.json'
                if not path.exists():
                    kw = dict(n_histories=N, batch_size=BATCH, seed=seed, detector=plane,
                              track_uncertainty=True, engine=engine, n_workers=identity['n_workers'])
                    if engine == 'gpu':
                        kw.update(gpu_device='cpu', source_seed=source_seed)
                    result = run_transport(scene, **kw)
                    if engine == 'gpu' and result.gpu_metadata['bundle'] != manifest:
                        raise ValueError('R2 actual GPU bundle differs')
                    if result.n_histories != N:
                        raise ValueError('R2 actual history count differs')
                    write(path, dict(identity=identity, quantities=collect(result, sid, N)))
                row = json.loads(path.read_text())
                if row['identity'] != identity:
                    raise ValueError(f'R2 input mismatch in {path.name}')
                expected = {key.split(':', 1)[1] for key in frozen if key.startswith(sid + ':')}
                if set(row['quantities']) != expected:
                    raise ValueError(f'R2 incomplete quantities in {path.name}')
                for key, value in row['quantities'].items():
                    acc.setdefault(f'{sid}:{key}', []).append(value)
                print(path.name, flush=True)
    return dict(judge(reference, twin, frozen, offset), seed_offset=offset)


def gate(out):
    out.mkdir(parents=True, exist_ok=True)
    frozen = json.loads((HERE/'a4u_h3a_gate1.json').read_text())['quantities']
    first = calculate(out, 0, frozen)
    write(out/'initial.json', first)
    attempts = [first]
    if first['status'] == 'retry':
        attempts.append(calculate(out, 1000, frozen))
    final = dict(attempts[-1], attempts=attempts)
    write(out/'r2.json', final)
    print({k: final[k] for k in ('status', 'K', 'max_abs_z', 'outside', 'invalid')})
    return final['status'] == 'pass'


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    sys.exit(not gate(parser.parse_args().out))
