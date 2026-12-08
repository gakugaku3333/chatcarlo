"""Run the registered B0 GPU checks on a staged VM. CPU mode exercises staging and collection."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
import tempfile

import numpy as np

from chatcarlo.gpu import free, therapy, therapy_bundle, therapy_inputs


ENERGIES = (60, 4000)


def load_inputs(path):
    materials, mv, field, _, _ = therapy_inputs.load(path, 'mohan4')
    # A4u a4_egs.mono_edges(60), in MeV. Keep the B0 worker independent of
    # prototype/EGS files that the a4_egs module imports on module load.
    mono = {**mv, 'edges': np.array([.0599, .0601]), 'cum': np.array([1.]), 'sizes': mv['sizes'].copy()}
    mono['sizes'][-1] = 1
    return materials, {60: mono, 4000: mv}, field


def first_difference(left, right):
    n = min(len(left), len(right))
    a, b = left[:n], right[:n]
    close = (np.isfinite(a) & np.isfinite(b) &
             (np.abs(a-b) <= np.array([0., 0., 0., 1e-12, 1e-12, 1e-12, 1e-12, 1e-12, 1e-12, 0.])
              + np.abs(a)*np.array([0., 0., 0., 1e-12, 1e-12, 1e-12, 1e-12, 1e-12, 1e-12, 1e-12])))
    mismatch = np.flatnonzero(~close.all(axis=1))
    if not len(mismatch) and len(left) == len(right):
        return None
    i = int(mismatch[0]) if len(mismatch) else n
    return dict(event_index=i, cpu=left[i].tolist() if i < len(left) else None,
                other=right[i].tolist() if i < len(right) else None)


def traces(result, j):
    n = result['counts'][j, 1]
    if not 0 <= n <= free.TRACE_CAPACITY:
        raise ValueError(f'trace overflow: row {j}, events {n}')
    return result['trace'][j, :n]


def records():
    rng = np.random.default_rng(20261208)
    p = rng.uniform((-16, -16, -1), (16, 16, 41), size=(10000, 3))
    end = p+rng.uniform(-3, 3, size=p.shape)
    return np.column_stack((p, end, rng.random(len(p)), np.arange(len(p)) % 2))


def differences(reference, candidate, total, relative):
    delta = np.abs(reference-candidate)
    tol = relative*np.abs(reference)+1e-9*total
    index = np.unravel_index(np.argmax(delta), delta.shape)
    return dict(max_abs_MeV=float(delta[index]), voxel=[int(x) for x in index],
                max_abs_center_cm=[float(x+.5)*.5+b for x, b in zip(index, (-15., -15., 0.))],
                failed_voxels=int(np.count_nonzero(~np.isfinite(delta) | (delta>tol))))


def compare_grids(cpu, gpu, scene, grid, arrays, method, n):
    right = gpu.run(scene, grid, arrays, n, method=method)
    a, total, outside = np.zeros(grid.shape), 0., 0.
    same, failed, over = (np.zeros(n, dtype=bool) for _ in range(3))
    for start in range(0, n, 16):
        stop = min(start+16, n)
        rows = slice(start, stop)
        left = cpu.run(scene, grid, arrays, stop-start, method=method, individual=True, start=start)
        counts = right['counts'][rows]
        select = np.all(left['counts'][:, :2] == counts[:, :2], axis=1)
        same[rows] = select
        failed[rows] = (left['counts'][:, 2] != 0) | (counts[:, 2] != 0)
        over[rows] = (left['counts'][:, 1] > free.TRACE_CAPACITY) | (counts[:, 1] > free.TRACE_CAPACITY)
        a += left['grid'][select].sum(axis=0)
        total += float(left['ledger'][select, 1].sum())
        outside += float(left['outside'][select].sum())
    ids = np.flatnonzero(same)
    missing = {}
    for j in np.flatnonzero(~same):
        hid = int(j)
        if over[j]:
            missing[hid] = dict(trace_overflow=True)
            continue
        args = (scene, grid, arrays, 1)
        a = cpu.run(*args, method=method, start=hid, trace=True)
        b = gpu.run(*args, method=method, start=hid, trace=True)
        missing[hid] = first_difference(traces(a, 0), traces(b, 0))
        if missing[hid] is None:
            missing[hid] = dict(final_cpu_calls=int(a['counts'][0, 0]), final_gpu_calls=int(b['counts'][0, 0]))
    if len(ids):
        chosen = right if len(ids) == n else gpu.run(scene, grid, arrays, len(ids), method=method, ids=ids)
        b, btotal, boutside = chosen['grid'], float(chosen['ledger'][:, 1].sum()), float(chosen['outside'].sum())
    else:
        b, btotal, boutside = np.zeros(grid.shape), 0., 0.
    diff = differences(a, b, total, 1e-6)
    diff.update(matching=int(same.sum()), histories=n, first_differences=missing,
                failures=int(failed.sum()), overflows=int(over.sum()), cpu_total_MeV=total,
                gpu_total_MeV=btotal, cpu_outside_MeV=outside, gpu_outside_MeV=boutside)
    diff['pass'] = bool(same.mean() >= .99 and not failed.any() and not over.any() and not diff['failed_voxels']
                        and abs(total-btotal) <= 1e-9*abs(total)
                        and abs(outside-boutside) <= 1e-9*abs(outside))
    return diff


def measure(run):
    run()  # Warm up the same kernel and scoring path measured below.
    values = [run()['kernel_s'] for _ in range(3)]
    return dict(seconds=values, median_s=median(values))


def timing(cp, materials, spectra, field):
    from chatcarlo.gpu.therapy_cuda import T4

    engines = {energy: free.CUDA(cp, materials, arrays) for energy, arrays in spectra.items()}
    grid = free.scoring_grid()
    n = 10**6
    mixed = {energy: {method: measure(lambda: engines[energy].run(
        free.mixed(), grid, arrays, n, method=method, timing=True))
        for method in (1, 2)} for energy, arrays in spectra.items()}
    selected = 2 if all(r[2]['median_s'] <= 1.02*r[1]['median_s'] for r in mixed.values()) else 1
    slab = {}
    for energy, arrays in spectra.items():
        engine = T4(cp, materials, arrays, fg=field, half=(5., 5.))
        frozen = measure(lambda: engine.run(n, free.SEED))
        candidate = measure(lambda: engines[energy].run(
            free.slab(), free.scoring_grid(30), arrays, n, method=selected, timing=True))
        slab[energy] = dict(frozen=frozen, free=candidate,
                            ratio=candidate['median_s']/frozen['median_s'])
    return dict(histories=n, seed=free.SEED, build={k: v.build for k, v in engines.items()},
                slab_source_sha256=hashlib.sha256(therapy.cuda_source().encode()).hexdigest(),
                selected=selected, mixed=mixed, slab=slab,
                scores='Free 0.5 cm 3D grid, t2 P7 scoring', stop=any(r['ratio']>=10. for r in slab.values()))


def write_result(folder, name, report):
    path = folder/name
    pending = path.with_suffix('.pending')
    pending.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    pending.replace(path)


def run(bundle, out, device, compile_only=False):
    out.mkdir(parents=True, exist_ok=True)
    expected = therapy_bundle.sha(bundle/'manifest.json')
    materials, spectra, field = load_inputs(bundle)
    with tempfile.TemporaryDirectory() as work:
        cpu = free.CPU(work, materials, spectra[60], observe=True)
        grid, scene = free.scoring_grid(), free.mixed()
        rows = records()
        base, base_outside = cpu.score(grid, rows)
        report = dict(device=device, seed=free.SEED, manifest_sha256=expected, cpu_build=cpu.build,
                      spectra_sha256={e: hashlib.sha256(a['edges'].tobytes()+a['cum'].tobytes()).hexdigest()
                                      for e, a in spectra.items()},
                      comparison=dict(grid='abs(delta) <= 1e-6*abs(cpu voxel) + 1e-9*total MeV',
                                      grid_only='abs(delta) <= 1e-9*total MeV',
                                      ledger='relative 1e-9', matching_fraction=.99),
                      grid_spec=grid.pack().tolist(), objects=scene.solids.tolist(), source=scene.source.tolist(),
                      density=scene.rho.tolist())
        if device == 'cpu':
            # Direct execution in the staged VM with the real CPU twin.
            preview = cpu.run(scene, grid, spectra[60], 8, method=2)
            report.update(status='fake-vm', histories=8, total_MeV=float(preview['ledger'][:, 1].sum()),
                          outside_MeV=float(preview['outside'].sum()), failures=int(np.count_nonzero(preview['counts'][:, 2])))
            write_result(out, 'comparison.json', report)
            return 0 if report['failures'] == 0 else 1

        import cupy as cp
        from chatcarlo.gpu.therapy_cuda import T4

        report['gpu'] = cp.cuda.runtime.getDeviceProperties(0)['name'].decode()
        if 'T4' not in report['gpu']:
            raise RuntimeError(f"B0 requires T4, got {report['gpu']}")
        # Compile all added entry points before any production-size run.
        plain = free.CUDA(cp, materials, spectra[60])
        observed = free.CUDA(cp, materials, spectra[60], observe=True)
        stock = T4(cp, materials, spectra[60], fg=field, half=(5., 5.))
        report['cuda'] = dict(observed=observed.build, plain=plain.build,
                              slab_options=list(stock.kernel.options))
        write_result(out, 'compile.json', report)
        if compile_only:
            return 0

        got, gpu_outside = observed.score(grid, rows)
        score = differences(base, got, float(rows[:, 6].sum()), 0.)
        score.update(cpu_total_MeV=float(base.sum()+base_outside), gpu_total_MeV=float(got.sum()+gpu_outside),
                     cpu_outside_MeV=base_outside, gpu_outside_MeV=gpu_outside)
        score['pass'] = bool(score['failed_voxels']==0 and abs(base_outside-gpu_outside)<=1e-9*rows[:, 6].sum())
        report['fixed_score'] = score
        report['transport'] = {energy: {method: compare_grids(cpu, observed, scene, grid, arrays, method, 1000)
                                        for method in (1, 2)} for energy, arrays in spectra.items()}
        passed = score['pass'] and all(value['pass'] for case in report['transport'].values() for value in case.values())
        report['status'] = 'pass' if passed else 'stop'
        write_result(out, 'comparison.json', report)
        if not passed:
            return 1
        speed = timing(cp, materials, spectra, field)
        write_result(out, 'timing.json', speed)
        return int(speed['stop'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--compile-only', action='store_true')
    args = parser.parse_args()
    return run(args.bundle, args.out, args.device, args.compile_only)


if __name__ == '__main__':
    raise SystemExit(main())
