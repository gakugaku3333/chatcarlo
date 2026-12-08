"""Score one staged B1 job and persist only compact, checked batch data."""
import argparse
from pathlib import Path
import tempfile
from time import monotonic

import numpy as np

from chatcarlo.gpu import free
from docs.validation.gpu.g5.a4u_h4_gate import array_hash
from . import adapt, regions, registration
from ..b0.worker import write_result


def check_health(health, slab):
    if not np.isfinite(list(health.values())).all():
        raise ValueError('nonfinite B1 health summary')
    if health['unresolved'] or health['abnormal']:
        raise ValueError('unresolved history or abnormal exit')
    if health['max_residual_MeV'] > 1e-9:
        raise ValueError('per-history energy balance')
    if abs(health['grid_MeV'] + health['outside_MeV'] - health['deposited_MeV']) > 1e-9 * health['deposited_MeV']:
        raise ValueError('batch grid energy balance')
    if slab and health['side_exits']:
        raise ValueError('slab lateral escape')


def batch_health(result, grid, n, slab):
    ledger, counts, values, outside = (result[k] for k in ('ledger', 'counts', 'grid', 'outside'))
    if (ledger.shape != (n, 7) or counts.shape != (n, 5) or values.shape != grid.shape or outside.shape != (n,)
            or not all(np.isfinite(a).all() for a in (ledger, counts, values, outside))):
        raise ValueError('invalid shape or nonfinite B1 native output')
    if (values < 0).any() or (outside < 0).any():
        raise ValueError('negative B1 deposition')
    residual = ledger[:, 0] - ledger[:, 1] - ledger[:, 2] - ledger[:, 3] - ledger[:, 4]
    health = dict(unresolved=int(np.count_nonzero(ledger[:, 3])),
                  abnormal=int(np.count_nonzero(counts[:, 2])),
                  side_exits=int(np.count_nonzero(counts[:, 4])),
                  max_residual_MeV=float(max(np.abs(residual).max(), np.abs(ledger[:, 6]).max())),
                  grid_MeV=float(values.sum()), outside_MeV=float(outside.sum()),
                  deposited_MeV=float(ledger[:, 1].sum()))
    check_health(health, slab)
    return health


def compact(job, grid, health, count, masks):
    if job == 'p7':
        return adapt.p7(grid, count)
    if job == 'axis_60':
        return adapt.axis_60(grid, count)
    return regions.batch(grid, health['deposited_MeV'], health['outside_MeV'], count, masks)


def score_hashes(arrays):
    return {key: array_hash(value) for key, value in arrays.items()}


def run_batches(cond, reg, out, transport):
    job = cond['job']
    _, grid, _ = registration.geometry(job)
    mixed = job.startswith('mixed_')
    masks = registration.verified_masks(reg) if mixed else None
    totals = free.BatchScores(grid) if mixed else None
    hits = np.zeros(grid.shape, dtype=np.uint16) if mixed else None
    records, scores = [], []
    start = monotonic()
    for identity in registration.identities(cond):
        result = transport(identity)
        health = batch_health(result, grid, identity['count'], not mixed)
        values = compact(job, result['grid'], health, identity['count'], masks)
        records.append(dict(identity=identity, health=health, arrays=score_hashes(values)))
        scores.append(values)
        if mixed:
            totals.add(result)
            hits += result['grid'] > 0
        del result
    arrays = {key: np.stack([row[key] for row in scores]) for key in scores[0]}
    if mixed:
        arrays.update(sum=totals.sum, sum2=totals.sum2, contributing=hits)
    np.savez_compressed(out / 'scores.npz', **arrays)
    write_result(out, 'batches.json', dict(condition=cond, batches=records,
                                         arrays=score_hashes(arrays), seconds=monotonic()-start))


def fake_transport(job):
    """Deterministic deposits for the VM integration test without particle histories."""
    _, spec, _ = registration.geometry(job)
    grid = np.zeros(spec.shape)
    outside = 0.
    if job == 'p7':
        grid[60:100, 60:100, :] = 1e-6
    elif job == 'axis_60':
        grid[0, 1, :15] = .001
    else:
        grid.fill(1e-8)
        outside = .001
    deposited = grid.sum() + outside
    result = dict(grid=grid, outside=np.array([outside]), counts=np.zeros((1, 5), dtype=np.int64),
                  ledger=np.array([[deposited, deposited, 0, 0, 0, 0, 0]]))
    return lambda identity: result


def run(reg, job, phase, bundle, out):
    cond = registration.condition(job, reg, phase)
    if phase == 'fake':
        run_batches(cond, reg, out, fake_transport(job))
        return
    materials, spectra = registration.load_bundle(bundle, reg)
    scene, grid, energy = registration.geometry(job)
    arrays = spectra[energy]
    with tempfile.TemporaryDirectory() as work:
        if cond['backend'] == 'cpu':
            engine = free.CPU(work, materials, arrays)
        else:
            import cupy as cp

            device = cp.cuda.runtime.getDeviceProperties(0)['name'].decode()
            if 'T4' not in device:
                raise ValueError(f'B1 requires T4, got {device}')
            engine = free.CUDA(cp, materials, arrays)
        if engine.build['source_sha256'] != cond['native_source_sha256']:
            raise ValueError('B1 native build SHA256 mismatch')

        def transport(identity):
            return engine.run(scene, grid, arrays, identity['count'], method=cond['method'],
                              seed=identity['seed'], start=identity['start'])

        run_batches(cond, reg, out, transport)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('job', choices=registration.JOBS)
    parser.add_argument('phase', choices=('fake', 'timing', 'main'))
    parser.add_argument('bundle', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    run(registration.read(), args.job, args.phase, args.bundle, args.out)


if __name__ == '__main__':
    main()
