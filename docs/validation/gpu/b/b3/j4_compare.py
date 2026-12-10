"""Streaming J4 comparison and local history-count estimation."""
import argparse
from collections import Counter
import math
from pathlib import Path
import tempfile
import time
from unittest.mock import patch

import numpy as np

from chatcarlo.gpu import free, therapy_inputs
from docs.validation.gpu.b.b0.worker import first_difference, rounding, RAYLEIGH
from prototypes.mv_electron.materials_p8a import write
from . import air_bundle, j3_paths, observe, paths

CHUNK = 25
LIMITS = {
    'air_4MeV': dict(air_photon=1000, air_charged=10_000),
    'interface_60keV': dict(water_to_air=100, air_to_water=100),
    'interface_4MV': dict(water_to_air=100, air_to_water=100),
}
PILOT = dict(air_4MeV=1000, interface_60keV=250_000, interface_4MV=50_000)
# Judgment change 6: per-history score comparison (one GPU launch per history) only
# for the first histories; events, health and crossings are still counted for all.
SCORE_LIMIT = dict(interface_60keV=25_000)


def cases(density, arrays):
    world = paths.box_scene((5000.,)*3, (0., 0., -5100., 1., 1., 1., 100.))
    air = paths.five_density(world, density, background=True)
    grid = free.Grid((-5000.,)*3, 2500., (4, 4, 4))
    return {
        'air_4MeV': (air, grid, paths.mono(arrays, 4.)),
        'interface_60keV': (*paths.interface(density, .003, span=10.), paths.mono(arrays, .06)),
        'interface_4MV': (*paths.interface(density, .2, span=10.), arrays),
    }


def event_counts(trace):
    kind, material = trace[:, 0], trace[:, 10]
    return dict(air_photon=int(np.count_nonzero((10 <= kind) & (kind <= 14) & (material == 4))),
                air_charged=int(np.count_nonzero((20 <= kind) & (kind <= 25) & (material == 4))),
                water_to_air=len(observe.crossings(trace, 20, 0, 4)),
                air_to_water=len(observe.crossings(trace, 20, 4, 0)))


def trace_match(left, right):
    difference = first_difference(left[:, :10], right[:, :10])
    overlap = min(len(left), len(right))
    mismatch = np.flatnonzero(np.any(left[:overlap, 10:] != right[:overlap, 10:], axis=1))
    if len(mismatch) and (difference is None or mismatch[0] <= difference['event_index']):
        return 'rejected'
    if difference is None:
        return 'matched'
    a, b = difference['cpu'], difference['other']
    if a is not None and b is not None:
        if a[0] == b[0] == RAYLEIGH:
            return 'rayleigh'
        if rounding(a, b):
            return 'rounding'
    return 'rejected'


def score_difference(cpu_grid, gpu_grid, cpu_total, gpu_total, cpu_outside, gpu_outside):
    delta = abs(cpu_grid-gpu_grid)
    tolerance = 1e-6*abs(cpu_grid)+1e-9*cpu_total
    passed = (np.isfinite(delta).all() and np.all(delta <= tolerance)
              and abs(cpu_total-gpu_total) <= 1e-9*abs(cpu_total)
              # Judgment change 5: outside is often rounding residue near 0 (1e-15 MeV).
              and abs(cpu_outside-gpu_outside) <= 1e-9*abs(cpu_outside)+1e-9*abs(cpu_total))
    return bool(passed), float(delta.max())


def verdict(matches, health, score_failures, events, limits):
    enough = all(events[side].get(key, 0) >= value
                 for side in ('cpu', 'gpu') for key, value in limits.items())
    numerical = (matches.get('matched', 0) > 0 and not matches.get('rejected', 0)
                 and not score_failures and all(paths.passed(item) for item in health.values()))
    return dict(passed=bool(numerical and enough), numerical_pass=bool(numerical), coverage_pass=enough)


def native_run(engine, case, n, start=0, **options):
    if options.get('trace') and isinstance(engine, free.CUDA):
        with patch.object(engine, 'cp', observe.CompactTraceTransfer(engine.cp)):
            return engine.run(*case, n, start=start, seed=paths.SEED, method=paths.METHOD, **options)
    return engine.run(*case, n, start=start, seed=paths.SEED, method=paths.METHOD, **options)


def accumulate(out, events, health):
    h = paths.healthy(out)
    for key in ('failures', 'overflow'):
        health[key] += h[key]
    key = 'max_residual_MeV'
    health[key] = max(health[key], h[key]) if health[key] is not None and h[key] is not None else None
    for i in range(len(out['counts'])):
        events.update(event_counts(observe.rows(out, i)))


def empty_health():
    return dict(failures=0, overflow=0, max_residual_MeV=0.)


def compare(cpu, gpu, case, n, limits, score_limit=None):
    health = {side: empty_health() for side in ('cpu', 'gpu')}
    events = {side: Counter() for side in health}
    matches = Counter()
    score_failures, max_voxel_delta = 0, 0.
    first_rejected = None
    before = time.monotonic()
    for start in range(0, n, CHUNK):
        count = min(CHUNK, n-start)
        left = native_run(cpu, case, count, start, individual=True, trace=True)
        right = native_run(gpu, case, count, start, trace=True)
        accumulate(left, events['cpu'], health['cpu'])
        accumulate(right, events['gpu'], health['gpu'])
        for i in range(count):
            a, b = observe.rows(left, i), observe.rows(right, i)
            match = trace_match(a, b)
            matches[match] += 1
            if match == 'rejected' and first_rejected is None:
                first_rejected = dict(history=start+i, difference=first_difference(a[:, :10], b[:, :10]),
                                      material_id_columns_equal=bool(np.array_equal(a[:, 10:], b[:, 10:])))
            if match != 'matched' or (score_limit is not None and start+i >= score_limit):
                continue
            if count == 1:
                individual = right
            elif not np.any(right['grid']) and right['ledger'][i, 1] == 0.:
                # All deposits enter the grid as nonnegative energies. An empty
                # batch grid and zero deposited energy give the individual zero grid.
                individual = right
            else:
                individual = native_run(gpu, case, 1, start+i)
            good, value = score_difference(left['grid'][i], individual['grid'], left['ledger'][i, 1],
                                           right['ledger'][i, 1], left['outside'][i], right['outside'][i])
            score_failures += int(not good)
            max_voxel_delta = max(max_voxel_delta, value)
    result = verdict(matches, health, score_failures, events, limits)
    return dict(result, histories=n, scored_histories=n if score_limit is None else min(n, score_limit), matches=dict(matches), first_rejected=first_rejected,
                score_failures=score_failures, max_voxel_delta_MeV=max_voxel_delta,
                events={key: dict(value) for key, value in events.items()}, health=health,
                seconds=time.monotonic()-before)


def estimate(cache, output, *, provisional=False):
    if provisional:
        materials, arrays, _, _, _ = therapy_inputs.load(paths.THERAPY, 'mohan4')
        density, composition = j3_paths.air_density()
        air = materials[0]
        hashes = dict(therapy=air_bundle.sha(paths.THERAPY/'manifest.json'), composition=composition)
    else:
        materials, air, density, arrays, hashes = paths.inputs(cache)
    reports = {}
    with tempfile.TemporaryDirectory(prefix='b3-pilot-') as tmp, observe.instrumented():
        cpu = free.CPU(tmp, [*materials, air], arrays, observe=True)
        for key, case in cases(density, arrays).items():
            n = PILOT[key]
            events, health = Counter(), empty_health()
            start_s = time.monotonic()
            for start in range(0, n, CHUNK):
                out = native_run(cpu, case, min(CHUNK, n-start), start, trace=True)
                accumulate(out, events, health)
            limits = LIMITS[key]
            recommendation = (math.ceil(1.5*max(limits[k]*n/events[k] for k in limits)/CHUNK)*CHUNK
                              if paths.passed(health) and all(events[k] for k in limits) else None)
            reports[key] = dict(histories=n, events=dict(events), health=health,
                                T4_histories=recommendation, seconds=time.monotonic()-start_s,
                                solids=case[0].solids.tolist(), source=case[0].source.tolist(),
                                rho=case[0].rho.tolist(), grid=case[1].pack().tolist())
    report = dict(provisional=provisional, seed=paths.SEED, method=paths.METHOD, bundle_hashes=hashes,
                  trace_build=cpu.build, cases=reports)
    write(output, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, default=air_bundle.CACHE)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--provisional-water', action='store_true')
    args = parser.parse_args()
    target = args.out or air_bundle.HERE/('j4_provisional.json' if args.provisional_water else 'j4_pilot.json')
    result = estimate(args.cache, target, provisional=args.provisional_water)
    print({key: case['T4_histories'] for key, case in result['cases'].items()})
    return int(any(case['T4_histories'] is None for case in result['cases'].values()))


if __name__ == '__main__':
    raise SystemExit(main())
