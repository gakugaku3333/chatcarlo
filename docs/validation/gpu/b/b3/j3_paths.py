"""J3: density similarity, confirmed interfaces and the step limit."""
import argparse
import tempfile

import numpy as np

from chatcarlo.gpu import free, therapy_inputs
from prototypes.mv_electron.fetch_materials_p8a import parse_composition
from prototypes.mv_electron.materials_p8a import write
from . import air_bundle, observe, paths


def air_density():
    # J3 is independent of the generated table. Read the archived NIST response
    # from P0, after checking the acquisition receipt's file digest.
    folder = air_bundle.ROOT/'docs/validation/mv/p0'
    manifest = air_bundle.read_json(folder/'manifest.json')
    source = folder/'data/air_composition.html'
    receipt = next(row for row in manifest['acquisition_records']['photon_fetch.json']['records']
                   if row['url'].endswith('compos.pl?matno='+air_bundle.MATNO))
    if air_bundle.sha(source) != receipt['sha256']:
        raise ValueError('P0 archived dry-air composition SHA256 mismatch')
    d = parse_composition(source.read_text(), 'air', air_bundle.NAME)
    return d['density_g_cm3'], air_bundle.sha(source)


def similarity(cpu, arrays):
    n, scale = 1000, 1000.
    base = paths.box_scene((12., 12., 12.), (0., 0., -10., 1., 2., 2., 100.))
    large = paths.box_scene((12000.,)*3, tuple(v if i == 3 else v*scale for i, v in enumerate(base.source)),
                            density=1/scale)
    grid = free.Grid((-12.,)*3, 3., (8, 8, 8))
    large_grid = free.Grid(tuple(v*scale for v in grid.low), grid.width*scale, grid.shape)
    accum = [np.zeros(grid.shape), np.zeros(grid.shape)]
    counts_equal, trace_equal = True, True
    max_e, max_x, max_x_ratio = 0., 0., 0.
    health_ok, worst_position = True, None
    for start in range(0, n, 25):
        a, b = [cpu.run(scene, g, arrays, 25, seed=paths.SEED, start=start, method=paths.METHOD, trace=True)
                for scene, g in ((base, grid), (large, large_grid))]
        health_ok &= all(paths.passed(paths.healthy(out)) for out in (a, b))
        counts_equal &= np.array_equal(a['counts'], b['counts'])
        for i in range(25):
            left, right = observe.rows(a, i), observe.rows(b, i)
            same_ids = np.array_equal(left[:, [0, 1, 2, 10, 11]], right[:, [0, 1, 2, 10, 11]])
            trace_equal &= same_ids
            if not same_ids or not len(left):
                continue
            de = abs(left[:, 9]-right[:, 9])
            energy = abs(left[:, 9])
            e_relative = np.divide(de, energy, out=np.where(de == 0, 0., np.inf), where=energy != 0)
            dx = abs(left[:, 3:6]-right[:, 3:6]/scale)
            max_e = max(max_e, float(e_relative.max()))
            max_x = max(max_x, float(dx.max()))
            ratios = dx/np.maximum(1., abs(left[:, 3:6]))
            row, axis = np.unravel_index(ratios.argmax(), ratios.shape)
            if ratios[row, axis] > max_x_ratio:
                max_x_ratio = float(ratios[row, axis])
                worst_position = dict(history=start+i, event_index=int(row), event=int(left[row, 0]),
                                      random_calls=int(left[row, 1]), axis=int(axis),
                                      base_cm=float(left[row, 3+axis]), scaled_cm=float(right[row, 3+axis]/scale))
        accum[0] += a['grid']
        accum[1] += b['grid']
    l1 = float(abs(accum[0]-accum[1]).sum()/accum[0].sum())
    passed = health_ok and counts_equal and trace_equal and max_e <= 1e-9 and max_x_ratio <= 1e-7 and l1 <= 1e-12
    return dict(passed=passed, histories=n, counts_equal=counts_equal, events_and_rng_equal=trace_equal,
                healthy=health_ok, max_energy_relative=max_e if np.isfinite(max_e) else None,
                max_position_cm=max_x, max_scaled_position_error=max_x_ratio, worst_position=worst_position, grid_L1_relative=l1)


def injected(particle, direction, n):
    state = np.zeros((n, 23))
    state[:, 2] = -direction*.001
    state[:, 5] = direction
    state[:, 6] = 1.
    if particle == 'electron':
        state[:, 7:9] = 1.
        state[:, 18] = 1.
        state[:, 19] = -1.
    return state


def boundaries(cpu, arrays, density):
    scene, grid = paths.interface(density, 1.)
    report = {}
    for particle, event in (('photon', 15), ('electron', 20)):
        for direction, (old, new) in ((1, (0, 4)), (-1, (4, 0))):
            count, max_distance, max_residual, failures, overflow = 0, 0., 0., 0, 0
            for start in range(0, 125, 25):
                out = cpu.run(scene, grid, arrays, 25, injected=injected(particle, direction, 25),
                              seed=paths.SEED, start=start, method=paths.METHOD, trace=True)
                health = paths.healthy(out)
                failures += health['failures']
                overflow += health['overflow']
                maximum = health['max_residual_MeV']
                max_residual = max(max_residual, maximum if maximum is not None else np.inf)
                for i in range(25):
                    cross = observe.crossings(observe.rows(out, i), event, old, new)
                    # The injected track's first material transition is at z=0.
                    if len(cross):
                        count += 1
                        max_distance = max(max_distance, float(abs(cross[0, 5])))
            report[f'{particle}_{old}_to_{new}'] = dict(
                passed=count >= (100 if particle == 'electron' else 1) and max_distance <= 1e-9
                and not failures and not overflow and max_residual <= 1e-12,
                count=count, interface_z_cm=0., max_interface_error_cm=max_distance,
                max_residual_MeV=max_residual if np.isfinite(max_residual) else None,
                failures=failures, overflow=overflow)
    return report


def step_limit(cpu, arrays, density):
    scene, grid = paths.interface(density, 1.)
    kwargs = dict(seed=paths.SEED, start=0, method=paths.METHOD,
                  injected=injected('electron', -1, 1), trace=True)
    limits = (10_000_000, 1, 0)
    flags = [int(cpu.run(scene, grid, arrays, 1, maxsteps=limit, **kwargs)['counts'][0, 2])
             for limit in limits]
    return dict(passed=flags == [0, 1, 1], step_limits=list(limits), failure_codes=flags,
                history=0, FREE_STEP_LIMIT=1)


def run():
    density, source_sha = air_density()
    materials, arrays, _, _, _ = therapy_inputs.load(paths.THERAPY, 'mohan4')
    with tempfile.TemporaryDirectory(prefix='b3-j3-') as tmp, observe.instrumented():
        cpu = free.CPU(tmp, [*materials, materials[0]], arrays, observe=True)
        similarity_results = {'60keV': similarity(cpu, paths.mono(arrays, .06)), '4MeV': similarity(cpu, paths.mono(arrays, 4.))}
        border = boundaries(cpu, arrays, density)
        limit = step_limit(cpu, arrays, density)
    passed = all(v['passed'] for v in (*similarity_results.values(), *border.values(), limit))
    return dict(passed=passed, seed=paths.SEED, method=paths.METHOD, density_g_cm3=density,
                composition_response_sha256=source_sha, build=cpu.build,
                J3a=similarity_results, J3b=border, J3c=limit)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    report = run()
    write(air_bundle.HERE/'j3.json', report)
    print('J3', 'pass' if report['passed'] else 'fail')
    return int(not report['passed'])


if __name__ == '__main__':
    raise SystemExit(main())
