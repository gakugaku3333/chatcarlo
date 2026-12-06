"""C3 CPU gates: native coefficient probes and paired transport against 8786a8f."""
import argparse
import copy
import ctypes
import hashlib
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT))

from chatcarlo.gpu import bundle, core, g2_core
from chatcarlo.gpu.photon_totals import elements, photon_totals_table
from chatcarlo.gpu.source_host import sample_source_photons
from chatcarlo.scene import detector_from_scene, load_scene, validate_scene

BASELINE = '8786a8f'
N = 100_000
HIGH_Z = ('lead', 'iron', 'copper', 'lead_glass', 'bone', 'concrete')
EDGE_POINTS = {'iron': 7.112008696606988, 'copper': 8.978965911108844,
               'lead': 15.861023079305392}
CURVATURE = {'bone': 1, 'concrete': 1, 'lead_glass': 10}
KNOWN = {'water', 'air', 'aluminum', *HIGH_Z}
PHYSICAL = ('tables.npz', 'geometry.npz', 'spectrum.npz', 'source.json')


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def prepare_baseline(path, *, full=False):
    paths = ['chatcarlo', 'docs/validation/gpu/g2/run_gates.py',
             'docs/validation/gpu/g2/run_egs5_60kev.py'] if full else [
                 f'chatcarlo/gpu/{name}' for name in
                 (*core.SOURCES, '__init__.py', 'core.py', 'g2_core.py', 'g2_tables.py', 'physics_sets.py')]
    # The baseline predates C3-only files (photon_table.h); archive only what it has.
    present = set(subprocess.check_output(['git', 'ls-tree', '-r', '--name-only', BASELINE, *paths],
                                          cwd=ROOT, text=True).split())
    paths = [p for p in paths if p in present or any(f.startswith(p+'/') for f in present)]
    archive = subprocess.check_output(['git', 'archive', BASELINE, *paths], cwd=ROOT)
    path.mkdir(parents=True, exist_ok=True)
    subprocess.run(['tar', '-xf', '-', '-C', str(path)], input=archive, check=True)


def load_baseline(path):
    import importlib
    import types
    name = '_c3_before'
    package = types.ModuleType(name)
    package.__path__ = [str(path/'chatcarlo/gpu')]
    sys.modules[name] = package
    return importlib.import_module(name+'.core'), importlib.import_module(name+'.g2_core')


def native_identity(module, driver):
    flags = tuple(getattr(driver, 'cuda_options', module.CUDA_OPTIONS)) if driver.device == 'cuda' else module.CPU_FLAGS + getattr(
        driver, 'cpu_flags', driver.set_options + ('-DP5_RNG_PHILOX', '-DP5_FAULT=0'))
    sources = {k: bundle.sha(module.HERE/k) for k in module.SOURCES}
    if driver.device == 'cuda':
        sources['expanded_cuda'] = hashlib.sha256(module.cuda_source().encode()).hexdigest()
    return dict(sources=sources, flags=list(flags), flags_sha256=digest(flags))


def configs():
    from a1_speed import load_configs
    cfg, _ = load_configs(HERE/'a1_speed_configs.json')
    return cfg


def scenarios():
    result = {}
    for c in configs()['configurations']:
        scene = load_scene(str(ROOT/c['scene']))
        plane, _ = detector_from_scene(scene)
        result[c['id']] = (c, scene, plane)
    c = dict(result['g4'][0], id='hz', seed=20261206, source_seed=20261207)
    raw = load_scene(str(HERE/'c3_isolation/hz_materials_scene.yaml')).raw
    raw['source'].pop('kvp')
    raw['source']['spectrum'] = [dict(energy_keV=100., weight=1.)]
    scene = validate_scene(raw)
    result['hz'] = (c, scene, detector_from_scene(scene)[0])
    return result


def make_bundle(path, cfg, scene, plane):
    start = time.perf_counter()
    bundle.create(scene, plane, path, g2_tally=bool(cfg['grid']))
    loaded = bundle.load(path)
    if cfg.get('id') in ('g2b', 'g4') and loaded[3]['scene_sha256'] != cfg['scene_model_sha256']:
        raise ValueError('Registered scene model SHA256 differs')
    if loaded[-1]['files']['c3_totals.npz'] != bundle.sha(path/'c3_totals.npz'):
        raise ValueError('C3 table hash differs')
    return loaded, time.perf_counter() - start


def r1_scene():
    from a4u_s1_gate1 import inputs
    from chatcarlo.kernel import bake_scene_materials
    from chatcarlo.gpu.generate_photon_tables import material

    named = {'air', *HIGH_Z}
    scenes = [inputs(sid)[0] for sid in ('s1', 's2', 's3')]
    scenes += [scene for _, scene, _ in scenarios().values()]
    for scene in scenes:
        named.update(g['material'] for g in scene.raw['geometry'])
    names = sorted(named) + ['water_reversed']
    scene = copy.deepcopy(scenes[0].raw)
    scene['geometry'] = [dict(shape='box', material=name, center=[2*i, 0, 1],
                             size_cm=[1, 1, 1]) for i, name in enumerate(names[1:])]
    scene.pop('detector', None)
    if names[0] != 'air':
        raise ValueError('R1 expects air as background')
    # The reordered composition has no scene-material name. Build its photon
    # blob explicitly while keeping the same original physical water inputs.
    arrays = core.pack(bake_scene_materials([*names[:-1], 'water']))
    data = arrays['data']
    base = arrays['offsets'][20]
    pos = base + int(data[base + len(names)-1])
    ne = int(data[pos])
    headers = data[pos+2:pos+2+17*ne].reshape(ne, 17)
    data = np.r_[data[:pos], material(headers[::-1, 0], headers[::-1, 1])[0]]
    arrays.update(data=data, centers=np.array([g['center'] for g in scene['geometry']], float),
                  halves=np.full((len(names)-1, 3), .5),
                  materials=np.arange(1, len(names), dtype=np.int64), background=np.array(0),
                  world=np.array([0., 0., 0., 100., 100., 100.]), detector=np.array([]))
    return arrays, names


def material_table(arrays, m):
    p = arrays['c3_totals'][arrays['c3_offsets'][m]:]
    n, bins = map(int, p[:2])
    return p[4:4+n], p[4+n:4+2*n], p[4+2*n:4+2*n+bins], p[4+2*n+bins:4+3*n+bins-1]


def r1_points(arrays, m, name):
    logs, nodes, index, _ = material_table(arrays, m)
    x = np.linspace(logs[0], logs[-1], len(index)+1)
    # Include each elemental bracket midpoint even if a second element has
    # another knot between its two endpoints.
    midpoints = [(e[:-1] + e[1:])/2 for e, _, _ in elements(arrays, m)]
    midpoints = np.concatenate(midpoints)
    extras = np.r_[nodes, np.exp(x), midpoints[(midpoints >= 5.) & (midpoints <= 150.)],
                   np.exp(logs[:-1, None] + np.diff(logs)[:, None]*[.25, .5, .75]).ravel()]
    if name in EDGE_POINTS:
        extras = np.r_[extras, EDGE_POINTS[name]]
    return np.unique(np.r_[np.geomspace(5., 150., 400_000), extras,
                           np.nextafter(extras, -np.inf), np.nextafter(extras, np.inf)])


def probe(driver, name, m, values, width):
    values = np.ascontiguousarray(values, dtype=np.float64)
    a = driver.a
    out = np.empty((len(values), width))
    if driver.device == 'cpu':
        fn = getattr(driver.lib, name)
        fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
                       ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
        fn.restype = None
        fn(a['data'].ctypes.data, a['offsets'].ctypes.data, m,
           values.ctypes.data, len(values), out.ctypes.data)
    else:
        cp = driver.cp
        fn = driver.module.get_function(name+'_kernel')
        result = cp.empty_like(cp.asarray(out))
        fn(((len(values)+127)//128,), (128,),
           (driver.gpu['data'], driver.gpu['offsets'], np.int32(m),
            cp.asarray(values), np.int32(len(values)), result))
        out = cp.asnumpy(result)
    return out


def classification(a, b):
    return (np.array_equal(np.isfinite(a), np.isfinite(b))
            and np.array_equal(np.isnan(a), np.isnan(b))
            and np.array_equal(a == 0, b == 0)
            and not np.isinf(a).any() and not np.isinf(b).any())


def relative(a, b):
    a, b = np.broadcast_arrays(a, b)
    finite = np.isfinite(a) & (a != 0)
    return float(np.max(np.abs((b[finite] - a[finite])/a[finite]), initial=0.))


def fractions(a):
    sums = a.sum(axis=1)
    return np.column_stack((sums, a[:, 0]/sums, (a[:, 0]+a[:, 1])/sums))


def verify_coefficients(driver, arrays, names):
    reports = {}
    for m, name in enumerate(names):
        ne = len(list(elements(arrays, m)))
        width = 3+3*ne
        points = r1_points(arrays, m, name)
        result = dict(points=len(points), used_table=0, max_total_relative=[0.]*6,
                      max_weight_relative=0., max_probability_difference=0., status='pass')
        for start in range(0, len(points), 20_000):
            energy = points[start:start+20_000]
            rows = probe(driver, 'c3_table_probe', m, energy, 2*width+2)
            use = rows[:, -2] >= 0
            a, b = rows[:, :width], rows[:, width:2*width]
            if not classification(a, b) or not np.array_equal(a[~use], b[~use], equal_nan=True):
                result['status'] = 'fail'
            if name in EDGE_POINTS and np.any(energy == EDGE_POINTS[name]):
                result['edge_regression'] = dict(energy=EDGE_POINTS[name],
                                                 used_fallback=bool((~use)[energy == EDGE_POINTS[name]][0]))
                if not result['edge_regression']['used_fallback']:
                    result['status'] = 'fail'
            if not use.any():
                continue
            if np.any((rows[use, -1] < 0) | (rows[use, -1] > 1)):
                result['status'] = 'fail'
            result['used_table'] += int(use.sum())
            a, b = a[use], b[use]
            ca = np.column_stack((a[:, :3], fractions(a[:, :3])))
            cb = np.column_stack((b[:, :3], fractions(b[:, :3])))
            result['max_total_relative'] = [max(prev, relative(x, y)) for prev, x, y in
                                            zip(result['max_total_relative'], ca.T, cb.T)]
            wa, wb = a[:, 3:].reshape(-1, 3, ne), b[:, 3:].reshape(-1, 3, ne)
            result['max_weight_relative'] = max(result['max_weight_relative'], relative(wa, wb))
            prob_error = np.max(np.abs(wa/wa.sum(2, keepdims=True) - wb/wb.sum(2, keepdims=True)))
            result['max_probability_difference'] = max(result['max_probability_difference'], float(prob_error))
        if (not result['used_table'] or max(result['max_total_relative']) > 1e-6
                or result['max_weight_relative'] > 1e-12 or result['max_probability_difference'] > 1e-12):
            result['status'] = 'fail'
        reports[name] = result
    return reports


def seal_r1(path):
    arrays, names = r1_scene()
    diagnostics = []
    start = time.perf_counter()
    packed = photon_totals_table(arrays, diagnostics=diagnostics)
    seconds = time.perf_counter() - start
    np.savez(path, **arrays, c3_totals=packed['table'], c3_offsets=packed['offsets'])
    return names, dict(zip(names, diagnostics)), seconds


def synthetic_selection(arrays, m):
    a = dict(arrays, data=arrays['data'].copy())
    for (_, cross_sections, weight), target in zip(elements(a, m), (1., 3.)):
        for channel in cross_sections:
            channel[:] = target/weight
    table = photon_totals_table(a)
    return dict(a, c3_totals=table['table'], c3_offsets=table['offsets'])


def selection_cases(weights):
    for channel, values in enumerate(weights):
        bounds = np.cumsum(values)[:-1]/values.sum()
        seed = 4 if channel == 2 else 5
        for uniform in np.r_[0., bounds-1e-10, bounds+1e-10, np.nextafter(1., 0.)]:
            yield [60., channel, seed, uniform]


def r1(work, out):
    path = work/'r1.npz'
    names, stats, seconds = seal_r1(path)
    with np.load(path) as z:
        arrays = dict(z)
    driver = core.Core(arrays, build_dir=work/'build')
    reports = verify_coefficients(driver, arrays, names)
    bad_flags = {name: stats[name]['curvature'] for name in KNOWN
                 if stats[name]['curvature'] != CURVATURE.get(name, 0)}
    passed = not bad_flags and all(row['status'] == 'pass' for row in reports.values())
    write(out/'r1.json', dict(status='pass' if passed else 'fail', materials=reports, flags=stats,
                             bad_flags=bad_flags, table_build_s=seconds, inputs_sha256=bundle.sha(path),
                             c3_table_sha256=core.array_sha(arrays['c3_totals']),
                             c3_offsets_sha256=core.array_sha(arrays['c3_offsets']),
                             native=native_identity(core, driver)))
    return passed


def flagged_arrays(arrays):
    a = dict(arrays, c3_totals=arrays['c3_totals'].copy())
    for m in range(int(a['nm'])):
        material_table(a, m)[-1][:] = 1
    return a


def build_driver(module, grids, cfg, arrays, work, **kw):
    if cfg['grid']:
        return grids.Core(arrays, grid=grids.grid_from(cfg['grid']), build_dir=work, **kw)
    return module.Core(arrays, build_dir=work, **kw)


def read_totals(r, names):
    result = {f'i:{i}': int(v) for i, v in enumerate(r['i'].sum(axis=0))}
    result.update({f'endings:{i}': int(v) for i, v in enumerate(r['endings'])})
    result.update({f'deposit:{name}': float(v) for name, v in zip(names, r['deposits'])})
    result.update({k: float(r[k].sum()) for k in ('kerma', 'h10') if k in r})
    if 'images' in r:
        result.update(detector_count=int(r['images'][4].sum()),
                      detector_energy_keV=float(r['images'][5].sum()))
    return result


def exactly(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()


def r3(work, out):
    before, before_g2 = load_baseline(work/'before')
    records = {}
    keys = {}
    for name, (cfg, scene, plane) in scenarios().items():
        names = list(dict.fromkeys(['air', *(g['material'] for g in scene.raw['geometry'])]))
        integer = [*(f'i:{i}' for i in range(9)), *(f'endings:{i}' for i in range(3))]
        continuous = [f'deposit:{m}' for m in names]
        if cfg['grid']:
            continuous.extend(('kerma', 'h10'))
        if plane is not None:
            integer.append('detector_count')
            continuous.append('detector_energy_keV')
        keys[name] = dict(integer=integer, continuous=continuous)
    keyfile = out/'r3_keys.json'
    if keyfile.exists() and json.loads(keyfile.read_text()) != keys:
        raise ValueError('Registered R3 keys differ')
    write(keyfile, keys)

    for name, (cfg, scene, plane) in scenarios().items():
        path = work/name
        (arrays, source, spec, settings, manifest), entry_s = make_bundle(path, cfg, scene, plane)
        names = settings['material_names']
        legacy = build_driver(before, before_g2, cfg, arrays, work/'baseline-build')
        current = build_driver(core, g2_core, cfg, arrays, work/'build')
        all_flags = build_driver(core, g2_core, cfg, flagged_arrays(arrays), work/'build')
        if any(bundle.sha(path/k) != v for k, v in manifest['files'].items()):
            raise ValueError('R3 bundle changed')
        if not all(exactly(arrays[k], legacy.a[k]) for k in ('data', 'offsets', *core.GEOMETRY_INPUTS)):
            raise ValueError('R3 baseline physics and geometry inputs differ')
        if not all(exactly(legacy.a[k], current.a[k][:len(legacy.a[k])]) for k in ('data', 'offsets')):
            raise ValueError('R3 runtime photon inputs differ')
        source_input = sample_source_photons(source, N, np.random.default_rng(cfg['source_seed']), spec)
        kw = dict(seed=cfg['seed'], start=cfg['start'], fluorescence=settings['fluorescence'], record=True)
        a = legacy.run(*source_input, **kw)
        b = current.run(*source_input, **kw)
        small = tuple(v[:10_000].copy() for v in source_input)
        fallback_old = legacy.run(*small, **kw)
        fallback_new = all_flags.run(*small, **kw)
        byte_match = {k: exactly(v, fallback_new[k]) for k, v in fallback_old.items()}
        if set(fallback_old) != set(fallback_new):
            raise ValueError('R3 fallback keys differ')
        x, y = read_totals(a, names), read_totals(b, names)
        if set(x) != set(y) or set(x) != set(keys[name]['integer'] + keys[name]['continuous']):
            raise ValueError('R3 keys differ from registration')
        total = sum(a['deposits'])
        rows = {}
        for k, v in x.items():
            cutoff = 10_000 if k in keys[name]['integer'] else total*.01
            applies = v >= cutoff and (k not in keys[name]['integer'] or y[k] != 0)
            rel = abs(y[k]-v)/abs(v) if v else None
            rows[k] = dict(before=v, after=y[k], delta=y[k]-v, relative=rel, judged=bool(applies),
                           passed=bool(not applies or (rel is not None and rel <= .001)))
        traces = {}
        if name == 'hz':
            for m in HIGH_Z:
                box = next(g for g in scene.raw['geometry'] if g['material'] == m)
                target = np.array(box['center'], float)
                origin = target + [0., 0., max(1., box['size_cm'][2])]
                trace_kw = dict(kw, trace_capacity=256)
                trace = current.run(origin[None], np.array([[0., 0., -1.]]),
                                    np.array([100.]), **trace_kw)['trace']
                traces[m] = bool(np.any(trace[:, 4] == names.index(m)))
        passed = all(row['passed'] for row in rows.values()) and all(byte_match.values()) and all(traces.values())
        if name == 'g4':
            passed &= x['detector_count'] > 0 and y['detector_count'] > 0
        records[name] = dict(status='pass' if passed else 'fail', quantities=rows,
                             fallback_bytes=byte_match, high_z_trace=traces, entry_s=entry_s,
                             n_histories=N, fallback_histories=10_000, config=cfg,
                             bundle=bundle.sha(path/'manifest.json'),
                             c3_sha256=manifest['files']['c3_totals.npz'],
                             physical={k: manifest['files'][k] for k in PHYSICAL},
                             source_arrays=[core.array_sha(v) for v in source_input],
                             native={'before': native_identity(before, legacy),
                                     'after': native_identity(core, current)})
    passed = all(row['status'] == 'pass' for row in records.values())
    write(out/'r3.json', dict(status='pass' if passed else 'fail', scenes=records,
                             keys_sha256=bundle.sha(keyfile)))
    return passed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='chatcarlo-c3-gate-') as path:
        work = Path(path)
        prepare_baseline(work/'before')
        if not r1(work, out):
            print('R1 fail', flush=True)
            return 1
        print('R1 pass', flush=True)
        if not r3(work, out):
            print('R3 fail', flush=True)
            return 1
        print('R3 pass', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
