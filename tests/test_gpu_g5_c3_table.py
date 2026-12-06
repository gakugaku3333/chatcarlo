"""C3 sealed table, native probes, interaction trace, and approval contracts."""
import ctypes
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from chatcarlo.gpu import approval, bundle, colab_driver, condition, core
from chatcarlo.gpu.generate_photon_tables import element
from chatcarlo.gpu.photon_totals import elements, photon_totals_table
from chatcarlo.scene import load_scene

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'docs/validation/gpu/g5'))
import c3_gate as gate


def with_table(a, **kw):
    values = photon_totals_table(a, **kw)
    return dict(a, c3_totals=values['table'], c3_offsets=values['offsets'])


@pytest.fixture(scope='module')
def materials(tmp_path_factory):
    a, names = gate.r1_scene()
    stats = []
    a = with_table(a, diagnostics=stats)
    path = tmp_path_factory.mktemp('c3-native')
    return a, names, stats, core.Core(a, build_dir=path), path


def test_c3_bounds_and_flagged_edges(materials):
    a, names, stats, driver, _ = materials
    for name, z in [('concrete', 26), ('iron', 26)]:
        m = names.index(name)
        logs, nodes, index, flags = gate.material_table(a, m)
        iron = element(z)[0]
        k_edge = element(z)[3][0]
        # The xraylib jump is slightly displaced from its nominal edge.
        mid = gate.EDGE_POINTS['iron']
        j = np.searchsorted(iron, mid)
        lo, hi = iron[j-1:j+1]
        assert abs(mid-k_edge) < 1e-4
        k = np.searchsorted(nodes, lo)
        assert nodes[k+1] == hi and flags[k] == 1
        assert stats[m]['curvature'] == (1 if name == 'concrete' else 0)
        assert index.size == 4096 and len(set(index)) < len(index)  # empty buckets
    m = names.index('aluminum')
    logs, nodes, index, _ = gate.material_table(a, m)
    edges = np.exp(np.linspace(logs[0], logs[-1], len(index)+1))[1:-1]
    knots = np.r_[5., nodes[1:-1], 150., edges]
    points = np.r_[np.nextafter(knots, -np.inf), knots, np.nextafter(knots, np.inf)]
    rows = gate.probe(driver, 'c3_table_probe', m, points, 14)
    k, u = rows[:, -2:].T
    assert np.all((u >= 0) & (u <= 1))
    assert k[0] == k[2*len(knots)+len(nodes)-1] == -1
    assert k[len(knots)] == 0 and k[len(knots)+len(nodes)-1] == len(nodes)-2
    use = k >= 0
    assert np.all((nodes[k[use].astype(int)] <= points[use]) &
                  (points[use] <= nodes[k[use].astype(int)+1]))
    assert gate.relative(rows[:, :6], rows[:, 6:12]) <= 1e-12


def test_c3_alternating_flags_and_invalid_channels(materials):
    a, names, _, _, path = materials
    m = names.index('aluminum')
    a = dict(a, c3_totals=a['c3_totals'].copy())
    _, nodes, _, flags = gate.material_table(a, m)
    flags[:4] = [0, 1, 0, 1]
    values = np.sqrt(nodes[:4]*nodes[1:5])
    driver = core.Core(a, build_dir=path)
    rows = gate.probe(driver, 'c3_table_probe', m, values, 14)
    assert rows[:, -2].tolist() == [0, -1, 2, -1]

    a = dict(a, data=a['data'].copy())
    energies, cross_sections, _ = next(elements(a, m))
    cross_sections[1][2] = 0
    start = a['offsets'][20] + int(a['data'][a['offsets'][20]+m])
    upper = start + int(a['data'][start+1])
    a['data'][upper+1+2] = 110.
    a = with_table(a)
    driver = core.Core(a, build_dir=path)
    rows = gate.probe(driver, 'c3_table_probe', m, [energies[2], 120., 150.], 14)
    assert rows[:, -2].tolist() == [-1, -1, -1]
    assert rows[0, 1] == rows[0, 7] == 0.
    assert np.isnan(rows[1:, [2, 8]]).all()
    assert np.isfinite(rows[1:, [0, 1, 6, 7]]).all()


def test_c3_selection_and_sampling(materials):
    a, names, _, driver, path = materials
    for name in ('water', 'water_reversed', 'lead'):
        m = names.index(name)
        ne = len(list(elements(a, m)))
        cases = gate.probe(driver, 'c3_table_probe', m, [60.], 8+6*ne)
        probes = np.array(list(gate.selection_cases(cases[0, 3:3+3*ne].reshape(3, ne))))
        rows = gate.probe(driver, 'c3_selection_probe', m, probes, 14)
        assert np.all(rows[:, 4] >= 0)
        assert np.array_equal(rows[:, 0], rows[:, 1])
        assert np.array_equal(rows[:, 11], rows[:, 13])
        assert np.all(rows[:, [2, 3, 12]] == 1)
        np.testing.assert_array_equal(rows[:, 5:7], rows[:, 7:9])
        np.testing.assert_array_equal(rows[:, 9], rows[:, 10])
        assert np.any(rows[probes[:, 1] == 1, 9] > 4)
        if name in ('water', 'water_reversed'):
            assert np.any(rows[probes[:, 1] == 2, 9] > 3)

    # Fixed boundary of a synthetic two-element mixture, well away from the
    # reaction table knots. The values are exact powers of two.
    m = names.index('water')
    synthetic = gate.synthetic_selection(a, m)
    twin = core.Core(synthetic, build_dir=path)
    x = [[60., channel, 5, u] for channel in range(3) for u in (.25-1e-10, .25+1e-10)]
    rows = gate.probe(twin, 'c3_selection_probe', m, x, 14)
    np.testing.assert_array_equal(rows[:, 11], [0, 1]*3)
    np.testing.assert_array_equal(rows[:, 13], rows[:, 11])
    assert np.all(rows[:, 12] == 1)


def test_c3_rayleigh_wrapper_matches_frozen_library(materials, tmp_path):
    a, names, _, driver, _ = materials
    gate.prepare_baseline(tmp_path)
    root = tmp_path/'chatcarlo/gpu'
    source = root/'rayleigh.cpp'
    source.write_text('''
#define G5_PHOTON_LOCAL
#include "photon_physics.h"
extern "C" void frozen(const double *a,const long long *o,int m,
                       double e,uint64_t seed,double *out) {
    G1Tables t={a,o,0,0,0};RngState s;rng_init(&s,seed,0);
    out[0]=g5_rayleigh(g1_photons(&t,m),e,&s);out[1]=s.calls;
}
''')
    lib = tmp_path/'rayleigh.so'
    compiler = core.shutil.which('clang++') or core.shutil.which('g++')
    subprocess.run([compiler, *core.CPU_FLAGS, '-DP5_RNG_PHILOX', str(source), '-o', str(lib)], check=True)
    fn = ctypes.CDLL(str(lib)).frozen
    fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_double,
                   ctypes.c_uint64, ctypes.c_void_p]
    fn.restype = None
    m = names.index('water')
    probes = [[60., 2., seed, .5] for seed in (1, 5, 9)]
    got = gate.probe(driver, 'c3_selection_probe', m, probes, 14)
    for (_, _, seed, _), row in zip(probes, got):
        out = np.empty(2)
        fn(a['data'].ctypes.data, a['offsets'].ctypes.data, m, 60., seed, out.ctypes.data)
        assert gate.exactly(out, row[[7, 10]])


def test_c3_interaction_interval_reuse(materials):
    a, names, _, _, path = materials
    a = dict(a, centers=np.array([[0., 0., 2.], [0., 0., 8.]]),
             halves=np.array([[10., 10., 1.], [10., 10., 5.]]),
             materials=np.array([names.index('water'), names.index('lead')], np.int64))
    tracer = core.Core(a, build_dir=path, _test_c3_trace=True)
    observed = set()
    for seed in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16):
        trace = tracer.run(np.array([[0., 0., 0.]]), np.array([[0., 0., 1.]]),
                           np.array([100.]), seed=seed, trace_capacity=128)['trace']
        for step, mat, energy, k, used, reaction, secondary, _ in trace:
            m = int(mat)
            ne = len(list(elements(a, m)))
            row = gate.probe(tracer, 'c3_table_probe', m, [energy], 8+6*ne)[0]
            assert k == row[-2] and used == (k >= 0)
            if step > 0 and m != names.index('air'):
                observed.add('boundary')
            if not secondary and energy < 100.:
                observed.add('compton energy')
            if secondary:
                observed.add('secondary')
    assert observed == {'boundary', 'compton energy', 'secondary'}


def test_c3_sealed_bundle_and_resume(tmp_path):
    scene = load_scene(str(gate.ROOT/'docs/validation/gpu/g1/scenes/s1.yaml'))
    path = tmp_path/'bundle'
    manifest = bundle.create(scene, None, path)
    original = (path/'c3_totals.npz').read_bytes()
    bundle.create(scene, None, tmp_path/'second')
    assert (tmp_path/'second/c3_totals.npz').read_bytes() == original
    a, *_ = bundle.load(path)
    with pytest.raises(ValueError, match='C3 totals missing'):
        core.Core({k: v for k, v in a.items() if not k.startswith('c3_')})
    job = dict(mode='batches', seed=71, source_seed=72, n_histories=41, batch_size=20, device='cpu')
    output = tmp_path/'results'
    job_path = tmp_path/'job.json'
    job_path.write_text(json.dumps(job))
    colab_driver.worker(path, job_path, output)
    existing = sorted(output.glob('batch_*.npz'))
    assert len(existing) == 3
    timestamps = [p.stat().st_mtime_ns for p in existing]
    colab_driver.worker(path, job_path, output)
    _, timing = approval.verify_batches(path, job, output, [p.name for p in existing])
    assert timing['reused_batches'] == 3
    assert timestamps == [p.stat().st_mtime_ns for p in existing]
    with np.load(path/'c3_totals.npz') as data:
        packed = dict(data)
    packed['table'][-1] = np.nextafter(packed['table'][-1], np.inf)
    np.savez(path/'c3_totals.npz', **packed)
    assert bundle.sha(path/'c3_totals.npz') != manifest['files']['c3_totals.npz']
    with pytest.raises(ValueError, match='SHA256 mismatch: c3_totals.npz'):
        bundle.verify(path)


def test_c3_cpu_cli_and_frozen_approval(tmp_path):
    for c in gate.configs()['configurations']:
        args = [sys.executable, '-m', 'chatcarlo', 'run', c['scene'], '--engine', 'gpu',
                '--gpu-device', 'cpu', '--seed', str(c['seed']), '-n', '128', '--run-dir',
                str(tmp_path/c['id'])]
        if c['grid']:
            args.extend(['--dose-grid', '--dose-out', str(tmp_path/'dose.npz')])
        else:
            # Without this the CLI writes chatcarlo_out/<hash>/ into the repository (cli_run.py).
            args.extend(['--detector-out', str(tmp_path/(c['id']+'_detector.npz'))])
        subprocess.run(args, cwd=gate.ROOT, check=True, capture_output=True, text=True)
    old = tmp_path/'frozen'
    gate.prepare_baseline(old, full=True)
    scene_path = gate.ROOT/'docs/validation/gpu/g4/scene_portrait_detector.yaml'
    run = tmp_path/'old_approved'
    env = dict(os.environ, PYTHONPATH=str(old))
    subprocess.run([sys.executable, '-m', 'chatcarlo', 'preview', str(scene_path),
                    '--engine', 'gpu', '--gpu-device', 'colab', '--seed', '12',
                    '-n', '32', '--run-dir', str(run)], cwd=old, env=env, check=True, capture_output=True)
    subprocess.run([sys.executable, '-m', 'chatcarlo', 'approve', str(run)],
                   cwd=old, env=env, check=True, capture_output=True)
    job = json.loads((run/'job.json').read_text())
    scene = load_scene(str(scene_path))
    plane = gate.detector_from_scene(scene)[0]
    manifest = bundle.create(scene, plane, tmp_path/'new')
    expected = condition.colab_condition(manifest, job, scene, True)
    with pytest.raises(ValueError, match=('incomplete/unexpected bundle members|condition mismatch|'
                                         'GPU approval requires precision and compilation; reapprove')):
        approval.require(run, expected)
