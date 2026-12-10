"""Registered B0 deterministic gates and offline validation of VM preparation."""
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
import pytest

from chatcarlo.gpu import free, therapy, therapy_bundle, therapy_entry, therapy_inputs
from chatcarlo.gpu.free import reference
from docs.validation.gpu.b.b0 import launch, worker
from docs.validation.gpu.g5 import a4u_h4_gate
from test_gpu_nvrtc_macros import HOST_MACROS, PREPROCESSOR, preprocess

ROOT = Path(__file__).resolve().parents[1]
BASE = '839a21e076a526eee4538ad0a1a84793f31c6e4d'


@pytest.fixture(scope='module')
def bundle_path():
    path = therapy_inputs.DEFAULT_BUNDLE
    missing = [name for name in sorted(therapy_bundle.MEMBERS | {'manifest.json'}) if not (path/name).is_file()]
    if missing:
        pytest.skip(f'sealed therapy bundle at {path} requires {", ".join(missing)}')
    return path


@pytest.fixture(scope='module')
def inputs(bundle_path):
    return worker.load_inputs(bundle_path)


@pytest.fixture(scope='module')
def build(tmp_path_factory):
    return tmp_path_factory.mktemp('free-build')


@pytest.fixture(scope='module')
def geometry(build):
    return free.CPU(build)


@pytest.fixture(scope='module')
def cpu(build, inputs):
    materials, spectra, _ = inputs
    return free.CPU(build, materials, spectra[60])


def mixed_rays():
    rng = np.random.default_rng(7)
    p = rng.uniform((-30, -30, 0), (30, 30, 40), size=(10000, 3))
    u = rng.normal(size=p.shape)
    u /= np.linalg.norm(u, axis=1)[:, None]
    return np.column_stack((p, u))


def test_d2_geometry_reference_and_precedence_fault(geometry, build, record_property):
    scene, rays = free.mixed(), mixed_rays()
    points, directions = rays[:, :3], rays[:, 3:]
    ids, material = reference.locate(scene, points)
    distance, next_material = reference.boundary(scene, points, directions)
    out = geometry.geometry(scene, rays)
    np.testing.assert_array_equal(out[:, 0], ids)
    np.testing.assert_array_equal(out[:, 1], material)
    np.testing.assert_allclose(out[:, 3], distance, atol=1e-9, rtol=1e-12)
    np.testing.assert_array_equal(out[:, 5], next_material)
    record_property("D2_max_boundary_error_cm", float(np.max(np.abs(out[:, 3]-distance))))
    fraction = np.linspace(1/64, 1., 64)*(1-1e-12)
    sampled = points[:, None, :]+directions[:, None, :]*(out[:, 2, None, None]*fraction[None, :, None])
    np.testing.assert_array_equal(reference.locate(scene, sampled)[1], np.broadcast_to(material[:, None], sampled.shape[:2]))
    # The narrow cylinder/sphere overlap is not hit by the 10,000 uniform
    # positions for seed 7. Exercise the same oracle at a point inside both.
    overlap = np.array([[.5, 0., 22., 1., 0., 0.]])
    _, want = reference.locate(scene, overlap[:, :3])
    np.testing.assert_array_equal(geometry.geometry(scene, overlap)[:, 1], want)
    defect = free.CPU(build, fault=1).geometry(scene, overlap)
    with pytest.raises(AssertionError):
        np.testing.assert_array_equal(defect[:, 1], want)


def scene_with(*objects):
    world = free.Solid('box', (0, 0, 0), (10, 10, 10), 'water', 1.)
    return free.Scene(world, objects, 'water', 1., (0, 0, -110, 1, 5, 5, 100))


def test_d3_boundary_membership(geometry):
    cylinder = free.Solid('cylinder', (0, 0, 0), (1, 1, 2), 'bone', 1.85)
    scene = scene_with(cylinder)
    assert geometry.geometry(scene, [-2, 0, 0, 1, 0, 0])[0, 4] == 0
    assert geometry.destination(scene, (-1, 0, 0), (-1, 0, 0), (1, 0, 0), 1) == 1
    assert geometry.destination(scene, (-1, 0, 0), (1, 0, 0), (1, 0, 0), 1) == 0

    u = np.array([1., 0., -1.])/np.sqrt(2)
    hit = geometry.geometry(scene, [-2, 0, 3, *u])[0]
    assert hit[3] == pytest.approx(np.sqrt(2)) and hit[4] == 0
    for direction in ((-1, 0, -1), (1, 0, 1)):
        assert geometry.destination(scene, (-1, 0, 2), direction, u, 0) == 1
    assert geometry.destination(scene, (-1, 0, 2), (1, 0, -1), u, 1) == 0

    left = free.Solid('box', (-1, 0, 0), (1, 2, 2), 'lung', .26)
    right = free.Solid('box', (1, 0, 0), (1, 2, 2), 'bone', 1.85)
    shared = scene_with(left, right)
    hit = geometry.geometry(shared, [-1, 0, 0, 1, 0, 0])[0]
    assert hit[3] == 1 and hit[4] == 1
    for old in (0, 1):
        assert geometry.destination(shared, (0, 0, 0), (0, 1, 0), (1, 0, 0), old) == old
    assert geometry.geometry(shared, [0, 0, 0, 0, 1, 0])[0, 3] == 2

    ball = free.Solid('sphere', (0, 0, 0), (1, 1, 1), 'bone', 1.85)
    hit = geometry.geometry(scene_with(ball), [-3, 1, 0, 1, 0, 0])[0]
    assert hit[3] == 13 and hit[4] == -1

    water = free.Solid('box', (-2, 0, 0), (2, 2, 2), 'water', 1.)
    another_water = free.Solid('box', (-3, 0, 0), (2, 1, 1), 'water', 1.)
    hit = geometry.geometry(scene_with(water, another_water), [-3, 0, 0, 1, 0, 0])[0]
    assert hit[3] == 13 and hit[4] == -1  # No intermediate material boundary.
    hit = geometry.geometry(scene_with(water, another_water, right), [-3, 0, 0, 1, 0, 0])[0]
    assert hit[3] == 3 and hit[4] == 2 and hit[5] == free.material_id('bone')
    hit = geometry.geometry(scene_with(), [10, 0, 0, 1, 0, 0])[0]
    assert hit[3] == 0 and hit[4] == -1

    with pytest.raises(ValueError, match='one density'):
        scene_with(free.Solid('box', (-2, 0, 0), (2, 2, 2), 'water', 2.))
    with pytest.raises(ValueError, match='material'):
        scene_with(free.Solid('box', (-2, 0, 0), (2, 2, 2), 'air', 1.))


def test_d3_real_scattering(cpu, inputs):
    cylinder = free.Solid('cylinder', (0, 0, 0), (1, 1, 2), 'bone', 1.85)
    scene = scene_with(cylinder)
    materials, _, _ = inputs
    state = np.zeros(23)
    state[:7] = [-2, 0, 0, 1, 0, 0, 1.]
    state[7] = 1.
    state[14] = materials[0].gs_K[-2]
    signs = set()
    for seed in range(64):
        scattered, info = cpu.transition(scene, state, seed)
        assert info[0] == info[1] and info[0] > 1 and info[2] > 0
        np.testing.assert_array_equal(scattered[3:6], info[3:])
        assert scattered[16] == (0 if scattered[3] > 0 else 1)
        signs.add(np.sign(scattered[3]))
        if signs == {-1, 1}:
            break
    assert signs == {-1, 1}


def charged(position, direction, *, positron=False, energy=1.):
    state = np.zeros((1, 23))
    state[0, :6] = (*position, *direction)
    state[0, 6:9] = energy
    state[0, 18] = 1.
    state[0, 19] = 1. if positron else -1.
    return state


def test_d3_transport_tangent_and_same_material(cpu, inputs):
    ball = free.Solid('sphere', (0, 0, 0), (1, 1, 1), 'bone', 1.85)
    left = free.Solid('box', (-1, 0, 0), (1, 2, 2), 'lung', .26)
    right = free.Solid('box', (1, 0, 0), (1, 2, 2), 'bone', 1.85)
    water = free.Solid('box', (-2, 0, 0), (2, 2, 2), 'water', 1.)
    grid = free.Grid((-10, -10, -10), 1., (20, 20, 20))
    for scene, position, u in (
        (scene_with(ball), (-.001, 1, 0), (1, 0, 0)),
        (scene_with(left, right), (0, 0, 0), (0, 1, 0)),
        (scene_with(water), (-.001, 0, 0), (1, 0, 0)),
    ):
        result = cpu.run(scene, grid, inputs[1][4000], 1, method=2, injected=charged(position, u, energy=.03))
        assert result['counts'][0, 2] == 0
        assert result['counts'][0, 3] == 0


def test_d5_safety_fault_and_real_skip_branch(geometry, build):
    scene = scene_with()
    ray = [9, 0, 0, 1, 0, 0]
    physical = 1.5
    out = geometry.geometry(scene, ray, physical, method=2)[0]
    fault = free.CPU(build, fault=2).geometry(scene, ray, physical, method=2)[0]
    assert out[2] == out[3] == 1.
    assert fault[2] == 2.
    assert out[3]+1e-9 < physical < fault[2]-1e-9
    assert ray[0]+min(physical, out[3]) == 10.
    with pytest.raises(AssertionError):
        assert ray[0]+min(physical, fault[3]) == 10.


def test_d5_grid_dda_and_point_fault(geometry, build):
    grid = free.Grid((0, 0, 0), 1., (3, 3, 3))
    row = np.array([[-1., -1., -1., 4., 4., 4., 10., 1.]])
    expected = np.zeros(grid.shape)
    expected[np.arange(3), np.arange(3), np.arange(3)] = 2.
    out, outside = geometry.score(grid, row)
    np.testing.assert_allclose(out, expected, rtol=0, atol=1e-14)
    np.testing.assert_allclose(outside, 4., rtol=0, atol=1e-14)
    with pytest.raises(AssertionError):
        np.testing.assert_allclose(free.CPU(build, fault=3).score(grid, row)[0], expected, rtol=0, atol=1e-14)
    reverse = row[:, [3, 4, 5, 0, 1, 2, 6, 7]]
    np.testing.assert_allclose(geometry.score(grid, reverse)[0], expected, rtol=0, atol=1e-14)
    moments = free.BatchScores(grid)
    moments.add(dict(grid=out, outside=np.array([outside])))
    moments.add(dict(grid=2*out, outside=np.array([2*outside])))
    np.testing.assert_allclose(moments.sum, 3*expected)
    np.testing.assert_allclose(moments.sum2, 5*expected**2)
    assert moments.batches == 2 and moments.outside == pytest.approx(12.) and moments.outside2 == pytest.approx(80.)


def test_d1_frozen_trace(cpu, inputs, build, record_property):
    materials, spectra, field = inputs
    observed = free.CPU(build, materials, spectra[60], observe=True)
    scene, grid = free.slab(), free.scoring_grid(30)
    totals = np.zeros((3, 32), dtype=np.int64)
    for energy, arrays in spectra.items():
        excluded = 0
        for start in range(0, 1000, 25):
            args = (scene, grid, arrays, 25)
            frozen = observed.run_slab(arrays, field, 25, trace=True, depth=True, start=start)
            original = cpu.run_slab(arrays, field, 25, depth=True, start=start)
            arms = [observed.run(*args, method=m, trace=True, depth=True, start=start) for m in (1, 2)]
            for k, result in enumerate((frozen, *arms)):
                plain = original if k == 0 else cpu.run(*args, method=k, depth=True, start=start)
                np.testing.assert_array_equal(result['ledger'], plain['ledger'])
                np.testing.assert_array_equal(result['counts'][:, 0], plain['counts'][:, 0])
                assert not result['counts'][:, 2].any()
                assert result['counts'][:, 1].max() <= free.TRACE_CAPACITY
            for j in range(25):
                if any(r['counts'][j, 4] for r in arms):
                    excluded += 1
                    continue
                ref = worker.traces(frozen, j)
                for k, run in enumerate((frozen, *arms)):
                    trace = worker.traces(run, j)
                    assert worker.first_difference(ref, trace) is None, (
                        energy, k, start+j, worker.first_difference(ref, trace))
                    totals[k] += np.bincount(trace[:, 0].astype(int), minlength=32)
                    assert run['counts'][j, 0] == frozen['counts'][j, 0]
                    np.testing.assert_allclose(run['depth'][j], frozen['depth'][j], rtol=1e-12, atol=1e-12)
        assert excluded <= 5
        record_property(f'D1_{energy}_excluded', excluded)
    assert (totals[:, [10, 11, 14]] > 0).all()   # Compton, photoelectric, Rayleigh
    assert (totals[:, 12:14].sum(axis=1) > 0).all()  # Nuclear/electron pair production
    # A charged event 5 can also resample below cutoff. The 31 marker denotes
    # annihilation at rest and proves actual annihilation photons were formed.
    assert (totals[:, 31] > 0).all()
    record_property('D1_reach', totals.tolist())


@pytest.mark.parametrize('energy', worker.ENERGIES)
@pytest.mark.parametrize('method', (1, 2))
def test_d4_energy_and_scoring(cpu, inputs, energy, method, record_property):
    _, spectra, _ = inputs
    scene, grid = free.mixed(), free.scoring_grid()
    maxima = np.zeros(2)
    # The native loop runs one history at a time with an independent voxel
    # array per history. Chunk the buffers to keep memory bounded.
    for start in range(0, 10000, 16):
        out = cpu.run(scene, grid, spectra[energy], 16, start=start, individual=True, method=method)
        ledger = out['ledger']
        assert np.isfinite(ledger).all()
        assert not out['counts'][:, 2].any(), (start, out['counts'][:, 2])
        assert not ledger[:, 3].any()
        residual = ledger[:, 0]-ledger[:, 1]-ledger[:, 2]-ledger[:, 3]-ledger[:, 4]
        scored = out['grid'].sum(axis=(1, 2, 3))+out['outside']
        err = np.abs(scored-ledger[:, 1])
        maxima = np.maximum(maxima, [np.max(np.abs(residual)), np.max(err)])
        assert np.abs(residual).max() <= 1e-9
        assert err.max() <= 1e-9
    record_property('D4_max_MeV', maxima.tolist())


def test_d4_positron_escape_rest(cpu, inputs):
    _, spectra, _ = inputs
    scene, grid = free.mixed(), free.scoring_grid()
    state = charged((29.99, 0, 20), (1, 0, 0), positron=True)
    out = cpu.run(scene, grid, spectra[4000], 1, method=2, injected=state)
    source, dep, escape, unresolved, rest, positron_rest, residual = out['ledger'][0]
    assert out['counts'][0, 2] == 0 and escape > 0. and unresolved == 0.
    assert rest == positron_rest == 2*spectra[4000]['constants'][0]
    assert source == 1.+rest
    assert abs(residual) <= 1e-9 and abs(source-dep-escape-positron_rest) <= 1e-9


@pytest.mark.parametrize('observe', (False, True))
def test_b05_nvrtc_preprocessing(observe):
    assert PREPROCESSOR
    body = preprocess(free.source_text('gpu.cu', observe), free.cuda_options(observe))
    assert not re.search(r'\b(?:'+'|'.join(HOST_MACROS)+r')\b', body)
    assert '#include <' not in body and 'std::' not in body
    assert re.findall(r'extern\s+""\s+__global__\s+void\s+(\w+)', body) == [
        'free_gpu', 'free_score_gpu', 'free_init_gpu']
    # The frozen table header also defines p8g_count. Its callers are
    # preprocessed away with P8G_CHECK off.
    assert body.count('p8g_count(') == 1
    assert re.findall(r'atomicAdd\(([^)]+)\)', body) == ['p,1ULL', 'target,value']


def hash_baseline(path):
    rel = path.relative_to(ROOT)
    source = subprocess.check_output(['git', 'show', f'{BASE}:{rel.as_posix()}'], cwd=ROOT)
    return hashlib.sha256(source).hexdigest()


def test_b07_source_hashes_and_h4_pins():
    sources = therapy_entry.source_hashes()
    tracked = subprocess.check_output(['git', 'ls-tree', '--name-only', BASE, 'chatcarlo/gpu/'],
                                      cwd=ROOT, text=True).splitlines()
    expected = [ROOT/name for name in tracked if Path(name).suffix in ('.py', '.json', '.h', '.cpp', '.cu')]
    # B2 (2026-12-09 plan) added the free entry and changed the scene router.
    # Every other B0 source must stay byte-identical to BASE.
    b2_added, b2_changed = {'free_entry.py', 'free_colab.py'}, {'scene_route.py'}
    assert set(sources) == {p.name for p in expected} | b2_added
    assert {name: sources[name] for name in sources if name not in b2_added | b2_changed} == {
        p.name: hash_baseline(p) for p in expected if p.name not in b2_changed}
    h4 =Path(a4u_h4_gate.__file__)
    assert a4u_h4_gate.sha(h4) == hash_baseline(h4)
    h4_sources = [p for p in expected if p.name.startswith('t2_') and p.suffix in ('.h', '.cpp')]
    h4_sources += [free.HERE.parent/name for name in ('photon_physics.h', 'g5_base.h', 'physics_set.h',
                                                     'therapy.py', 'physics_sets.py', 'generate_photon_tables.py')]
    path_hashes = {p.name: hash_baseline(p) for p in h4_sources}
    arrays = dict(edges=np.array([.0599, .0601]), cum=np.array([1.]))
    result = a4u_h4_gate.condition(60, dict(**arrays, files={}), {}, [], arrays, therapy.FieldGeometry())
    assert result['sources'] == path_hashes


def test_b07_therapy_cpu_identity(inputs, build):
    materials, spectra, field = inputs
    stock = therapy.CPU(build, materials, spectra[60], field_geometry=field, half=(5., 5.))
    baseline = dict(flags=stock.build['flags'],
                    sources={name: hash_baseline(therapy.HERE/name) for name in stock.build['sources']})
    assert stock.build == baseline
    assert stock.identity == hashlib.sha256(json.dumps(baseline, sort_keys=True).encode()).hexdigest()


def test_b05_fake_vm_launch_and_collection(bundle_path, tmp_path, record_property):
    stage, vm, collected = (tmp_path/name for name in ('stage', 'vm', 'collected'))
    job = launch.prepare(bundle_path, stage)
    command = [sys.executable, str(stage/'launch.py'), 'vm', str(stage), str(vm), '--device', 'cpu']
    process = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True, timeout=140)
    log = vm/'results/worker.log'
    assert process.returncode == 0, process.stderr+(log.read_text() if log.exists() else '')
    receipt = launch.collect(stage, vm/'results', collected)
    report = json.loads((collected/'comparison.json').read_text())
    assert receipt['status'] == report['failures'] == 0
    assert report['status'] == 'fake-vm' and report['histories'] == 8 and report['total_MeV'] > 0
    assert report['manifest_sha256'] == job['bundle_manifest_sha256']
    assert all(p.stat().st_size <= launch.PART_BYTES for p in (stage/'parts').iterdir())
    record_property('compressed_bytes', job['compressed_bytes'])
    record_property('fake_total_MeV', report['total_MeV'])
