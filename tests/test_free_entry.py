"""B2 acceptance at the public entry, native ABI and independent output oracle."""
from copy import deepcopy
import json
from pathlib import Path
import re
import sys
from unittest.mock import patch

import numpy as np
import pytest
import yaml

from chatcarlo import __main__
from chatcarlo.gpu import contracts, free, free_colab, free_entry, therapy_inputs
from chatcarlo.gpu.condition import sha256
from docs.validation.gpu.b.b2 import direct, launch

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT/'examples/therapy/free_mixed.yaml'
BUNDLE = therapy_inputs.DEFAULT_BUNDLE


def example():
    return yaml.safe_load(EXAMPLE.read_text())


def cli(*args):
    with patch.object(sys, 'argv', ['chatcarlo', *map(str, args)]):
        return __main__.main()


def save_scene(path, raw):
    path.write_text(yaml.safe_dump(raw))
    return path


@pytest.fixture(scope='module')
def cpu_run(tmp_path_factory):
    root = tmp_path_factory.mktemp('b2-cpu')
    raw = example()
    raw['run'].update(engine='cpu_local', histories=10_000)
    path = save_scene(root/'scene.yaml', raw)
    out = root/'run'
    job = free_entry.load_job(free_entry.translate(raw, yaml_text=path.read_text()), BUNDLE)
    assert cli('validate', path) == 0
    assert cli('preview', path, '--out', out) == 0
    assert cli('run', path, '--out', out) == 1
    assert cli('approve', path, '--preview', out) == 0
    assert cli('run', path, '--out', out) == 0
    return root, path, out, job


def test_a1_translation_and_approval(cpu_run):
    _, _, out, job = cpu_run
    reference = free.mixed()
    for name in ('solids', 'rho', 'source'):
        assert getattr(job.translated.scene, name).tobytes() == getattr(reference, name).tobytes()
    generated = json.loads((out/'generation.json').read_text())
    summary = free_entry.read_record(out/'results/receipt.json')
    assert generated['condition'] == job.condition
    assert generated['condition_sha256'] == summary['condition_sha256'] == sha256(job.condition)
    assert contracts.require(out, job.condition, free_entry.verify) == generated
    html = (out/'preview.html').read_text()
    for token in ('世界', '線源', '格子', '(60, 60, 40)', '肺 0.26', 'mohan4'):
        assert token in html


def test_a2_cli_batches_match_direct_api(cpu_run):
    root, _, out, _ = cpu_run
    # Numbers here are the registered inputs, independent of the product translation.
    world = free.Solid('box', (0, 0, 20), (30, 30, 20), 'water', 1.)
    objects = (free.Solid('cylinder', (3, 0, 20), (3, 3, 10), 'bone', 1.85),
               free.Solid('sphere', (-4, 0, 22), (5, 5, 5), 'lung', .26),
               free.Solid('box', (0, 0, 8), (5, 5, 2), 'water', 1.))
    scene = free.Scene(world, objects, 'water', 1., (0, 0, 140, -1, 5, 5, 100))
    grid = free.Grid((-30., -30., 0.), 1., (60, 60, 40))
    materials, arrays, _, _, _ = therapy_inputs.load(BUNDLE, 'mohan4')
    engine = free.CPU(root/'direct-build', materials, arrays)
    for b in range(100):
        native = engine.run(scene, grid, arrays, 100, seed=2026120931, start=100*b, method=2)
        with np.load(out/'results'/f'batch_{b:03d}.npz') as saved:
            values = saved['grid']
            assert values.shape == (60, 60, 40) and values.dtype == np.float64 and values.flags.c_contiguous
            assert values.tobytes() == native['grid'].tobytes(), b
            assert saved['outside_MeV'].tobytes() == native['outside'].sum(dtype=np.float64).tobytes(), b
            assert saved['deposited_MeV'].tobytes() == native['ledger'][:, 1].sum(dtype=np.float64).tobytes(), b


def reference_masses(raw, origin, width, shape):
    # Independent calculation from YAML and the densities registered in E5.
    e5 = {'water': 1.0, 'bone': 1.85, 'lung': .26, 'lead': 11.35}
    xyz = np.moveaxis(np.indices(shape), 0, -1) * width + origin
    total = np.zeros(shape)
    for ix in range(4):
        for iy in range(4):
            for iz in range(4):
                points = xyz + width * (np.array([ix, iy, iz]) + .5) / 4
                density = np.full(shape, e5[raw['background']])
                for obj in raw['geometry']:
                    x, y, z = np.moveaxis(points - obj['center'], -1, 0)
                    if obj['shape'] == 'box':
                        sx, sy, sz = obj['size_cm']
                        inside = (abs(x) <= sx/2) & (abs(y) <= sy/2) & (abs(z) <= sz/2)
                    elif obj['shape'] == 'sphere':
                        inside = x*x + y*y + z*z <= obj['radius_cm']**2
                    else:
                        assert obj['axis'] == 'z'
                        inside = (x*x + y*y <= obj['radius_cm']**2) & (abs(z) <= obj['height_cm']/2)
                    density[inside] = e5[obj['material']]
                total += density
    return (total / 64) * width**3


def test_a3_independently_recalculate_cpu_dose(cpu_run):
    _, path, out, _ = cpu_run
    raw = yaml.safe_load(path.read_text())
    with np.load(out/'results/dose.npz') as result:
        assert set(result.files) == {
            'origin_cm', 'shape', 'voxel_size_cm', 'dose_per_history_Gy', 'rel_err_dose',
            'n_batches', 'n_batches_hit', 'energy_MeV', 'mass_g', 'n_histories',
            'condition_sha256', 'display_sha256', 'physics_set', 'quantities'
        }
        grids = []
        for b in range(100):
            with np.load(out/'results'/f'batch_{b:03d}.npz') as batch:
                grids.append(batch['grid'])
        batches = np.stack(grids)
        energy = batches.sum(axis=0)
        mass = reference_masses(raw, result['origin_cm'], float(result['voxel_size_cm']), tuple(result['shape']))
        n = raw['run']['histories']
        dose = (energy / n) * (1.602176634e-13 / (mass / 1000))
        assert int(result['n_histories']) == n and int(result['n_batches']) == 100
        np.testing.assert_array_equal(result['n_batches_hit'], np.count_nonzero(batches, axis=0))
        for key, want in [('energy_MeV', energy), ('mass_g', mass), ('dose_per_history_Gy', dose)]:
            np.testing.assert_allclose(result[key], want, rtol=1e-12, atol=0)
        with np.errstate(invalid='ignore', divide='ignore'):
            relative = batches.std(axis=0, ddof=1) / np.sqrt(100) / batches.mean(axis=0)
        np.testing.assert_allclose(result['rel_err_dose'], relative, rtol=1e-12, atol=0, equal_nan=True)


def test_a3_mass_and_dose_fixed_values():
    grid = free.Grid((0, 0, 0), 1., (1, 1, 1))
    world = free.Solid('box', (.5, .5, .5), (.5, .5, .5), 'water', 1.)
    bone = free.Solid('box', (.25, .5, .5), (.25, .5, .5), 'bone', 1.85)
    lung = free.Solid('box', (.25, .5, .5), (.25, .5, .5), 'lung', .26)
    source = (0, 0, 140, -1, 5, 5, 100)
    for objects, expected in (((), 1.), ((bone,), 1.425), ((lung, bone), 1.425), ((bone, lung), .630)):
        scene = free.Scene(world, objects, 'water', 1., source)
        np.testing.assert_allclose(free_entry.mass_grid(scene, grid), expected, rtol=1e-12, atol=0)
    assert free_entry.dose_from_energy(np.array([1.]), np.array([1.]), 10)[0] == pytest.approx(
        1.602176634e-11, rel=1e-12, abs=0)
    for invalid in (0., np.nan, np.inf):
        with pytest.raises(ValueError, match='mass_g'):
            free_entry.dose_from_energy(np.array([1.]), np.array([invalid]), 10)


def small_scene():
    raw = example()
    raw['world'].update(center=[11, 21.5, 32], size_cm=[2, 3, 4])
    raw['geometry'] = []
    raw['run'].update(engine='colab', histories=100)
    return raw


def test_a3_c_order_and_relative_error(tmp_path):
    job = free_entry.load_job(free_entry.translate(small_scene()), BUNDLE)
    condition = job.condition
    observed = free_entry._expected(job, 1000, 0, condition['arrays']['data']['sha256'])
    build = dict(condition['build'], device='Fake T4')
    gate = dict(condition_sha256=sha256(condition), status='pass', observed=dict(observed, build=build),
                health=dict(unresolved=0, abnormal=0, side_exits=0, max_residual_MeV=0.,
                            grid_MeV=0., outside_MeV=0., deposited_MeV=0.))
    free_entry.write_record(tmp_path/'gates.json', gate)
    for b in range(100):
        key = free_entry.batch_identity(condition, b)
        grid = np.zeros((2, 3, 4))
        grid[1, 2, 3] = .1
        grid[0, 0, 1] = 2. if b == 0 else 0.
        total = grid.sum()
        ledger = np.array([[total, total, 0., 0., 0., 0., 0.]])
        result = dict(grid=grid, ledger=ledger, counts=np.zeros((1, 5)), outside=np.zeros(1))
        observed = free_entry._expected(job, 1, b, condition['arrays']['data']['sha256'])
        free_entry.save_batch(tmp_path, job, key, result, dict(observed, build=build), gate)
    free_entry.collect(tmp_path, job)
    with np.load(tmp_path/'dose.npz') as z:
        np.testing.assert_array_equal(z['origin_cm'], (10, 20, 30))
        assert np.ravel_multi_index((1, 2, 3), z['shape']) == 23
        assert z['energy_MeV'].ravel()[23] == pytest.approx(10., rel=1e-12)
        assert z['dose_per_history_Gy'].ravel()[23] == pytest.approx(1.602176634e-11, rel=1e-12, abs=0)
        assert z['rel_err_dose'].ravel()[23] == 0.
        assert z['rel_err_dose'].ravel()[1] == pytest.approx(1., rel=1e-12)
        assert np.isnan(z['rel_err_dose'].ravel()[0])
        assert tuple(z['n_batches_hit'].ravel()[[0, 1, 23]]) == (0, 1, 100)


def test_a4_plot_and_overlay(cpu_run, tmp_path, capsys, monkeypatch):
    from matplotlib.axes import Axes
    _, scene, out, _ = cpu_run
    dose = out/'results/dose.npz'
    curves = []
    contour = Axes.contour

    def observe_contour(self, *args, **kwargs):
        result = contour(self, *args, **kwargs)
        curves.extend(s for level in result.allsegs for s in level if len(s) > 1)
        return result

    monkeypatch.setattr(Axes, 'contour', observe_contour)
    plain, geometry = tmp_path/'plain.png', tmp_path/'geometry.png'
    assert cli('plot', dose, '--quantity', 'dose', '-o', plain) == 0
    assert not curves
    assert cli('plot', dose, '--scene', scene, '--axis', 'z', '--pos', 22.5, '-o', geometry) == 0
    assert curves
    for p in (plain, geometry):
        assert p.read_bytes().startswith(b'\x89PNG\r\n\x1a\n')

    # Display commands must succeed with the default bundle unavailable.
    monkeypatch.setattr(therapy_inputs, 'DEFAULT_BUNDLE', tmp_path/'missing-bundle')
    page = tmp_path/'overlay.html'
    assert cli('preview', scene, '--dose', dose, '--quantity', 'dose', '-o', page) == 0
    data = json.loads(re.search(r'^const DATA = (.*);$', page.read_text(), re.M)[1])['dose']
    with np.load(dose) as z:
        np.testing.assert_array_equal(data['shape'], z['shape'])
        np.testing.assert_array_equal(data['origin_cm'], z['origin_cm'])
        assert data['voxel_size_cm'] == z['voxel_size_cm']
        values = z['dose_per_history_Gy']
        r, hits = z['rel_err_dose'], z['n_batches_hit']
        positive = (values > 0) & (hits > 0)
        reliable = positive & (r <= .10) & (hits >= 25)
        reference = values[reliable].max() if reliable.any() else values.max()
        max_idx = np.unravel_index(values.argmax(), values.shape)
        for group, mask, limit in [('main', reliable, 30_000), ('unreliable', positive & ~reliable, 20_000)]:
            n = min(int((mask & (values >= reference * 1e-6)).sum()), limit)
            assert len(data[group]['v']) == data['counts']['embedded'][group] == n
            if mask[max_idx]:
                indices = list(zip(*(data[group][key] for key in ('ix', 'iy', 'iz'))))
                assert data[group]['v'][indices.index(max_idx)] == float(f'{values[max_idx]:.4g}')
                np.testing.assert_array_equal(np.array(data['origin_cm']) + np.array(max_idx) + .5,
                                              z['origin_cm'] + np.array(max_idx) + .5)
        saved = dict(z)
    assert 'near_source_air' not in data['counts']
    assert not any('空気' in note for note in data['notes'])
    for args in ((), ('--quantity', 'h10')):
        assert cli('preview', scene, '--dose', dose, *args) == 1
        assert free_entry.DOSE_ONLY in capsys.readouterr().err
    wrong = tmp_path/'wrong.npz'
    np.savez(wrong, **dict(saved, voxel_size_cm=1.1))
    assert cli('preview', scene, '--dose', wrong, '--quantity', 'dose') == 1
    assert 'voxel_size_cm' in capsys.readouterr().err
    raw = yaml.safe_load(scene.read_text())
    raw['geometry'].reverse()
    wrong_display = free_entry.translate(raw).display_sha256
    np.savez(wrong, **dict(saved, display_sha256=wrong_display))
    assert cli('preview', scene, '--dose', wrong, '--quantity', 'dose') == 1
    assert 'display_sha256' in capsys.readouterr().err


@pytest.mark.parametrize('location,value,needle', [
    (('unknown',), 1, 'unknown'), (('background',), 'air', 'background'),
    (('geometry', 0, 'density'), 1.5, 'geometry[0].density'),
    (('geometry', 0, 'center'), [29, 0, 20], 'geometry[0]'),
    (('geometry', 0, 'rotation'), 1, 'geometry[0].rotation'),
    (('source', 'direction'), [0, 1, 0], 'source.direction'),
    (('source', 'field', 'shape'), 'cone', 'source.field.shape'),
    (('source', 'field', 'shape'), 'parallel', 'source.field.shape'),
    (('detector',), {}, 'detector'), (('source', 'mas'), 1, 'source.mas'),
    (('source', 'kvp'), 120, 'source.kvp'),
    (('dose_grid', 'resolution_cm'), .7, 'dose_grid.resolution_cm'),
    (('dose_grid', 'resolution_cm'), .5, 'dose_grid.resolution_cm'),
    (('run', 'histories'), 1001, 'run.histories'),
    (('run', 'histories'), -100, 'run.histories'),
    (('run', 'histories'), 100.0, 'run.histories'), (('run', 'histories'), True, 'run.histories'),
    (('run', 'histories'), 100_000_100, 'run.histories'),
    (('run', 'seed'), -1, 'run.seed'), (('run', 'seed'), 2**64, 'run.seed'),
    (('source', 'energy_keV'), 200, 'source:'),
    (('physics', 'specialization'), 'electon-transport', 'physics.specialization'),
    (('tally',), {'kind': 'pdd_ocr'}, 'tally'),
    (('template',), 'prostate_seed_7field', 'template'), (('domain',), 'therapy_mv', 'domain'),
])
def test_a5_invalid_input_location(location, value, needle, tmp_path, capsys, monkeypatch):
    raw = example()
    parent = raw
    for key in location[:-1]:
        parent = parent[key]
    parent[location[-1]] = value
    monkeypatch.setattr(free, 'CPU', lambda *args, **kwargs: pytest.fail('started native CPU'))
    monkeypatch.setattr(free, 'CUDA', lambda *args, **kwargs: pytest.fail('started CUDA'))
    assert cli('validate', save_scene(tmp_path/'scene.yaml', raw)) == 1
    assert needle in capsys.readouterr().err


def test_a5_positive_sources_limits_and_run_overrides(tmp_path, capsys):
    raw = example()
    path = tmp_path/'scene.yaml'
    for engine, limit in [('cpu_local', 10_000_000), ('colab', 100_000_000)]:
        raw['run'].update(engine=engine, histories=limit, seed=2**64-1)
        assert cli('validate', save_scene(path, raw)) == 0
        raw['run']['histories'] += 100
        assert cli('validate', save_scene(path, raw)) == 1
        assert 'run.histories' in capsys.readouterr().err
    raw['run']['histories'] = 100
    for spec in (dict(energy_keV=200), dict(spectrum='mohan4'),
                 dict(spectrum=[dict(low_keV=100, high_keV=150, weight=1e308),
                                dict(low_keV=150, high_keV=200, weight=1e308)])):
        scene = deepcopy(raw)
        scene['source'].pop('spectrum')
        scene['source'].update(spec)
        assert cli('validate', save_scene(path, scene)) == 0
        if isinstance(spec.get('spectrum'), list):
            assert free_entry.translate(scene).spectrum['cum'] == [.5, 1.]
        scene['physics'].pop('specialization')
        assert cli('validate', save_scene(path, scene)) == 1
        capsys.readouterr()
    for option, value, needle in [('-n', '100', 'run.histories'), ('--seed', '1', 'run.seed'),
                                  ('--engine', 'gpu', 'run.engine')]:
        assert cli('run', save_scene(path, raw), option, value) == 2
        assert needle in capsys.readouterr().err


def test_a6_approval_seals_and_batch_resume(cpu_run, monkeypatch, capsys):
    _, scene, out, job = cpu_run
    results = out/'results'
    raw = yaml.safe_load(scene.read_text())
    changed = deepcopy(raw)
    changed['run']['seed'] += 1
    save_scene(scene, changed)
    try:
        assert cli('run', scene, '--out', out) == 1
        assert 'condition' in capsys.readouterr().err
    finally:
        save_scene(scene, raw)

    original_yaml = scene.read_text()
    try:
        scene.write_text('# changed after approval\n' + original_yaml)
        assert cli('run', scene, '--out', out) == 1
        assert 'condition_sha256' in capsys.readouterr().err
    finally:
        scene.write_text(original_yaml)

    def forbidden(*args, **kwargs):
        pytest.fail('unexpected native startup')

    with monkeypatch.context() as no_native:
        no_native.setattr(free_entry, 'cpu_driver', forbidden)
        # Seal failures must precede any native startup.
        for target, needle in [(out/'preview.html', 'HTML'), (out/'bundle/inputs.npz', 'bundle')]:
            original = target.read_bytes()
            try:
                target.write_bytes(original + b'x')
                with pytest.raises(ValueError, match=needle):
                    free_entry.execute(out, job)
            finally:
                target.write_bytes(original)

        def check_rejected():
            free_entry.run_batches(results, job, forbidden)

        target = results/'batch_001.json'
        original = target.read_bytes()
        try:
            target.write_bytes((results/'batch_000.json').read_bytes())
            with pytest.raises(ValueError, match='identity/SHA256'):
                check_rejected()
            target.write_bytes(original.replace(b'"side_exits":', b'"edited":'))
            with pytest.raises(ValueError, match='record SHA256'):
                check_rejected()
        finally:
            target.write_bytes(original)

        target = results/'batch_001.npz'
        original = target.read_bytes()
        try:
            target.write_bytes(original + b'x')
            with pytest.raises(ValueError, match='identity/SHA256'):
                check_rejected()
        finally:
            target.write_bytes(original)

        moved = [results/'batch_001.npz', results/'batch_001.json']
        for path in moved:
            path.rename(path.with_name('held-'+path.name))
        try:
            with pytest.raises(ValueError, match='missing completed batch'):
                check_rejected()
        finally:
            for path in moved:
                path.with_name('held-'+path.name).rename(path)

    pair = results/'batch_001.json'
    pair.unlink()
    free_entry.run_batches(results, job, lambda: free_entry.cpu_driver(job, out))
    assert pair.is_file()
    gate = free_entry.read_gate(results, job)
    assert free_entry.read_batch(results, job, 1, gate)[1]['identity']['count'] == 100


def test_a6_actual_native_arguments_before_execution(cpu_run, tmp_path, monkeypatch):
    _, _, out, job = cpu_run
    driver = free_entry.cpu_driver(job, out)
    engine = driver.engine
    actual_run = engine.run
    native_calls = []

    # Alter what the wrapper observes at the native boundary, then require the
    # wrapper to refuse the launch before the bound native function is entered.
    def forbidden(*args):
        native_calls.append(args)
        pytest.fail('entered native transport')

    engine.run_native = forbidden
    for index, replacement, needle in [(12, 12, 'seed'), (11, 1, 'method'), (17, None, 'arrays')]:
        pack = job.translated.grid.pack()
        pack[3] = 2.
        if replacement is None:
            replacement = pack.ctypes.data

        def modified_run(*args, **kwargs):
            observer = engine.run_native

            def forward(*native):
                changed = list(native)
                changed[index] = replacement
                return observer(*changed)

            engine.run_native = forward
            return actual_run(*args, **kwargs)

        monkeypatch.setattr(engine, 'run', modified_run)
        with pytest.raises(ValueError, match=f'observation mismatch: native call {needle}'):
            free_entry.run_batches(tmp_path, job, lambda: driver)
        assert not list(tmp_path.iterdir())
    assert not native_calls


def test_a6_fake_vm_interrupt_resume_and_collect_before_stop(tmp_path, monkeypatch):
    monkeypatch.setenv('CHATCARLO_B2_A7', '1')
    raw = small_scene()
    scene = save_scene(tmp_path/'scene.yaml', raw)
    out = tmp_path/'run'
    assert cli('preview', scene, '--out', out) == 0
    assert cli('approve', scene, '--preview', out) == 0
    job = free_entry.load_job(free_entry.translate(raw, yaml_text=scene.read_text()), BUNDLE)

    first = launch.FakeClient(tmp_path/'vm1', 'interrupt')
    with pytest.raises(RuntimeError, match='intentional fake VM interruption'):
        free_colab.run(out, job, client=first, poll_seconds=.1)
    assert first.events[-1] == 'stop'
    assert ('download', 'a7_direct.json') in first.events[:-1]
    assert ('download', 'vm_timing.json') in first.events[:-1]
    assert (tmp_path/'vm1/source/chatcarlo/gpu/free/kernel.h').is_file()
    assert (tmp_path/'vm1/source/b2_direct.py').is_file()
    assert len(list((out/'results').glob('batch_*.npz'))) == 3

    second = launch.FakeClient(tmp_path/'vm2', 'resume')
    monkeypatch.delenv('CHATCARLO_B2_A7')
    run = free_colab.run
    monkeypatch.setattr(free_colab, 'run',
                        lambda out, job, *, client: run(out, job, client=client, poll_seconds=.1))
    free_entry.execute(out, job, client=second)
    assert second.events[-1] == 'stop'
    assert ('download', 'a7_direct.json') in second.events[:-1]
    assert ('download', 'vm_timing.json') in second.events[:-1]
    for i in range(3):
        assert ('upload', f'batch_{i:03d}.npz') in second.events
        assert ('download', f'batch_{i:03d}.npz') not in second.events
    assert len(list((out/'results').glob('batch_*.npz'))) == 100
    with np.load(out/'results/dose.npz') as z:
        assert z['energy_MeV'][1, 1, 1] == z['n_histories'] == 100


def test_a7_comparison_threshold_and_exact_histories():
    reference = dict(grid=np.array([1., 0.]), outside=np.zeros(2),
                     ledger=np.zeros((2, 7)), counts=np.zeros((2, 5), np.int64))
    actual = deepcopy(reference)
    actual['grid'][1] = .5e-9
    assert direct.differences(actual, reference, 1e-9)['passed']
    assert not direct.differences(actual, reference, 1e-10)['passed']
    actual['grid'][0] += .9e-9  # Both elements pass, but their L1 error fails.
    assert not direct.differences(actual, reference, 1e-9)['passed']
    actual = deepcopy(reference)
    actual['counts'][0, 4] += 1
    assert direct.differences(actual, reference, 1e-9)['histories']['counts'] is False
