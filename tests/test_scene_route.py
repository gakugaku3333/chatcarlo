"""Public scene routing and equivalence across approved water and seed inputs."""
from copy import deepcopy
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pytest
import yaml

from chatcarlo import __main__ as cli
from chatcarlo.gpu import scene_route, seed_condition, seed_scene, therapy_entry, therapy_inputs
from chatcarlo.gpu.condition import sha256
from test_gpu_g5_a3_contracts import FakeVM, fixture as synthetic_water
from test_gpu_g5_a2b import test_fake_vm_entry_modes_without_prototypes as exercise_seed_vm

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / 'examples/therapy'
BINS = [dict(low_keV=100, high_keV=150, weight=1), dict(low_keV=150, high_keV=200, weight=2)]


def invoke(monkeypatch, *args):
    monkeypatch.setattr(sys, 'argv', ['chatcarlo', *map(str, args)])
    return cli.main()


def write(path, scene):
    path.write_text(yaml.safe_dump(scene))
    return path


def read(path):
    return yaml.safe_load(path.read_text())


@pytest.fixture
def water():
    return read(EXAMPLES / 'water_pdd_ocr.yaml')


def change(scene, path, value):
    fields = path.split('.')
    target = scene
    for key in fields[:-1]:
        target = target[int(key) if isinstance(target, list) else key]
    if value is None:
        del target[fields[-1]]
    else:
        target[fields[-1]] = value


@pytest.mark.parametrize('path,value,location', [
    ('domain', 'therapy_mv', 'domain / tally'),
    ('template', 'prostate_seed_7field', 'template / tally'),
    ('tally.kind', 'pdd_orc', 'tally.kind'),
    ('tally', dict(knd='pdd_ocr'), 'tally.knd'),
    ('geometry.0.lateral', None, 'geometry[0].lateral'),
    ('geometry.0.center', [1, 0, 15], 'geometry[0].center'),
    ('geometry.0.size_cm', [60, 60, 31], 'geometry[0].size_cm'),
    ('geometry.0.size_cm', [50, 60, 30], 'geometry[0].size_cm'),
    ('geometry.0.shape', 'cylinder', 'geometry[0].shape'),
    ('geometry.0.shape', 'sphere', 'geometry[0].shape'),
    ('geometry.0.material', 'air', 'geometry[0].material'),
    ('geometry.0.rotation', [0, 0, 1], 'geometry[0].rotation'),
    ('geometry', [{}, {}], 'geometry'),
    ('source.position', [0, 0, 129], 'source.position'),
    ('source.direction', [0, 0, 1], 'source.direction'),
    ('source.field.shape', 'cone', 'source.field.shape'),
    ('source.field.shape', 'parallel', 'source.field.shape'),
    ('source.field.size_cm', [10, 11], 'source.field.size_cm'),
    ('source.field.sid_cm', 101, 'source.field.sid_cm'),
    ('source.field.extra', 1, 'source.field.extra'),
    ('source.spectrum', [dict(energy_keV=60, weight=1)], 'source.spectrum[0].energy_keV'),
    ('source.spectrum', [dict(BINS[0], extra=1)], 'source.spectrum[0].extra'),
    ('source.kvp', 120, 'source.kvp'),
    ('source.mas', 1, 'source.mas'),
    ('source.ctdi_vol_mGy', 1, 'source.ctdi_vol_mGy'),
    ('source.heel_effect', True, 'source.heel_effect'),
    ('run', None, 'run'),
    ('run.extra', 1, 'run.extra'),
    ('physics.set', 'therapy-electron-v1', 'physics.set'),
    ('physics.set', 'unknown', 'physics.set'),
    ('physics.fluorescence', True, 'physics.fluorescence'),
    ('detector', {}, 'detector'),
    ('background', 'air', 'background'),
])
def test_water_validation(water, path, value, location, tmp_path, monkeypatch, capsys):
    change(water, path, value)
    scene = write(tmp_path / 'scene.yaml', water)
    assert invoke(monkeypatch, 'validate', scene) == 1
    assert f'{location}:' in capsys.readouterr().err


@pytest.mark.parametrize('key,value,good', [
    ('energy_keV', 19.9, False), ('energy_keV', 10000.1, False),
    ('energy_keV', 'invalid', False), ('energy_keV', float('inf'), False),
    ('energy_keV', 20, True), ('energy_keV', 10000, True),
    ('spectrum', BINS, True),
    ('spectrum', [BINS[0], dict(BINS[1], low_keV=151)], False),
    ('spectrum', [dict(low_keV=20+i, high_keV=21+i, weight=1) for i in range(65)], False),
    ('spectrum', [], False),
    ('spectrum', [dict(BINS[0], weight='invalid')], False),
    ('spectrum', [dict(BINS[0], weight=float('nan'))], False),
])
def test_therapy_spectrum(water, key, value, good, tmp_path, monkeypatch, capsys):
    del water['source']['spectrum']
    water['source'][key] = value
    scene = write(tmp_path / 'scene.yaml', water)
    assert invoke(monkeypatch, 'validate', scene) == (0 if good else 1)
    if not good:
        assert f'source.{key}:' in capsys.readouterr().err


@pytest.mark.parametrize('example,histories', [
    ('water_pdd_ocr.yaml', 'histories'),
    ('water_10mv_10x10.yaml', 'histories'),
    ('prostate_seed_7field_template.yaml', 'histories_per_field'),
    ('prostate_seed_7field_g5_a2b.yaml', 'histories_per_field'),
])
@pytest.mark.parametrize('options,key', [
    (['-n', '100'], 'histories'), (['-n100'], 'histories'),
    (['--n-histories=100'], 'histories'), (['--seed', '7'], 'seed'),
    (['--engine=cpu_local'], 'engine'),
])
def test_overrides(example, histories, options, key, monkeypatch, capsys):
    assert invoke(monkeypatch, 'run', *options, EXAMPLES / example) == 2
    assert f'run.{histories if key == "histories" else key}:' in capsys.readouterr().err


@pytest.mark.parametrize('key,value', [('domain', 'diagnostic'), ('scoring', 'seed_ratio'),
                                        ('geometry', []), ('template', 'unknown'), ('run', None)])
def test_seed_template_errors(key, value, tmp_path, monkeypatch, capsys):
    scene = read(EXAMPLES / 'prostate_seed_7field_template.yaml')
    change(scene, key, value)
    assert invoke(monkeypatch, 'validate', write(tmp_path / 'seed.yaml', scene)) == 1
    err = capsys.readouterr().err
    assert key in err


@pytest.mark.parametrize('example', [
    EXAMPLES / name for name in ('water_10mv_10x10.yaml', 'water_60kev_10x10.yaml',
                                 'prostate_seed_7field_g5_a2b.yaml', 'prostate_seed_7field.yaml')
])
def test_legacy_examples(example, monkeypatch, capsys):
    invalid = example.name == 'prostate_seed_7field.yaml'
    assert invoke(monkeypatch, 'validate', example) == int(invalid)
    err = capsys.readouterr().err
    assert '[警告]' in err
    if invalid:
        assert 'run.histories_per_field: 3571450 が必要' in err


@pytest.mark.parametrize('name', ['water_10mv_10x10.yaml', 'water_60kev_10x10.yaml'])
def test_legacy_water_preview(name, tmp_path, monkeypatch, capsys):
    from chatcarlo.gpu import therapy_scene

    _, _, _, _, inputs = synthetic_water(tmp_path, monkeypatch)
    monkeypatch.setattr(therapy_inputs, 'DEFAULT_BUNDLE', tmp_path / 'inputs')
    path = EXAMPLES / name
    out = tmp_path / 'legacy-preview'
    assert invoke(monkeypatch, 'preview', path, '--out', out) == 0
    assert '[警告]' in capsys.readouterr().err
    expected = therapy_entry.condition(therapy_scene.load(path), inputs[-1])
    assert json.loads((out / 'generation.json').read_text())['condition_sha256'] == sha256(expected)


def test_diagnostic_markers_and_limit(tmp_path, monkeypatch, capsys):
    raw = read(ROOT / 'examples/water_phantom_pdd_ocr.yaml')
    path = tmp_path / 'diagnostic.yaml'
    raw['source']['spectrum'] = [dict(energy_keV=150, weight=1)]
    assert invoke(monkeypatch, 'validate', write(path, raw)) == 0
    raw['source']['spectrum'][0]['energy_keV'] = 150.0001
    assert invoke(monkeypatch, 'validate', write(path, raw)) == 1
    assert '診断X線領域の上限150 keV' in capsys.readouterr().err
    raw['geometry'][0]['lateral'] = 'infinite'
    assert invoke(monkeypatch, 'validate', write(path, raw)) == 1
    assert 'geometry[0].lateral:' in capsys.readouterr().err


def water_pair(water, source, run, *, physics):
    water['source'].pop('spectrum')
    water['source'].update(source)
    water['run'] = run
    old = dict(domain='therapy_mv', scoring='pdd_ocr', run=run,
               source=dict(source, field_cm=[10, 10], ssd_cm=100),
               phantom=dict(material='water', thickness_cm=30))
    if physics:
        old['physics'] = water['physics']
    else:
        del water['physics']
    return old


def check_water_output(out, histories):
    preview = (out / 'preview.html').read_text()
    receipt = json.loads((out / 'results/receipt.json').read_text())
    for text in (preview, receipt['transport_note']):
        assert '電子を運ぶ' in text
        assert '横は無限の板として計算' in text
    assert receipt['physics_set']['name'] == 'chatcarlo-photon-electron-v1'
    assert receipt['physics_set']['specialization'] == 'electron-transport'
    quantities = receipt['metadata']['arrays']
    assert quantities['field_MeV']['unit'] == 'MeV'
    assert quantities['field_MeV']['normalization'] == 'raw sum'
    assert quantities['absorbed_dose_Gy']['unit'] == 'Gy/history'
    assert quantities['absorbed_dose_Gy']['normalization'] == f'divided by {histories} histories'
    return receipt


@pytest.mark.skipif(not therapy_inputs.DEFAULT_BUNDLE.is_dir() or not shutil.which('clang++'),
                    reason='sealed therapy bundle and clang++ required')
@pytest.mark.parametrize('source,physics', [
    (dict(spectrum='mohan10'), True), (dict(spectrum='mohan4'), False),
    (dict(energy_keV=60), True), (dict(spectrum=BINS), False),
], ids=['mohan10', 'mohan4', '60keV', 'bins-across-150keV'])
def test_real_water_equivalence(water, source, physics, monkeypatch, capsys):
    histories = 100
    old = water_pair(water, source, dict(histories=histories, seed=7, engine='cpu_local'),
                     physics=physics)
    assert sha256(scene_route.classify(water)[1]) == sha256(old)
    # Reclaim both copied bundles after each source pair.
    with TemporaryDirectory(prefix='chatcarlo-water-route-') as temp:
        root = Path(temp)
        runs = []
        for name, raw in (('old', old), ('new', water)):
            scene = write(root / f'{name}.yaml', raw)
            out = root / name
            assert invoke(monkeypatch, 'preview', scene, '--out', out) == 0
            assert invoke(monkeypatch, 'approve', scene, '--preview', out) == 0
            assert invoke(monkeypatch, 'run', scene, '--out', out) == 0
            assert ('[警告]' in capsys.readouterr().err) == (name == 'old')
            receipt = check_water_output(out, histories)
            generation = json.loads((out / 'generation.json').read_text())
            assert receipt['condition_sha256'] == generation['condition_sha256']
            runs.append((out / 'results', receipt['condition_sha256']))
        (a, old_sha), (b, new_sha) = runs
        assert old_sha == new_sha
        with np.load(a / 'dose.npz') as old_npz, np.load(b / 'dose.npz') as new_npz:
            assert old_npz.files == new_npz.files
            for key in old_npz.files:
                np.testing.assert_array_equal(old_npz[key], new_npz[key])
        batches = [f'batch_{i:03d}.json' for i in range(100)]
        assert sorted(p.name for p in a.glob('batch_*.json')) == sorted(p.name for p in b.glob('batch_*.json')) == batches
        for start, batch in enumerate(batches):
            observed = json.loads((a / batch).read_text())['observed']
            assert observed == json.loads((b / batch).read_text())['observed']
            assert (observed['seed'], observed['start'], observed['count']) == (7, start, 1)
            assert observed['half'] == [5., 5.] and observed['ssd'] == 100.
            assert observed['inputs'] and observed['tables']


def test_public_water_approval_and_fake_vm(water, tmp_path, monkeypatch, capsys):
    _, expected, arrays, fg, inputs = synthetic_water(tmp_path, monkeypatch)
    old = water_pair(water, dict(spectrum='mohan4'), deepcopy(expected['scene']['run']), physics=False)
    old_path = write(tmp_path / 'old.yaml', old)
    new_path = write(tmp_path / 'new.yaml', water)
    out = tmp_path / 'cross-form'
    monkeypatch.setattr(therapy_inputs, 'DEFAULT_BUNDLE', tmp_path / 'inputs')

    assert invoke(monkeypatch, 'preview', old_path, '--out', out) == 0
    assert invoke(monkeypatch, 'run', new_path, '--out', out) == 1
    assert 'approval.json missing' in capsys.readouterr().err

    changed = deepcopy(water)
    changed['source']['field']['sid_cm'] = 100.0
    changed_path = write(tmp_path / 'changed.yaml', changed)
    assert invoke(monkeypatch, 'approve', changed_path, '--preview', out) == 1
    assert 'condition_sha256:' in capsys.readouterr().err
    assert invoke(monkeypatch, 'approve', new_path, '--preview', out) == 0

    for key, value in [('source.field.sid_cm', 100.0), ('run.seed', 8), ('source.spectrum', 'mohan10')]:
        changed = deepcopy(water)
        change(changed, key, value)
        assert invoke(monkeypatch, 'run', write(changed_path, changed), '--out', out) == 1
        assert 'condition_sha256:' in capsys.readouterr().err
    with monkeypatch.context() as patch:
        patch.setattr(therapy_inputs, 'load', lambda *args: (*inputs[:-1], dict(inputs[-1], changed=True)))
        assert invoke(monkeypatch, 'run', new_path, '--out', out) == 1
        assert 'condition_sha256:' in capsys.readouterr().err

    target = tmp_path / 'new-generation'
    assert invoke(monkeypatch, 'preview', new_path, '--out', target) == 0
    assert invoke(monkeypatch, 'approve', new_path, '--preview', target) == 0
    execute = therapy_entry.execute
    for dest in (out, target):
        vm = FakeVM(dest, expected, arrays, fg, tmp_path / (dest.name + '-vm'))
        monkeypatch.setattr(therapy_entry, 'execute', lambda *args: execute(*args, client=vm))
        assert invoke(monkeypatch, 'run', new_path, '--out', dest) == 0
        assert vm.stopped and (dest / 'results/dose.npz').is_file()
        assert check_water_output(dest, 100)['condition_sha256'] == sha256(expected)


def test_public_seed_fake_vm(tmp_path, monkeypatch, capsys):
    from chatcarlo.gpu import seed_entry, seed_bundle

    direct = seed_entry.main

    def public(argv, *, scene=None):
        if scene is not None or argv[0] == 'analyse':
            return direct(argv, scene=scene)
        command, path, *options = argv
        old_example = EXAMPLES / 'prostate_seed_7field_g5_a2b.yaml'
        template = EXAMPLES / 'prostate_seed_7field_template.yaml'
        # Reuse the existing VM harness with the paired published scenes.
        # Its final direct analyse still reads the matching legacy form.
        write(Path(path), read(old_example))
        materials, arrays, manifest = seed_bundle.load(options[1])
        expected = seed_condition.condition(seed_scene.load(old_example), manifest, materials, arrays)
        code = invoke(monkeypatch, command, *options, template)
        if code != 0:
            # The existing fixture checks the unapproved run through the direct
            # entry's exception, while public CLI reports it on stderr.
            error = capsys.readouterr().err
            assert code == 1 and 'approval.json missing' in error
            raise ValueError(error)
        if command == 'preview':
            out = Path(options[options.index('--out') + 1])
            legacy_out = out.with_name('legacy-preview')
            assert direct(['preview', str(old_example), '--bundle', options[1], '--out', str(legacy_out)]) == 0
            for target in (out, legacy_out):
                generated = json.loads((target / 'generation.json').read_text())
                assert generated['condition_sha256'] == sha256(expected)
        return code

    monkeypatch.setattr(seed_entry, 'main', public)
    exercise_seed_vm(tmp_path, monkeypatch, 'normal')
