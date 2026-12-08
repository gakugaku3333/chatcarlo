"""Regression against the unchanged diagnostic main at HEAD, plus MV routing."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
import pytest
import yaml
from chatcarlo import __main__ as cli

ROOT = Path(__file__).resolve().parents[1]
MV = str(ROOT/'examples/therapy/water_10mv_10x10.yaml')
DX = str(ROOT/'examples/chest_room.yaml')


@pytest.mark.parametrize('argv,code', [(['validate', MV], 0), (['run', MV, '--workers', '1'], 2),
    (['run', '--workers', '1', MV], 2),
    (['trace', MV], 1), (['animate', MV], 1), (['plot', 'missing.npz', '--scene', MV], 1),
    (['plot', 'missing.npz', '--scene='+MV], 1), (['approve', DX, '--preview', '/tmp/no_preview'], 1), (['approve', DX], 1)])
def test_mv_dispatch(argv, code, monkeypatch):
    monkeypatch.setattr(sys, 'argv', ['chatcarlo', *argv])
    try:
        actual = cli.main()
    except SystemExit as exc:
        actual = exc.code
    assert actual == code


def test_mv_diagnostic_run_options(monkeypatch):
    def check(args):
        assert args.dose_grid and args.workers == 1 and args.n_histories == 100
        return 7
    monkeypatch.setattr(cli, 'cmd_run', check)
    monkeypatch.setattr(sys, 'argv', ['chatcarlo', 'run', DX, '--dose-grid', '--workers', '1', '-n', '100'])
    assert cli.main() == 7


@pytest.fixture
def baseline(tmp_path):
    previous = subprocess.check_output(
        ['git', 'show', 'caa2e3f:chatcarlo/__main__.py'], cwd=ROOT, text=True)
    module_path = tmp_path / 'previous_main.py'
    module_path.write_text(previous)
    spec = importlib.util.spec_from_file_location('chatcarlo._previous_main', module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize('example', sorted((ROOT/'examples').glob('*.yaml')))
def test_mv_diagnostic_output_unchanged(example, tmp_path, capsys, monkeypatch, baseline):
    if yaml.safe_load(example.read_text()).get('domain'):
        pytest.skip('diagnostic regression only')
    for command in ('validate', 'preview'):
        out = tmp_path/'preview.html'
        argv = ['chatcarlo', command, str(example)]
        if command == 'preview':
            argv += ['--out', str(out)]
        monkeypatch.setattr(sys, 'argv', argv)
        old = baseline.main(); old_output = capsys.readouterr()
        old_html = out.read_bytes() if out.exists() else None
        new = cli.main(); new_output = capsys.readouterr()
        assert (new, new_output.out, new_output.err) == (old, old_output.out, old_output.err)
        if old_html is not None:
            assert out.read_bytes() == old_html


def test_mv_dispatch_options_before_scene(monkeypatch, tmp_path):
    from chatcarlo.gpu import therapy_entry as mv
    argv = ['preview', '--out', str(tmp_path/'output'), MV]
    monkeypatch.setattr(mv, 'main', lambda got: 9 if got == argv else 0)
    assert cli._mv_dispatch(argv) == 9


@pytest.mark.parametrize('name,engine', [
    ('chest_room.yaml', 'numpy'), ('water_phantom_pdd_ocr.yaml', 'numpy'),
    ('water_phantom_pdd_ocr.yaml', 'gpu'),
])
def test_diagnostic_dose_grid(name, engine, baseline, tmp_path, monkeypatch):
    scene = ROOT / 'examples' / name
    out = tmp_path / 'dose.npz'
    argv = ['chatcarlo', 'run', str(scene), '--engine', engine, '-n', '100',
            '--seed', '42', '--dose-grid', '--resolution', '10', '--dose-out', str(out)]
    if engine == 'gpu':
        argv += ['--gpu-device', 'cpu', '--detector-out', str(tmp_path / 'detector.npz')]
    monkeypatch.setattr(sys, 'argv', argv)
    assert baseline.main() == 0
    old = out.rename(tmp_path / 'baseline.npz')
    assert cli.main() == 0
    with np.load(old) as expected, np.load(out) as actual:
        assert actual.files == expected.files
        for key in actual.files:
            np.testing.assert_array_equal(actual[key], expected[key])
    if engine == 'numpy' and name == 'water_phantom_pdd_ocr.yaml':
        argv = ['chatcarlo', 'plot', str(out), '--scene', str(scene),
                '-o', str(tmp_path / 'plot.png')]
        monkeypatch.setattr(sys, 'argv', argv)
        assert baseline.main() == 0
        image = (tmp_path / 'plot.png').read_bytes()
        assert cli.main() == 0
        assert (tmp_path / 'plot.png').read_bytes() == image


@pytest.mark.parametrize('command', ['trace', 'animate'])
def test_diagnostic_trajectories(command, baseline, tmp_path, monkeypatch):
    target = tmp_path / 'trajectory.html'
    monkeypatch.setattr(sys, 'argv', ['chatcarlo', command, DX, '-n', '5', '--seed', '42',
                                     '--out', str(target)])
    assert baseline.main() == 0
    expected = target.read_bytes()
    assert cli.main() == 0
    assert target.read_bytes() == expected


def test_diagnostic_colab_approval_directory(baseline, tmp_path, monkeypatch):
    scene = ROOT / 'examples/water_phantom_pdd_ocr.yaml'
    out = tmp_path / 'run'
    monkeypatch.setattr(sys, 'argv', ['chatcarlo', 'preview', str(scene), '--engine', 'gpu',
                                     '--gpu-device', 'colab', '--seed', '42', '-n', '100',
                                     '--run-dir', str(out)])
    assert baseline.main() == 0
    generation = (out / 'generation.json').read_bytes()
    assert cli.main() == 0
    assert (out / 'generation.json').read_bytes() == generation
    monkeypatch.setattr(sys, 'argv', ['chatcarlo', 'approve', str(out)])
    assert baseline.main() == 0
    previous = json.loads((out / 'approval.json').read_text())
    assert cli.main() == 0
    current = json.loads((out / 'approval.json').read_text())
    assert previous['generation_sha256'] == current['generation_sha256']
