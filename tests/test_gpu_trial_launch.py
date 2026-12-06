"""trial_launch.py end to end against a fake `colab` that maps /content to a temp dir."""
import importlib.util
import json
import stat
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('trial_launch', ROOT/'docs/validation/gpu/trial_launch.py')
trial = importlib.util.module_from_spec(spec); spec.loader.exec_module(trial)

FAKE = '''#!{python}
import shutil,subprocess,sys
root={root!r}
args=sys.argv[1:];action=args[0];rest=args[3:]
fix=lambda s:s.replace('/content',root)
if action in ('new','stop'):sys.exit(0)
if action=='exec':
    code=fix(sys.stdin.read())
    print('[colab] A new version of Colab CLI is available')  # noise before the marker
    r=subprocess.run([sys.executable,'-c',code],capture_output=True,text=True)
    print(r.stdout,end='');print(r.stderr,end='',file=sys.stderr);sys.exit(r.returncode)
if action=='upload':shutil.copyfile(rest[0],fix(rest[1]));sys.exit(0)
if action=='download':shutil.copyfile(fix(rest[0]),rest[1]);sys.exit(0)
sys.exit(2)
'''


def fake_colab(tmp_path):
    exe = tmp_path/'colab'
    exe.write_text(FAKE.format(python=sys.executable, root=str(tmp_path/'vm')))
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    (tmp_path/'vm').mkdir()
    return exe


def run_trial(tmp_path, command):
    payload = tmp_path/'payload'; payload.mkdir(exist_ok=True)
    (payload/'worker.py').write_text("import json;json.dump({'ok':1},open('results.json','w'))\n")
    return trial.run(trial.argparse.Namespace(
        gpu='T4', payload=str(payload), command=command, fetch=['results.json'],
        out=str(tmp_path/'out'), session='t1', poll=0.2, max_minutes=1, colab=str(fake_colab(tmp_path))))


def test_trial_runs_fetches_and_stops(tmp_path):
    result = run_trial(tmp_path, 'python3 worker.py')
    assert result['status'] == 'done' and result['exit'] == '0'
    assert json.loads((tmp_path/'out/results.json').read_text()) == {'ok': 1}
    assert 'stopped' in (tmp_path/'out/launch.log').read_text()


def test_trial_failure_is_reported_not_hidden(tmp_path):
    result = run_trial(tmp_path, 'python3 -c "raise SystemExit(3)"')
    assert result['status'] == 'failed' and result['exit'] == '3'
    assert 'stopped' in (tmp_path/'out/launch.log').read_text()


def test_state_requires_exactly_one_marker():
    import pytest
    assert trial.state_of('noise\nTRIAL_STATE={"alive": true}\n') == {'alive': True}
    for bad in ('no marker', 'TRIAL_STATE={}\nTRIAL_STATE={}'):
        with pytest.raises(ValueError):
            trial.state_of(bad)
