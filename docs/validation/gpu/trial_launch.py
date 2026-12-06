"""Run one scratch trial on a Colab GPU and fetch its outputs (timing/profiling, not gates).

Use this instead of a hand-written launcher (lessons「Colab の起動役の決まり」, recurred 2026-12-06).

    .venv/bin/python docs/validation/gpu/trial_launch.py --gpu T4 --payload DIR \
        --command "python worker.py /content/trial cuda" --fetch results.json --out OUTDIR

DIR is tarred and sent as one file (<140 MB). On the VM the command runs detached in
/content/<session> after extraction; the job ends when it exits. Every VM snippet is
compiled locally before sending, the state is read only from a `TRIAL_STATE=` line,
every colab call has stdin closed and a time limit, outputs listed in --fetch are
downloaded, and the session is always stopped.
"""
import argparse
import hashlib
import json
import os
import signal
import subprocess
import tarfile
import tempfile
import time
import uuid
from pathlib import Path

MARKER = 'TRIAL_STATE='
LIMIT_BYTES = 140*1024**2


def make_cli(exe, session, log):
    def call(action, *args, code=None, timeout=180, retries=3):
        for attempt in range(retries):
            p = subprocess.Popen([exe, action, '-s', session, *map(str, args)], stdin=subprocess.PIPE,
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                 start_new_session=True)
            try:
                out, _ = p.communicate(code if code is not None else '', timeout=timeout)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, signal.SIGKILL); p.wait(); out = None
                log(f'timeout {action}')
            if out is not None:
                if 'To authorize colab-cli' in out or 'EOF when reading a line' in out:
                    raise RuntimeError('colab authorization needed: run `colab usage` in a terminal')
                if p.returncode == 0:
                    return out
                log(f'rc={p.returncode} {action}: {out[-300:]}')
            if attempt + 1 < retries:
                time.sleep(10)
        raise RuntimeError('colab call failed: '+action)
    return call


def state_of(output):
    lines = [line[len(MARKER):] for line in output.splitlines() if line.startswith(MARKER)]
    if len(lines) != 1:
        raise ValueError('expected exactly one TRIAL_STATE line')
    return json.loads(lines[0])


def snippets(remote, sha, command):
    boot = f'''import hashlib,pathlib,subprocess
r=pathlib.Path({remote!r})
assert hashlib.sha256((r/'payload.tgz').read_bytes()).hexdigest()=={sha!r},'payload sha'
if not (r/'job.pid').exists():
    cmd="cd "+str(r)+" && tar xzf payload.tgz && (nvidia-smi > gpu.txt 2>&1; "+{command!r}+"); echo $? > EXIT"
    p=subprocess.Popen(['bash','-c',cmd],cwd=r,stdout=open(r/'job.log','ab'),stderr=subprocess.STDOUT,start_new_session=True)
    (r/'job.pid').write_text(str(p.pid))
print({MARKER!r}+'{{"launched": true}}')
'''
    query = f'''import json,pathlib
r=pathlib.Path({remote!r})
pid=int((r/'job.pid').read_text())
try:
    alive=(pathlib.Path('/proc')/str(pid)/'stat').read_text().rsplit(')',1)[1].split()[0]!='Z'
except OSError:
    alive=False
code=(r/'EXIT').read_text().strip() if (r/'EXIT').exists() else None
tail=(r/'job.log').read_text(errors='replace')[-400:] if (r/'job.log').exists() else ''
print({MARKER!r}+json.dumps(dict(alive=alive,exit=code,tail=tail)))
'''
    for name, code in (('boot', boot), ('query', query)):
        compile(code, '<trial '+name+'>', 'exec')
    return boot, query


def run(args):
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    logf = (out/'launch.log').open('a')
    def log(msg):
        print(time.strftime('%H:%M:%S'), msg, file=logf, flush=True)
    session = args.session or 'trial-'+uuid.uuid4().hex[:10]
    remote = '/content/'+session
    call = make_cli(args.colab, session, log)
    with tempfile.TemporaryDirectory(prefix='trial-launch-') as tmp:
        tgz = Path(tmp)/'payload.tgz'
        with tarfile.open(tgz, 'w:gz') as tar:
            for p in sorted(Path(args.payload).iterdir()):
                tar.add(p, arcname=p.name)
        if tgz.stat().st_size > LIMIT_BYTES:
            raise ValueError('payload over 140 MB: split it (colab upload fails above ~150 MB)')
        sha = hashlib.sha256(tgz.read_bytes()).hexdigest()
        boot, query = snippets(remote, sha, args.command)
        result = dict(session=session, gpu=args.gpu, status='unknown')
        try:
            call('new', '--gpu', args.gpu, timeout=300, retries=1); log('new')
            call('exec', code=f"import pathlib\npathlib.Path({remote!r}).mkdir(parents=True,exist_ok=True)\n")
            call('upload', tgz, remote+'/payload.tgz', timeout=600); log('uploaded')
            state_of(call('exec', code=boot, retries=1)); log('launched')
            begin = time.time()
            while True:
                time.sleep(args.poll)
                st = state_of(call('exec', code=query)); log(f"poll alive={st['alive']} exit={st['exit']}")
                if st['exit'] is not None or not st['alive'] or time.time()-begin > args.max_minutes*60:
                    break
            result.update(status='done' if st['exit'] == '0' else 'failed', exit=st['exit'], tail=st['tail'],
                          elapsed_s=time.time()-begin)
            for name in [*args.fetch, 'job.log', 'gpu.txt']:
                try:
                    call('download', f'{remote}/{name}', out/name, timeout=300)
                except RuntimeError as exc:
                    log(f'download failed {name}: {exc}')
        finally:
            for _ in range(3):
                try:
                    call('stop', timeout=120, retries=1); log('stopped'); break
                except RuntimeError:
                    time.sleep(20)
            (out/'trial.json').write_text(json.dumps(result, indent=1)+'\n')
    return result


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--gpu', default='T4')
    p.add_argument('--payload', required=True, help='directory whose contents are sent')
    p.add_argument('--command', required=True, help='shell command run on the VM inside the job directory')
    p.add_argument('--fetch', nargs='*', default=[], help='files (relative to the job directory) to download')
    p.add_argument('--out', required=True)
    p.add_argument('--session')
    p.add_argument('--poll', type=float, default=60)
    p.add_argument('--max-minutes', type=float, default=30)
    p.add_argument('--colab', default='colab')
    result = run(p.parse_args(argv))
    print(json.dumps(result)[:400])


if __name__ == '__main__':
    main()
