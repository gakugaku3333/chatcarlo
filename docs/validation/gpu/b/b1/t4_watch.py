import json, sys, time, hashlib
from pathlib import Path
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[2]))
from trial_launch import make_cli, state_of, MARKER
S = Path(sys.argv[1]); SHA = sys.argv[2]; R = '/content/b1'; SESSION = 'b1free'
logf = open(S/'watch.log', 'a')
def log(m): logf.write(time.strftime('%H:%M:%S ')+m+'\n'); logf.flush()
call = make_cli('colab', SESSION, log)
pieces = sorted(S.glob('piece.*'))
whole = hashlib.sha256((S/'stage.tar').read_bytes()).hexdigest()
T4 = ['p7', 'axis_60', 'mixed_60_t4', 'mixed_4000_t4']
N = {'p7': 26e6, 'axis_60': 50e6, 'mixed_60_t4': 1e7, 'mixed_4000_t4': 1e7}
L = f"python {R}/stage/launch.py"
chain = lambda phase: ' && '.join(f"{L} vm {R}/work {SHA} {j} {phase}" for j in T4)
def boot(tag, body):
    return f'''import subprocess,pathlib
r=pathlib.Path({R!r})
if not (r/'{tag}.pid').exists():
    p=subprocess.Popen(['bash','-c',{body!r}+'; echo $? > {tag}.EXIT'],cwd=r,stdout=open(r/'{tag}.log','ab'),stderr=subprocess.STDOUT,start_new_session=True)
    (r/'{tag}.pid').write_text(str(p.pid))
print({MARKER!r}+'{{"launched": true}}')
'''
names = [p.name for p in pieces]
setup = (f"cat {' '.join(names)} > stage.tar && echo '{whole}  stage.tar' | sha256sum -c && tar xf stage.tar && "
         f"nvidia-smi > gpu.txt 2>&1 && {L} assemble {R}/stage {R}/work {SHA} && " + chain('timing'))
query = lambda tag: f'''import json,pathlib
r=pathlib.Path({R!r})
x=(r/'{tag}.EXIT').read_text().strip() if (r/'{tag}.EXIT').exists() else None
rc={{}}
for p in (r/'work/results').glob('*/receipt.json') if (r/'work/results').exists() else []:
    d=json.loads(p.read_text()); b=p.parent/'batches.json'; rc[p.parent.name]=[d['status'],d['seconds'],json.loads(b.read_text())['seconds'] if b.exists() else None]
t=(r/'{tag}.log').read_text(errors='replace')[-300:] if (r/'{tag}.log').exists() else ''
print({MARKER!r}+json.dumps(dict(exit=x,receipts=rc,tail=t)))
'''
pack = f'''import subprocess
subprocess.run(['bash','-c','cd {R} && tar cf results.tar gpu.txt *.log work/results'],timeout=50)
print({MARKER!r}+'{{"packed": true}}')
'''
def wait(tag):
    while True:
        time.sleep(240)
        st = state_of(call('exec', code=query(tag))); log(f'{tag} exit={st["exit"]} receipts={st["receipts"]} tail={st["tail"][-150:]!r}')
        if st['exit'] is not None: return st
try:
    call('new', '--gpu', 'T4', timeout=300, retries=1); log('new')
    call('exec', code=f"import pathlib\npathlib.Path({R!r}).mkdir(parents=True,exist_ok=True)\n")
    for p in pieces:
        call('upload', p, f'{R}/{p.name}', timeout=600); log('uploaded '+p.name)
    state_of(call('exec', code=boot('timing', setup), retries=1)); log('timing launched')
    st = wait('timing')
    if st['exit'] != '0' or any(st['receipts'][f'timing-{j}'][0] != 0 for j in T4): raise RuntimeError('timing failed')
    est = sum(st['receipts'][f'timing-{j}'][2] * N[j] / 1e5 for j in T4)
    log(f'estimate main seconds {est:.0f}')
    (S/'estimate.json').write_text(json.dumps(dict(estimate_s=est, receipts=st['receipts'])))
    if est > 3000: raise RuntimeError('estimate over limit; stop and consult')
    state_of(call('exec', code=boot('main', chain('main')), retries=1)); log('main launched')
    st = wait('main'); log('main done ' + str(st['exit']))
finally:
    try:
        state_of(call('exec', code=pack)); call('download', f'{R}/results.tar', S/'results.tar', timeout=600); log('downloaded')
    except Exception as e: log('collect failed '+repr(e))
    call('stop', timeout=120, retries=3); log('stopped')
