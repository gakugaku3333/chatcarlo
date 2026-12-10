"""Transfer sealed B2 jobs and collect verified batches before stopping the VM."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import uuid
import zipfile

from . import colab_driver, contracts, free_entry
from .therapy_bundle import sha
from .therapy_colab import Client

GPU = Path(__file__).resolve().parent
A7 = GPU.parents[1]/'docs/validation/gpu/b/b2/direct.py'
AUDIT_FILES = ('a7_compile.json', 'a7_smoke.json', 'a7_direct.json', 'vm_timing.json')


def build(out, *, audit=False):
    transfer = out/'transfer'
    transfer.mkdir(exist_ok=True)
    with zipfile.ZipFile(transfer/'source.zip', 'w', zipfile.ZIP_DEFLATED) as archive:
        archive.writestr('chatcarlo/__init__.py', '')
        for path in sorted(GPU.rglob('*')):
            relative = path.relative_to(GPU)
            if (len(relative.parts) == 1 or relative.parts[0] == 'free') and path.suffix in (
                    '.py', '.json', '.h', '.cpp', '.cu'):
                archive.write(path, 'chatcarlo/gpu/'+relative.as_posix())
        if audit:
            archive.write(A7, 'b2_direct.py')
    for path in (out/'bundle').iterdir():
        if path.is_file():
            shutil.copyfile(path, transfer/path.name)
    for name in ('generation.json', 'approval.json', *free_entry.MEMBERS[:-1]):
        shutil.copyfile(out/name, transfer/name)
    return transfer/'parts', colab_driver.split_bundle(transfer, transfer/'parts')


def bootstrap(remote, files):
    """Start once per transferred condition, using a detached worker on the VM."""
    return f"""import fcntl,importlib,json,pathlib,subprocess,sys,zipfile
root=pathlib.Path({remote!r});files=json.loads({json.dumps(files)!r})
with (root/'launch.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX)
 if (root/'worker.pid').exists():
  assert (root/'worker.condition.sha256').read_text()==files['condition.json']['sha256']
 else:
  # Bootstrap the hash-checking code only after verifying its archive and parts.
  import hashlib
  item=files['source.zip']
  with (root/'source.zip').open('wb') as destination:
   for part in item['parts']:
    payload=(root/'parts'/part['name']).read_bytes()
    assert hashlib.sha256(payload).hexdigest()==part['sha256'],'transfer part SHA256'
    destination.write(payload)
  assert hashlib.sha256((root/'source.zip').read_bytes()).hexdigest()==item['sha256'],'source SHA256'
  source=root/'source';source.mkdir(exist_ok=True)
  with zipfile.ZipFile(root/'source.zip') as archive:
   for name in archive.namelist():
    p=pathlib.Path(name)
    assert not p.is_absolute() and '..' not in p.parts,'unsafe source member'
   archive.extractall(source)
  sys.path.insert(0,str(source));importlib.invalidate_caches()
  from chatcarlo.gpu.colab_driver import assemble
  assemble(root/'parts',root,files)
  (root/'bundle').mkdir(exist_ok=True)
  for name in ('manifest.json','catalog.json','settings.json','tables.npz','inputs.npz'):
   (root/name).replace(root/'bundle'/name)
  with (root/'worker.log').open('ab') as log:
   process=subprocess.Popen([sys.executable,'-m','chatcarlo.gpu.free_colab','worker',str(root)],
                            cwd=source,stdout=log,stderr=log,start_new_session=True)
  (root/'worker.condition.sha256').write_text(files['condition.json']['sha256'])
  (root/'worker.pid').write_text(str(process.pid))
print('G5_ENTRY '+json.dumps(dict(status='launched')))
"""


def listing(remote):
    return f"""import json,pathlib
root=pathlib.Path({remote!r});out=root/'results'
names={{p.name for p in out.iterdir() if p.is_file()}} if out.exists() else set()
files=sorted(names & {set(AUDIT_FILES + ('gates.json',))!r})
for b in range({free_entry.BATCHES}):
 stem=f'batch_{{b:03d}}'
 if {{stem+'.npz',stem+'.json'}}<=names:files.extend((stem+'.npz',stem+'.json'))
status='running'
if 'vm_timing.json' in names:
 status=json.loads((out/'vm_timing.json').read_text())['status']
else:
 try:
  pid=int((root/'worker.pid').read_text())
  if (pathlib.Path('/proc')/str(pid)/'stat').read_text().rsplit(')',1)[1].split()[0]=='Z':status='failed'
 except (OSError,ValueError,IndexError):status='failed'
log=(root/'worker.log').read_text(errors='replace')[-4000:] if status=='failed' and (root/'worker.log').exists() else ''
print('G5_ENTRY '+json.dumps(dict(status=status,files=files,log=log)))
"""


def _recover(client, remote, results, job, status, seen):
    allowed = {'gates.json', *AUDIT_FILES,
               *(f'batch_{b:03d}{ext}' for b in range(free_entry.BATCHES) for ext in ('.npz', '.json'))}
    names = status['files']
    if len(set(names)) != len(names) or set(names)-allowed:
        raise ValueError('unexpected/duplicate VM result name')
    pending = results/'incoming'
    pending.mkdir(exist_ok=True)
    # Validate independently of the order in which the VM returned the batch list.
    ordered = sorted(names, key=lambda name: name != 'gates.json')
    for name in ordered:
        if name in seen or (name.startswith('batch_') and not name.endswith('.npz')):
            continue
        pair = (name,)
        if name.startswith('batch_'):
            pair = (name, name[:-4]+'.json')
        if any(member not in names for member in pair):
            raise ValueError('VM batch receipt missing')
        for member in pair:
            client.download(remote+'/results/'+member, pending/member)
        if name.startswith('batch_'):
            gate = free_entry.read_gate(results, job)
            if gate is None:
                raise ValueError('VM gate missing')
            free_entry.read_batch(pending, job, int(name[6:9]), gate)
            (results/pair[1]).unlink(missing_ok=True)
        elif name == 'gates.json':
            free_entry.read_gate(pending, job)
        else:
            free_entry.read_record(pending/name)
        for member in pair:
            (pending/member).replace(results/member)
            seen.add(member)


def _check_audit(results):
    for name in AUDIT_FILES:
        report = free_entry.read_record(results/name)
        if report['status'] not in ('pass', 'complete'):
            raise ValueError(f'{name}: A7 check failed')


def run(out, job, *, client=None, poll_seconds=600):
    results = out/'results'
    results.mkdir(exist_ok=True)
    gate = free_entry.check_results(results, job)
    valid = [b for b in range(free_entry.BATCHES) if free_entry.read_batch(results, job, b, gate) is not None]
    audit = os.environ.get('CHATCARLO_B2_A7') == '1'
    if audit and (gate is not None or valid):
        raise ValueError('A7 requires a fresh approved run in a single VM')
    if len(valid) == free_entry.BATCHES:
        return
    remote = '/content/b2-'+uuid.uuid4().hex
    client = client or Client('b2-'+uuid.uuid4().hex[:10])
    parts, files = build(out, audit=audit)
    watch = None
    if isinstance(client, Client):
        client.heartbeat = results/'heartbeat.json'
        contracts.write(client.heartbeat, dict(timestamp=time.time(), operation='preflight'))
        watch = subprocess.Popen([sys.executable, '-m', 'chatcarlo.gpu.therapy_colab',
                                  'watchdog', str(client.heartbeat)], start_new_session=True)
    seen = set()
    started = False
    status = None
    start = time.monotonic()
    try:
        started = True
        client.new()
        client.execute(f"""import json,pathlib
root=pathlib.Path({remote!r})
(root/'parts').mkdir(parents=True,exist_ok=True);(root/'results').mkdir(exist_ok=True)
print('G5_ENTRY '+json.dumps(dict(status='ready')))
""")
        for path in sorted(parts.iterdir()):
            client.upload(path, remote+'/parts/'+path.name)
        if gate is not None:
            client.upload(results/'gates.json', remote+'/results/gates.json')
            seen.add('gates.json')
        for batch in valid:
            for ext in ('.npz', '.json'):
                name = f'batch_{batch:03d}{ext}'
                client.upload(results/name, remote+'/results/'+name)
                seen.add(name)
        if client.execute(bootstrap(remote, files))['status'] != 'launched':
            raise RuntimeError('B2 VM worker did not launch')
        while True:
            status = client.execute(listing(remote))
            _recover(client, remote, results, job, status, seen)
            if status['status'] == 'complete':
                if audit:
                    _check_audit(results)
                return
            if status['status'] != 'running':
                raise RuntimeError('B2 VM failed: '+status.get('log', ''))
            time.sleep(poll_seconds)
    finally:
        # Preserve the original failure while still making a final recovery attempt.
        active_error = sys.exc_info()[0] is not None
        try:
            if started:
                try:
                    status = client.execute(listing(remote))
                    _recover(client, remote, results, job, status, seen)
                finally:
                    client.stop()
        except (OSError, ValueError, RuntimeError):
            if not active_error:
                raise
        finally:
            if started:
                free_entry.write_record(results/'transfer_record.json',
                                        dict(vm_session_s=time.monotonic()-start,
                                             recovered_bytes=sum((results/name).stat().st_size for name in seen),
                                             status=status['status'] if status else 'unknown'))
            if watch is not None:
                watch.terminate()
                try:
                    watch.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    watch.kill()
                    watch.wait(timeout=10)


def worker(root, *, driver_factory=None, audit_factory=None):
    results = root/'results'
    start = time.monotonic()
    started_at = time.time()
    status = 'failed'
    try:
        condition = json.loads((root/'condition.json').read_text())
        generation = contracts.require(root, condition, lambda folder: contracts.verify(folder, free_entry.MEMBERS))
        translated = free_entry.translate(generation['condition']['scene'], yaml_text=condition['yaml'])
        job = free_entry.load_job(translated, root/'bundle')
        if job.condition != condition:
            raise ValueError('VM translated condition/bundle/source mismatch')

        audit_path = root/'source/b2_direct.py'
        if driver_factory is None:
            import cupy as cp

            def driver_factory(job):
                return free_entry.cuda_driver(job, cp)
        if audit_path.exists() and audit_factory is None:
            from b2_direct import Audit
            audit_factory = Audit
        audit = audit_factory(root, condition) if audit_factory is not None else None
        if audit is not None:
            audit.smoke()
        free_entry.run_batches(results, job, lambda: driver_factory(job),
                               on_result=audit.capture if audit else None)
        if audit is not None:
            audit.compare()
        status = 'complete'
    finally:
        free_entry.write_record(results/'vm_timing.json',
                                dict(status=status, started_at_unix=started_at, finished_at_unix=time.time(),
                                     seconds=time.monotonic()-start))


if __name__ == '__main__':
    if len(sys.argv) != 3 or sys.argv[1] != 'worker':
        raise SystemExit('worker ROOT')
    worker(Path(sys.argv[2]))
