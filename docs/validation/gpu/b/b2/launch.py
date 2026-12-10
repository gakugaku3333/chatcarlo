"""Launch the approved A7 job or exercise its transfer protocol on a fake VM."""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time


class FakeClient:
    """Use a staged source tree and real bootstrap in local subprocesses."""

    def __init__(self, root, phase):
        self.root = root
        self.phase = phase
        self.events = []
        self.remote = None

    def new(self):
        self.events.append('new')

    def _path(self, path):
        return self.root / Path(path).relative_to(self.remote)

    def upload(self, source, path):
        self.events.append(('upload', Path(path).name))
        shutil.copyfile(source, self._path(path))

    def download(self, path, destination):
        self.events.append(('download', Path(path).name))
        shutil.copyfile(self._path(path), destination)

    def execute(self, code):
        if self.remote is None:
            self.remote = re.search(r'/content/b2-[0-9a-f]+', code)[0]
        code = code.replace(self.remote, str(self.root))
        if 'start_new_session=True' in code:
            # Start the actual staged worker with a synthetic transport driver.
            replacement = [sys.executable, str(Path(__file__).resolve()), 'worker', str(self.root), self.phase]
            pattern = r"\[sys.executable,'-m','chatcarlo.gpu.free_colab','worker',str\(root\)\]"
            code, count = re.subn(pattern, lambda _: repr(replacement), code)
            if count != 1:
                raise ValueError('fake VM worker command missing')
        # The fake host can be macOS. Its completion record still comes from the worker.
        if "status='running'" in code:
            self.events.append('list')
            code = code[:code.index("else:\n try:\n  pid=")] + code[code.index('log='):]
        env = dict(os.environ, PYTHONPATH=str(self.root/'source'))
        done = subprocess.run([sys.executable, '-c', code], text=True, capture_output=True,
                              timeout=120, env=env, cwd=self.root.parent)
        if done.returncode:
            raise RuntimeError(done.stderr)
        return next(json.loads(line[9:]) for line in done.stdout.splitlines() if line.startswith('G5_ENTRY '))

    def stop(self):
        self.events.append('stop')


def fake_worker(root, phase):
    import numpy as np
    from chatcarlo.gpu import free_colab, free_entry

    class Driver:
        def __init__(self, job):
            self.job = job
            self.initialized_sha = job.condition['arrays']['data']['sha256']
            self.build = dict(job.condition['build'], device='Fake T4')

        def run(self, count, start):
            ledger = np.zeros((count, 7))
            ledger[:, :2] = 1.
            values = np.zeros(self.job.translated.grid.shape)
            values[1, 1, 1] = count
            observed = free_entry._expected(self.job, count, start, self.initialized_sha)
            return (dict(grid=values, ledger=ledger, counts=np.zeros((count, 5), dtype=np.int64),
                         outside=np.zeros(count)), dict(observed, build=self.build))

    class Audit:
        def __init__(self, root, condition):
            self.results = root/'results'

        def record(self, name, status):
            free_entry.write_record(self.results/name, dict(status=status, finished_at_unix=time.time()))

        def smoke(self):
            self.record('a7_compile.json', 'pass')
            self.record('a7_smoke.json', 'pass')

        def capture(self, batch, result, observed):
            if batch == 2 and phase == 'interrupt':
                self.record('a7_direct.json', 'failed')
                raise RuntimeError('intentional fake VM interruption')

        def compare(self):
            self.record('a7_direct.json', 'pass')

    free_colab.worker(root, driver_factory=Driver, audit_factory=Audit)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    a7 = commands.add_parser('a7')
    a7.add_argument('scene', type=Path)
    a7.add_argument('out', type=Path)
    fake = commands.add_parser('fake')
    fake.add_argument('scene', type=Path)
    fake.add_argument('out', type=Path)
    worker = commands.add_parser('worker')
    worker.add_argument('root', type=Path)
    worker.add_argument('phase', choices=('interrupt', 'resume'))
    args = parser.parse_args()
    if args.command == 'worker':
        fake_worker(args.root, args.phase)
        return 0

    if args.command == 'a7':
        env = dict(os.environ, CHATCARLO_B2_A7='1')
        return subprocess.run([sys.executable, '-m', 'chatcarlo', 'run', str(args.scene),
                               '--out', str(args.out)], env=env).returncode

    import yaml
    from chatcarlo.gpu import contracts, free_colab, free_entry, therapy_inputs
    text = args.scene.read_text()
    job = free_entry.load_job(free_entry.translate(yaml.safe_load(text), yaml_text=text),
                              therapy_inputs.DEFAULT_BUNDLE)
    contracts.require(args.out, job.condition, free_entry.verify)
    for phase in ('interrupt', 'resume'):
        client = FakeClient(args.out/f'fake-{phase}', phase)
        try:
            free_colab.run(args.out, job, client=client, poll_seconds=.1)
        except RuntimeError:
            if phase != 'interrupt' or ('download', 'a7_direct.json') not in client.events:
                raise
        assert client.events[-1] == 'stop'
    free_entry.collect(args.out/'results', job)
    print(args.out/'results/dose.npz')
    return 0


if __name__ == '__main__':
    sys.exit(main())
