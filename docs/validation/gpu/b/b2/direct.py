"""Same-VM A7 oracle for the registered mixed scene."""
from pathlib import Path
import time

import numpy as np

from chatcarlo.gpu import free, therapy_inputs
from chatcarlo.gpu.condition import sha256
from chatcarlo.gpu.free_entry import write_record
from chatcarlo.gpu.therapy_bundle import sha

BATCH_IDS = (0, 49, 99)
SEED = 2026120931
COUNT = 10_000


def inputs(bundle):
    # Read the sealed inputs directly and construct the scene independently of the CLI.
    materials, arrays, _, _, manifest = therapy_inputs.load(bundle, 'mohan4')
    world = free.Solid('box', (0, 0, 20), (30, 30, 20), 'water', 1.)
    objects = (free.Solid('cylinder', (3, 0, 20), (3, 3, 10), 'bone', 1.85),
               free.Solid('sphere', (-4, 0, 22), (5, 5, 5), 'lung', .26),
               free.Solid('box', (0, 0, 8), (5, 5, 2), 'water', 1.))
    scene = free.Scene(world, objects, 'water', 1., (0, 0, 140, -1, 5, 5, 100))
    return scene, free.Grid((-30., -30., 0.), 1., (60, 60, 40)), materials, arrays, manifest


def differences(actual, reference, tolerance):
    histories = {key: (actual[key].dtype == reference[key].dtype
                       and actual[key].shape == reference[key].shape
                       and actual[key].tobytes() == reference[key].tobytes())
                 for key in ('outside', 'ledger', 'counts')}
    grid = reference['grid']
    error = np.abs(actual['grid'] - grid)
    total = float(grid.sum())
    max_delta, l1_delta = float(error.max()), float(error.sum())
    limit = tolerance * total
    return dict(histories=histories, grid_reference_MeV=total, max_delta_MeV=max_delta,
                l1_delta_MeV=l1_delta, limit_MeV=limit, tolerance=tolerance,
                passed=all(histories.values()) and max_delta <= limit and l1_delta <= limit)


class Audit:
    def __init__(self, root, condition):
        import cupy as cp

        self.cp = cp
        self.root = root
        self.results = root/'results'
        self.condition = condition
        self.actual = {}
        self.scene, self.grid, self.materials, self.arrays, manifest = inputs(root/'bundle')
        self.bundle_sha = sha256(manifest)
        if (condition['seed'] != SEED or condition['histories'] != 1_000_000
                or condition['engine'] != 'colab' or condition['spectrum'] != 'mohan4'
                or condition['solids'] != self.scene.solids.tolist()
                or condition['rho'] != self.scene.rho.tolist()
                or condition['source'] != self.scene.source.tolist()
                or condition['grid'] != self.grid.pack().tolist()
                or condition['bundle_manifest_sha256'] != self.bundle_sha):
            raise ValueError('A7 requires the registered Mohan4 scene and sealed bundle')
        properties = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
        self.device = properties['name']
        if isinstance(self.device, bytes):
            self.device = self.device.decode()
        if 'T4' not in self.device:
            raise ValueError(f'A7 requires T4, got {self.device}')

    def _direct(self, batch):
        return self.engine.run(self.scene, self.grid, self.arrays, COUNT, method=2,
                               seed=SEED, start=batch * COUNT)

    def _record(self, name, report):
        write_record(self.results/name, dict(report, device=self.device,
                                            bundle_manifest_sha256=self.bundle_sha,
                                            bundle_manifest_file_sha256=sha(self.root/'bundle/manifest.json'),
                                            script_sha256=sha(Path(__file__)),
                                            finished_at_unix=time.time()))

    def smoke(self):
        start = time.time()
        builds = {}
        for observe in (False, True):
            try:
                engine = free.CUDA(self.cp, self.materials, self.arrays, observe=observe)
                builds[str(observe)] = dict(engine.build, status='pass')
                if not observe:
                    self.engine = engine
            except Exception as exc:
                builds[str(observe)] = dict(status='failed', error=str(exc))
        passed = all(build['status'] == 'pass' for build in builds.values())
        self._record('a7_compile.json', dict(status='pass' if passed else 'failed',
                                            started_at_unix=start, builds=builds))
        if not passed:
            raise RuntimeError('A7 compile smoke failed')
        source_sha = self.engine.build['source_sha256']
        if source_sha != self.condition['build']['source_sha256']:
            raise ValueError('A7 expanded source SHA256 mismatch')
        start = time.time()
        report = differences(self._direct(0), self._direct(0), 1e-10)
        self._record('a7_smoke.json', dict(status='pass' if report['passed'] else 'failed',
                                          started_at_unix=start, source_sha256=source_sha, **report))
        if not report['passed']:
            raise RuntimeError('A7 repeated direct run exceeded the registered smoke threshold')

    def capture(self, batch, result, observed):
        if batch in BATCH_IDS:
            self.actual[batch] = (result, observed['build'])

    def compare(self):
        start = time.time()
        reports = {}
        source_sha = self.engine.build['source_sha256']
        for batch in BATCH_IDS:
            actual, build = self.actual[batch]
            if build['device'] != self.device or build['source_sha256'] != source_sha:
                raise ValueError('A7 production device/source SHA256 mismatch')
            reports[str(batch)] = dict(differences(actual, self._direct(batch), 1e-9),
                                       count=COUNT, start=batch*COUNT, seed=SEED)
        passed = all(report['passed'] for report in reports.values())
        self._record('a7_direct.json', dict(status='pass' if passed else 'failed', batches=reports,
                                           started_at_unix=start, source_sha256=source_sha))
        if not passed:
            raise RuntimeError('A7 direct comparison exceeded the registered threshold')
