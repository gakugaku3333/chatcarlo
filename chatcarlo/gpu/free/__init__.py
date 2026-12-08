"""B0 free-geometry electron transport, with MeV scoring.

The entry is a validation API for the CPU twin and CUDA kernel.
"""
import ctypes as ct
from dataclasses import dataclass
import hashlib
from pathlib import Path
import re
import shutil
import subprocess
import sys

import numpy as np

from .. import physics_sets, therapy, therapy_bundle
from .observe import observe_text

HERE = Path(__file__).resolve().parent
MATERIALS = therapy_bundle.NAMES
SEED = 20261208
TRACE_CAPACITY = 20000
TRACE_WIDTH = 10
DEPTH_WIDTH = 750
PTR = ct.c_void_p
INT = ct.c_int
U64 = ct.c_uint64


def material_id(name):
    if name not in MATERIALS:
        raise ValueError(f'B0 material must be one of {MATERIALS}')
    return MATERIALS.index(name)


@dataclass(frozen=True)
class Solid:
    kind: str
    center: tuple
    half: tuple
    material: str
    density: float
    axis: int = 2

    def pack(self):
        if self.kind not in ('box', 'cylinder', 'sphere') or self.axis not in (0, 1, 2):
            raise ValueError('B0 solid kind or axis')
        if len(self.center) != 3 or len(self.half) != 3:
            raise ValueError('solid coordinates require three components')
        if not np.isfinite([*self.center, *self.half, self.density]).all() or min(self.half) <= 0 or self.density <= 0:
            raise ValueError('solid half sizes and density must be positive and finite')
        radial = [self.half[k] for k in range(3) if self.kind == 'sphere' or k != self.axis]
        if self.kind != 'box' and min(radial) != max(radial):
            raise ValueError('B0 cylinders and spheres require a single radius')
        return [*self.center, *self.half, ('box', 'cylinder', 'sphere').index(self.kind),
                self.axis, material_id(self.material)]


class Scene:
    def __init__(self, world, objects, background, background_density, source):
        if world.kind != 'box' or world.material != background or world.density != background_density:
            raise ValueError('world must be a box of the explicit background material and density')
        self.world, self.objects = world, tuple(objects)
        self.count, self.background = len(self.objects), material_id(background)
        self.solids = np.array([world.pack(), *(obj.pack() for obj in self.objects)], dtype=np.float64)
        self.rho = np.zeros(len(MATERIALS))
        self.rho[self.background] = background_density
        for obj in self.objects:
            mid = material_id(obj.material)
            if self.rho[mid] not in (0., obj.density):
                raise ValueError('B0 requires one density per material')
            self.rho[mid] = obj.density
        self.source = np.array(source, dtype=np.float64)
        if (self.source.shape != (7,) or not np.isfinite(self.source).all()
                or self.source[3] not in (-1., 1.) or np.any(self.source[4:] <= 0)):
            raise ValueError('source requires xyz, axial direction, field half sizes, and SSD')


def slab():
    world = Solid('box', (0, 0, 15), (1000, 1000, 15), 'water', 1.)
    return Scene(world, (world,), 'water', 1., (0, 0, -100, 1, 5, 5, 100))


def mixed():
    world = Solid('box', (0, 0, 20), (30, 30, 20), 'water', 1.)
    objects = (Solid('cylinder', (3, 0, 20), (3, 3, 10), 'bone', 1.85),
               Solid('sphere', (-4, 0, 22), (5, 5, 5), 'lung', .26),
               Solid('box', (0, 0, 8), (5, 5, 2), 'water', 1.))
    return Scene(world, objects, 'water', 1., (0, 0, 140, -1, 5, 5, 100))


@dataclass(frozen=True)
class Grid:
    low: tuple
    width: float
    shape: tuple

    def pack(self):
        if (len(self.low) != 3 or len(self.shape) != 3 or
                not np.isfinite([*self.low, self.width, *self.shape]).all() or self.width <= 0 or
                any(x <= 0 or x != int(x) for x in self.shape)):
            raise ValueError('grid requires finite origin, positive width and three positive integer sizes')
        return np.array([*self.low, self.width, *self.shape], dtype=np.float64)


def scoring_grid(depth=40):
    return Grid((-15., -15., 0.), .5, (60, 60, depth*2))


def source_text(entry, observe=False):
    """Expand the same package headers for native CPU builds and NVRTC."""
    def expand(path, active=()):
        if path in active:
            return ""
        text = path.read_text()
        if path.name == 't2_kernel.h':
            text = text.split('#else\n', 1)[1].rsplit('\n#endif // T2_SEED', 1)[0]
        if observe and path in (HERE/'kernel.h', HERE.parent/'t2_kernel.h'):
            text = observe_text(text, slab=path == HERE.parent/'t2_kernel.h')
        return re.sub(r'^#include "([^"]+)"$', lambda m: expand((path.parent/m[1]).resolve(), (*active, path)),
                      text, flags=re.MULTILINE)

    return expand(HERE/entry)


def definitions(observe=False, fault=0):
    declared = physics_sets.declaration(therapy.NAME, specialization=physics_sets.ELECTRON)
    return ('-DP5_RNG_PHILOX', '-DP8G_STACK_CAP=18', '-DT2_FIELD=1',
            f'-DG5_SET_ID={declared["id"]}', f'-DG5_SET_TAG={declared["tag"]}ULL',
            f'-DFREE_OBSERVE={int(observe)}', f'-DFREE_FAULT={fault}')


def cuda_options(observe=False):
    return (*definitions(observe), '-DP5_GPU', '--fmad=false', '--std=c++11')


def _pointer(array):
    return None if array is None else array.ctypes.data


def _slab_geometry(arrays):
    return therapy.Geometry(*[arrays[k].ctypes.data_as(t) for k, t in therapy.Geometry._fields_[:8]],
                            *map(int, arrays['sizes']), 1, 1, 1.)


def _native(lib, name, arguments, result=None):
    function = getattr(lib, name)
    function.argtypes, function.restype = arguments, result
    return function


def _check_interval(n, seed, start):
    if not 0 < n < 2**31 or not 0 <= seed < 2**64 or not 0 <= start < start+n <= 2**64:
        raise ValueError('history interval or seed out of range')


class CPU:
    def __init__(self, work, materials=None, arrays=None, *, observe=False, fault=0):
        self.observe = observe
        src = source_text('cpu.cpp', observe)
        flags = ('-O2', '-ffp-contract=off', '-std=c++11', '-shared', '-fPIC', *definitions(observe, fault))
        self.build = dict(source_sha256=hashlib.sha256(src.encode()).hexdigest(), flags=flags)
        self.identity = hashlib.sha256(repr(self.build).encode()).hexdigest()
        work = Path(work)
        work.mkdir(parents=True, exist_ok=True)
        library = work/(self.identity+('.dylib' if sys.platform == 'darwin' else '.so'))
        if not library.exists():
            compiler = shutil.which('clang++') or shutil.which('g++')
            if compiler is None:
                raise RuntimeError('clang++ or g++ is required for the CPU twin')
            subprocess.run([compiler, *flags, '-x', 'c++', '-', '-o', str(library)],
                           input=src, text=True, check=True, capture_output=True)
        self.lib = ct.CDLL(str(library))
        self.run_native = _native(self.lib, 'free_cpu',
            [PTR]*6+[INT]*2+[PTR]*2+[INT]*2+[U64]*2+[INT]*2+[PTR]*3+[INT]*2+[PTR]*5)
        self.slab_native = _native(self.lib, 'free_slab_cpu',
            [PTR]*5+[U64]*2+[INT]*2+[PTR]*6)
        self.geometry_native = _native(self.lib, 'free_geometry',
            [PTR]*2+[INT]*2+[PTR, INT, ct.c_double, INT, PTR])
        self.destination_native = _native(self.lib, 'free_destination_cpu',
            [PTR]*2+[INT]*2+[PTR]*3+[INT], INT)
        self.transition_native = _native(self.lib, 'free_transition_cpu',
            [PTR]*5+[INT]*2+[PTR, U64, PTR])
        self.score_native = _native(self.lib, 'free_score_cpu', [PTR, PTR, INT, PTR, PTR])
        if materials is not None:
            self.tables = therapy.pack(materials)
            self.constants = np.ascontiguousarray(arrays['constants'], dtype=np.float64)
            self.table_args = (*map(_pointer, self.tables), _pointer(self.constants))
            _native(self.lib, 'free_init', [PTR]*3+[INT])(*self.table_args, len(materials))

    @staticmethod
    def scene_args(scene):
        return _pointer(scene.solids), _pointer(scene.rho), scene.count, scene.background

    def geometry(self, scene, rays, physical=np.inf, method=1):
        rays = np.ascontiguousarray(rays, dtype=np.float64).reshape(-1, 6)
        rows = np.empty((len(rays), 7))
        self.geometry_native(*self.scene_args(scene), _pointer(rays), len(rays), physical, method, _pointer(rows))
        return rows

    def destination(self, scene, p, u, incoming, old):
        vectors = [np.ascontiguousarray(x, dtype=np.float64) for x in (p, u, incoming)]
        return self.destination_native(*self.scene_args(scene), *map(_pointer, vectors), old)

    def transition(self, scene, state, seed):
        a = np.array(state, dtype=np.float64, copy=True)
        out = np.empty(6)
        self.transition_native(*self.table_args, *self.scene_args(scene), _pointer(a), seed, _pointer(out))
        return a, out

    @staticmethod
    def outputs(n, trace, depth):
        return dict(ledger=np.zeros((n, 7)), counts=np.zeros((n, 5), np.int64),
                    trace=np.empty((n, TRACE_CAPACITY, TRACE_WIDTH)) if trace else None,
                    depth=np.empty((n, DEPTH_WIDTH)) if depth else None)

    def run(self, scene, grid, arrays, n, *, seed=SEED, start=0, method=1, trace=False,
            depth=False, individual=False, injected=None, maxsteps=10_000_000):
        _check_interval(n, seed, start)
        if method not in (1, 2) or (trace and not self.observe):
            raise ValueError('invalid boundary method or trace build')
        if injected is not None:
            injected = np.ascontiguousarray(injected, dtype=np.float64)
            if injected.shape != (n, 23) or not np.isfinite(injected).all():
                raise ValueError('injected states must be finite n by 23')
        out = self.outputs(n, trace, depth)
        spec = grid.pack()
        out['grid'] = np.zeros((n, *grid.shape) if individual else grid.shape)
        out['outside'] = np.zeros(n)
        self.run_native(*self.table_args, _pointer(scene.solids), _pointer(scene.rho), _pointer(scene.source),
                        scene.count, scene.background, _pointer(arrays['edges']), _pointer(arrays['cum']),
                        len(arrays['cum']), method, seed, start, n, maxsteps, _pointer(injected), _pointer(spec),
                        _pointer(out['grid']), int(np.prod(grid.shape)), int(individual),
                        *[_pointer(out[k]) for k in ('outside', 'ledger', 'counts', 'trace', 'depth')])
        return out

    def run_slab(self, arrays, field, n, *, seed=SEED, start=0, trace=False, depth=False):
        _check_interval(n, seed, start)
        if trace and not self.observe:
            raise ValueError('trace build required')
        out = self.outputs(n, trace, depth)
        geo = _slab_geometry(arrays)
        out['field'] = np.zeros(3420)
        outside = np.zeros(15)
        self.slab_native(*self.table_args, ct.byref(geo), ct.byref(field), seed, start, n, 10_000_000,
                         _pointer(out['field']), _pointer(outside),
                         *[_pointer(out[k]) for k in ('ledger', 'counts', 'trace', 'depth')])
        return out

    def score(self, grid, records):
        spec = grid.pack()
        records = np.ascontiguousarray(records, dtype=np.float64).reshape(-1, 8)
        out, outside = np.zeros(grid.shape), np.zeros(1)
        self.score_native(_pointer(spec), _pointer(records), len(records), _pointer(out), _pointer(outside))
        return out, float(outside[0])


class CUDA:
    def __init__(self, cp, materials, arrays, *, observe=False):
        self.cp, self.observe = cp, observe
        src, options = source_text('gpu.cu', observe), cuda_options(observe)
        self.build = dict(source_sha256=hashlib.sha256(src.encode()).hexdigest(), flags=options)
        module = cp.RawModule(code=src, options=options, backend='nvrtc')
        module.compile()
        self.kernel = module.get_function('free_gpu')
        self.scorer = module.get_function('free_score_gpu')
        data, meta = therapy.pack(materials)
        self.table_args = tuple(map(cp.asarray, (data, meta, arrays['constants'])))
        module.get_function('free_init_gpu')((1,), (1,), (*self.table_args, np.int32(len(materials))))
        cp.cuda.Device().synchronize()

    def run(self, scene, grid, arrays, n, *, method, seed=SEED, start=0, trace=False,
            ids=None, timing=False):
        _check_interval(n, seed, start)
        if method not in (1, 2) or (trace and not self.observe):
            raise ValueError('invalid boundary method or trace build')
        cp, null = self.cp, np.uint64(0)
        out = dict(grid=cp.zeros(grid.shape), outside=cp.zeros(n))
        if not timing:
            out.update(ledger=cp.zeros((n, 7)), counts=cp.zeros((n, 5), cp.int64))
        if trace:
            out['trace'] = cp.empty((n, TRACE_CAPACITY, TRACE_WIDTH))
        i = np.int32
        args = (*self.table_args, cp.asarray(scene.solids), cp.asarray(scene.rho), cp.asarray(scene.source),
                i(scene.count), i(scene.background), cp.asarray(arrays['edges']), cp.asarray(arrays['cum']),
                i(len(arrays['cum'])), i(method), np.uint64(seed), np.uint64(start), i(n), i(10_000_000),
                null if ids is None else cp.asarray(ids, dtype=cp.int64), cp.asarray(grid.pack()),
                *[out.get(k, null) for k in ('grid', 'outside', 'ledger', 'counts', 'trace')],
                np.bool_(self.observe and not timing))
        before, after = cp.cuda.Event(), cp.cuda.Event()
        before.record()
        self.kernel(((n+127)//128,), (128,), args)
        after.record()
        after.synchronize()
        elapsed = cp.cuda.get_elapsed_time(before, after)/1000
        return {'kernel_s': elapsed, **({k: cp.asnumpy(a) for k, a in out.items()} if not timing else {})}

    def score(self, grid, records):
        cp = self.cp
        n = len(records)
        out, outside = cp.zeros(grid.shape), cp.zeros(1)
        self.scorer(((n+127)//128,), (128,),
                    (cp.asarray(grid.pack()), cp.asarray(records), np.int32(n), out, outside))
        return cp.asnumpy(out), float(cp.asnumpy(outside)[0])


class BatchScores:
    """Outer batch sums and sums of squares, in MeV and MeV²."""
    def __init__(self, grid):
        self.sum = np.zeros(grid.shape)
        self.sum2 = np.zeros(grid.shape)
        self.outside = 0.
        self.outside2 = 0.
        self.batches = 0

    def add(self, result):
        grid = result['grid']
        outside = result['outside'].sum()
        self.sum += grid
        self.sum2 += grid*grid
        self.outside += outside
        self.outside2 += outside*outside
        self.batches += 1
