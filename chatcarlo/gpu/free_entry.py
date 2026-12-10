"""Public B2 free geometry, approval, observed transport and absorbed dose."""
import argparse
import ctypes as ct
from dataclasses import dataclass
from hashlib import sha256 as hash_bytes
from itertools import product
import json
import math
import platform
import re
from pathlib import Path
import shutil
import subprocess
import tempfile
from types import SimpleNamespace

import numpy as np

from . import contracts, free, physics_sets, therapy, therapy_inputs, therapy_scene
from .condition import canonical, sha256
from .scene_route import _fixed, _keys, check_condition_sha
from .therapy_bundle import sha

DENSITIES = dict(water=1.0, lung=0.26, bone=1.85, lead=11.35)
MASS_METHOD = 'subsample-4x4x4'
FORMAT = 'chatcarlo-b2-free-entry-v1'
BATCHES = 100
GATE_COUNT = 1000
METHOD = 2
MAXSTEPS = 10_000_000
MEMBERS = ('condition.json', 'preview_snapshot.json', 'preview.html', 'bundle/manifest.json')
DOSE_ONLY = 'この経路は吸収線量だけ。--quantity dose を指定'


@dataclass
class Translation:
    raw: dict
    scene: free.Scene
    grid: free.Grid
    spectrum: str | dict
    display_sha256: str
    yaml_text: str | None


def _number(value, path, minimum=None):
    if (type(value) not in (float, int) or not math.isfinite(value)
            or (minimum is not None and value < minimum)):
        raise ValueError(f'{path}: 有限な数値が必要' + (f'（{minimum} 以上）' if minimum is not None else ''))
    return float(value)


def _vector(value, path, size, *, positive=False):
    if not isinstance(value, list) or len(value) != size:
        raise ValueError(f'{path}: {size} 個の数値が必要')
    result = tuple(_number(v, f'{path}[{i}]') for i, v in enumerate(value))
    if positive and min(result) <= 0:
        raise ValueError(f'{path}: 正の寸法が必要')
    return result


def _material(value, path):
    if value not in free.MATERIALS:
        raise ValueError(f'{path}: water | lung | bone | lead のみ')
    return value


def _solid(obj, path, world=None):
    kind = 'box' if world is None else obj.get('shape') if isinstance(obj, dict) else None
    extra = {'box': ('size_cm',), 'sphere': ('radius_cm',),
             'cylinder': ('radius_cm', 'height_cm', 'axis')}
    if kind not in ('box', 'sphere', 'cylinder'):
        raise ValueError(f'{path}.shape: box | cylinder | sphere のみ')
    required = ('center', *extra[kind])
    _keys(obj, path, required if world is None else (*required, 'name', 'shape', 'material'))
    center = _vector(obj['center'], f'{path}.center', 3)
    axis = 2
    if kind == 'box':
        half = tuple(v / 2 for v in _vector(obj['size_cm'], f'{path}.size_cm', 3, positive=True))
    else:
        radius = _vector([obj['radius_cm']], f'{path}.radius_cm', 1, positive=True)[0]
        half = [radius] * 3
        if kind == 'cylinder':
            if obj['axis'] not in ('x', 'y', 'z'):
                raise ValueError(f'{path}.axis: x | y | z のみ')
            axis = ('x', 'y', 'z').index(obj['axis'])
            half[axis] = _vector([obj['height_cm']], f'{path}.height_cm', 1, positive=True)[0] / 2
        half = tuple(half)
    if world is None:
        return center, half
    if not isinstance(obj['name'], str) or not obj['name']:
        raise ValueError(f'{path}.name: 空でない文字列が必要')
    material = _material(obj['material'], f'{path}.material')
    if any(abs(c - w) + r > h for c, w, r, h in zip(center, world.center, half, world.half)):
        raise ValueError(f'{path}: 物体が world の外にはみ出しています')
    return free.Solid(kind, center, half, material, DENSITIES[material], axis)


def _spectrum(source):
    if ('spectrum' in source) == ('energy_keV' in source):
        raise ValueError('source: spectrum と energy_keV のどちらか一方が必要')
    bins = source.get('spectrum')
    scaled = source
    if isinstance(bins, list) and bins:
        weights = []
        for i, row in enumerate(bins):
            path = f'source.spectrum[{i}]'
            _keys(row, path, ('low_keV', 'high_keV', 'weight'))
            for key in ('low_keV', 'high_keV', 'weight'):
                _number(row[key], f'{path}.{key}')
            if row['weight'] <= 0:
                raise ValueError(f'{path}.weight: 正の重みが必要')
            weights.append(row['weight'])
        maximum = max(weights)
        scaled = dict(source, spectrum=[dict(row, weight=w / maximum) for row, w in zip(bins, weights)])
    if 'energy_keV' in source:
        _number(source['energy_keV'], 'source.energy_keV')
    explicit = therapy_scene.spectrum_arrays(scaled)
    if explicit is None:
        return bins
    edges, cum = explicit
    _check_cumulative(cum)
    return dict(edges=edges.tolist(), cum=cum.tolist())


def _check_cumulative(cum):
    if not (len(cum) and np.isfinite(cum).all() and cum[-1] == 1
            and np.all(np.diff(cum, prepend=0) > 0)):
        raise ValueError('source.spectrum: 累積分布は有限、各 bin で増加、末尾は 1 が必要')


def translate(raw, *, yaml_text=None):
    """Translate the same public YAML for validation, approval, execution and display."""
    _keys(raw, '', ('physics', 'background', 'world', 'geometry', 'source', 'dose_grid', 'run'))
    _keys(raw['physics'], 'physics', ('specialization',), ('set',))
    _fixed(raw['physics']['specialization'], physics_sets.ELECTRON, 'physics.specialization')
    _fixed(raw['physics'].get('set', physics_sets.NAME), physics_sets.NAME, 'physics.set')
    background = _material(raw['background'], 'background')
    center, half = _solid(raw['world'], 'world')
    world = free.Solid('box', center, half, background, DENSITIES[background])
    if not isinstance(raw['geometry'], list):
        raise ValueError('geometry: 物体のリストが必要')
    objects = [_solid(obj, f'geometry[{i}]', world) for i, obj in enumerate(raw['geometry'])]

    source = raw['source']
    _keys(source, 'source', ('position', 'direction', 'field'), ('spectrum', 'energy_keV'))
    position = _vector(source['position'], 'source.position', 3)
    direction = _vector(source['direction'], 'source.direction', 3)
    if direction not in ((0, 0, 1), (0, 0, -1)):
        raise ValueError('source.direction: [0, 0, ±1] のみ')
    field = source['field']
    _keys(field, 'source.field', ('shape', 'size_cm', 'sid_cm'))
    _fixed(field['shape'], 'rect', 'source.field.shape')
    size = _vector(field['size_cm'], 'source.field.size_cm', 2, positive=True)
    sid = _number(field['sid_cm'], 'source.field.sid_cm')
    if sid <= 0:
        raise ValueError('source.field.sid_cm: 正の寸法が必要')
    spectrum = _spectrum(source)
    scene = free.Scene(world, objects, background, world.density,
                       (*position, direction[2], size[0] / 2, size[1] / 2, sid))

    _keys(raw['dose_grid'], 'dose_grid', ('resolution_cm',))
    width = _number(raw['dose_grid']['resolution_cm'], 'dose_grid.resolution_cm', .5)
    ratios = [size_cm / width for size_cm in raw['world']['size_cm']]
    shape = tuple(round(x) for x in ratios)
    if any(n < 1 or not math.isclose(ratio, n, rel_tol=1e-9) for ratio, n in zip(ratios, shape)):
        raise ValueError('dose_grid.resolution_cm: world の各辺を割り切る幅が必要')
    if math.prod(shape) > 250_000:
        raise ValueError('dose_grid.resolution_cm: ボクセルは 250000 個以下')
    grid = free.Grid(tuple(c - h for c, h in zip(center, half)), width, shape)
    if not np.isfinite(grid.low).all():
        raise ValueError('world: 有限な境界が必要')

    run = raw['run']
    _keys(run, 'run', ('histories', 'seed', 'engine'))
    if run['engine'] not in ('cpu_local', 'colab'):
        raise ValueError('run.engine: cpu_local | colab のみ')
    cap = 10_000_000 if run['engine'] == 'cpu_local' else 100_000_000
    n = run['histories']
    if type(n) is not int or not 0 < n <= cap or n % BATCHES:
        raise ValueError(f'run.histories: 正の整数で 100 の倍数、上限 {cap}')
    if type(run['seed']) is not int or not 0 <= run['seed'] < 2**64:
        raise ValueError('run.seed: uint64 が必要')
    display = dict(solids=scene.solids.tolist(), rho=scene.rho.tolist(),
                   background=scene.background, grid=grid.pack().tolist())
    return Translation(raw, scene, grid, spectrum, sha256(display), yaml_text)


def array_sha(array):
    return hash_bytes(np.ascontiguousarray(array)).hexdigest()


def source_hashes():
    from .therapy_entry import source_hashes as therapy_sources
    return {**therapy_sources(), **{f'free/{p.relative_to(free.HERE).as_posix()}': sha(p)
            for p in sorted(free.HERE.rglob('*')) if p.suffix in ('.py', '.h', '.cpp', '.cu')}}


def build_spec(engine):
    cpu = engine == 'cpu_local'
    name = 'cpu.cpp' if cpu else 'gpu.cu'
    flags = ('-O2', '-ffp-contract=off', '-std=c++11', '-shared', '-fPIC',
             *free.definitions()) if cpu else free.cuda_options()
    return dict(source_sha256=hash_bytes(free.source_text(name).encode()).hexdigest(), flags=list(flags))


@dataclass
class Job:
    translated: Translation
    materials: list
    arrays: dict
    condition: dict


def load_job(translated, bundle):
    materials, arrays, _, _, manifest = therapy_inputs.load(bundle, translated.spectrum)
    _check_cumulative(arrays['cum'])
    scene, grid = translated.scene, translated.grid
    # CPU and CUDA both receive this packing of the sealed material inputs.
    table_data, table_meta = therapy.pack(materials)
    buffers = dict(data=table_data, meta=table_meta, constants=arrays['constants'],
                   solids=scene.solids, rho=scene.rho, source=scene.source,
                   edges=arrays['edges'], cum=arrays['cum'], grid=grid.pack())
    run = translated.raw['run']
    condition = dict(format=FORMAT, scene=translated.raw, yaml=translated.yaml_text,
                     physics_set=manifest['physics_set'],
                     solids=scene.solids.tolist(), rho=scene.rho.tolist(), source=scene.source.tolist(),
                     object_order=[obj['name'] for obj in translated.raw['geometry']],
                     background=scene.background, grid=grid.pack().tolist(),
                     display_sha256=translated.display_sha256, densities=DENSITIES,
                     mass_method=MASS_METHOD, spectrum=translated.spectrum,
                     bundle_manifest=manifest, bundle_manifest_sha256=sha256(manifest),
                     sources=source_hashes(), method=METHOD, maxsteps=MAXSTEPS,
                     build=build_spec(run['engine']), **run)
    condition['batches'] = BATCHES
    condition['histories_per_batch'] = run['histories'] // BATCHES
    condition['arrays'] = {name: dict(sha256=array_sha(a), shape=list(a.shape), dtype=a.dtype.str)
                           for name, a in buffers.items()}
    return Job(translated, materials, arrays, condition)


def display_scene(translated):
    scene = translated.scene
    world = dict(name=f'世界 ({scene.world.material})', shape='box', material=scene.world.material,
                 center=list(scene.world.center), size_cm=[2*h for h in scene.world.half])
    source = translated.raw['source']
    if 'energy_keV' in source:
        energy = source['energy_keV']
        label = f'{energy:g} keV（単色）'
    elif isinstance(translated.spectrum, str):
        energy = 4000 if translated.spectrum == 'mohan4' else 10000
        label = translated.spectrum
    else:
        lo, hi = translated.spectrum['edges'][0] * 1000, translated.spectrum['edges'][-1] * 1000
        energy = hi
        label = f'{lo:g}〜{hi:g} keV（連続 bin）'
    raw = dict(geometry=[world, *translated.raw['geometry']],
               source=dict(source, spectrum=[dict(energy_keV=energy, weight=1)]))
    return SimpleNamespace(raw=raw, warnings=[]), label


def _check_display(translated, data):
    if str(data['display_sha256']) != translated.display_sha256:
        raise ValueError('display_sha256: .npz と YAML の幾何・格子が一致しません')
    grid = translated.grid
    if (not np.array_equal(data['shape'], grid.shape)
            or not np.array_equal(data['origin_cm'], grid.low)
            or data['voxel_size_cm'].shape != () or float(data['voxel_size_cm']) != grid.width):
        raise ValueError('origin_cm / shape / voxel_size_cm: .npz と YAML の格子が一致しません')


def display_geometry(translated, npz_path):
    from ..geometry import Geometry
    with np.load(npz_path, allow_pickle=False) as data:
        _check_display(translated, data)
    scene, _ = display_scene(translated)
    return Geometry(scene.raw['geometry'])


def _render(translated, panel='', overlay=None):
    from .. import preview
    from ..dose3d import DOSE_HEADER, DOSE_LEGEND, DOSE_JS
    from html import escape
    scene, label = display_scene(translated)
    data = preview.scene_to_json(scene, dose_overlay=overlay)
    data['beam']['energy_label'] = label
    encoded = json.dumps(data, ensure_ascii=False, allow_nan=False).replace('<', r'\u003c')
    return (preview._TEMPLATE.replace('__TITLE__', 'ChatCarlo 電子輸送')
            .replace('__SHARED_CANVAS_JS__', preview._SHARED_CANVAS_JS)
            .replace('__APPROVAL_PANEL__', f'<div style="white-space:pre-wrap">{escape(panel)}</div>' if panel else '')
            .replace('__DOSE_HEADER__', DOSE_HEADER if overlay else '')
            .replace('__DOSE_LEGEND__', DOSE_LEGEND if overlay else '')
            .replace('__DOSE_JS__', DOSE_JS if overlay else '')
            .replace('__DOSE_DRAW__', 'drawDose();' if overlay else '')
            .replace('__DATA__', encoded)), data


def prepare(out, job, bundle):
    repo = Path(__file__).resolve().parents[2]
    if out.resolve().is_relative_to(repo):
        raise ValueError('private therapy bundle must stay outside repository')
    if (out/'generation.json').exists() or (out/'approval.json').exists():
        raise ValueError('generated run directory cannot be overwritten')
    out.mkdir(parents=True, exist_ok=True)
    shutil.copytree(bundle, out/'bundle')
    condition = job.condition
    t = job.translated
    panel = (f'世界 {t.raw["world"]} / 背景 {t.raw["background"]}\n'
             f'線源 {t.raw["source"]}\n格子 {t.grid.shape} / {t.grid.width:g} cm / 原点 {t.grid.low}\n'
             f'密度 [g/cm³] {DENSITIES}（肺 0.26）\n'
             f'履歴数 {condition["histories"]} / 種 {condition["seed"]} / {condition["engine"]}\n'
             f'条件 SHA256 {sha256(condition)}')
    page, geometry = _render(t, panel=panel)
    contracts.write(out/'condition.json', condition)
    contracts.write(out/'preview_snapshot.json', dict(condition=condition, geometry=geometry))
    (out/'preview.html').write_text(page)
    contracts.seal(out, condition, MEMBERS)


def verify(out):
    """Verify this generation and rebuild its condition from the sealed bundle."""
    sealed = contracts.verify(out, MEMBERS)
    condition = json.loads((out/'condition.json').read_text())
    job = load_job(translate(condition['scene'], yaml_text=condition['yaml']), out/'bundle')
    if condition != sealed['condition'] or condition != job.condition:
        raise ValueError('generated condition/bundle/source mismatch')
    return sealed


def batch_identity(cond, batch):
    n = cond['histories_per_batch']
    return dict(condition_sha256=sha256(cond), batch=batch, count=n, start=batch*n)


def _expected(job, count, start, initialized_sha):
    cond = job.condition
    scene = job.translated.scene
    return dict(seed=cond['seed'], start=start, count=count, method=cond['method'],
                maxsteps=cond['maxsteps'], solids=scene.count, background=scene.background,
                spectrum_intervals=len(job.arrays['cum']), injected=False, ids=False,
                arrays=dict(cond['arrays'], data=dict(cond['arrays']['data'], sha256=initialized_sha)))


def _observe(job, args, *, cuda, cp=None):
    """Decode the actual ABI arguments before letting the transport kernel run."""
    names = ('data', 'meta', 'constants', 'solids', 'rho', 'source', 'edges', 'cum', 'grid')
    indices = (0, 1, 2, 3, 4, 5, 8, 9, 17)
    specs = job.condition['arrays']
    if (int(args[6]) + 1 != specs['solids']['shape'][0]
            or int(args[10]) != specs['cum']['shape'][0]
            or int(args[10]) + 1 != specs['edges']['shape'][0]):
        raise ValueError('observation mismatch: native array lengths')
    if cuda:
        if (tuple(args[18].shape) != job.translated.grid.shape
                or tuple(args[19].shape) != (int(args[14]),)):
            raise ValueError('observation mismatch: CUDA output lengths')
    elif int(args[19]) != math.prod(job.translated.grid.shape) or int(args[20]) != 0:
        raise ValueError('observation mismatch: CPU grid length or individual scoring')
    observed = dict(seed=int(args[12]), start=int(args[13]), count=int(args[14]),
                    method=int(args[11]), maxsteps=int(args[15]), solids=int(args[6]),
                    background=int(args[7]), spectrum_intervals=int(args[10]),
                    injected=bool(args[16]) if not cuda else False,
                    ids=(isinstance(args[16], cp.ndarray) or bool(args[16])) if cuda else False)
    arrays = {}
    for name, index in zip(names, indices):
        spec = specs[name]
        arg = args[index]
        if cuda:
            if (list(arg.shape) != spec['shape'] or arg.dtype.str != spec['dtype']
                    or not arg.flags.c_contiguous):
                raise ValueError(f'observation mismatch: CUDA {name} length or dtype')
            value = cp.asnumpy(arg)
        else:
            if not arg:
                raise ValueError(f'observation mismatch: null CPU {name}')
            element = np.ctypeslib.as_ctypes_type(np.dtype(spec['dtype']))
            value = np.ctypeslib.as_array((element * math.prod(spec['shape'])).from_address(arg))
        arrays[name] = dict(spec, sha256=array_sha(value))
    return dict(observed, arrays=arrays)


class Driver:
    def __init__(self, job, engine, device, initialized_sha, *, cuda=False):
        self.job = job
        self.engine = engine
        self.cuda = cuda
        self.initialized_sha = initialized_sha
        self.build = dict(engine.build, flags=list(engine.build['flags']), device=device)
        _check_build(job.condition, self.build)

    def run(self, count, start):
        job, engine = self.job, self.engine
        expected = _expected(job, count, start, self.initialized_sha)
        name = 'kernel' if self.cuda else 'run_native'
        native = getattr(engine, name)
        observed = None

        def invoke(args, launch):
            nonlocal observed
            observed = _observe(job, args, cuda=self.cuda, cp=engine.cp if self.cuda else None)
            contracts.check_observation(observed, expected, 'native call')
            return launch()

        def gpu_call(blocks, threads, args):
            if blocks != ((count+127)//128,) or threads != (128,):
                raise ValueError('observation mismatch: CUDA launch geometry')
            return invoke(args, lambda: native(blocks, threads, args))

        def cpu_call(*args):
            return invoke(args, lambda: native(*args))

        setattr(engine, name, gpu_call if self.cuda else cpu_call)
        try:
            result = engine.run(job.translated.scene, job.translated.grid, job.arrays, count,
                                seed=expected['seed'], start=start, method=expected['method'])
        finally:
            setattr(engine, name, native)
        contracts.check_observation(observed, expected, 'native result')
        return result, dict(observed, build=self.build)


def _check_build(cond, build):
    device = build.get('device')
    if (not isinstance(device, str) or not device
            or (cond['engine'] == 'colab' and 'T4' not in device)
            or build != dict(cond['build'], device=device)):
        raise ValueError('observation mismatch: build/device')


def cpu_driver(job, out):
    engine = free.CPU(tempfile.mkdtemp(prefix='build-', dir=out), job.materials, job.arrays)
    data, meta = _table_inputs(job)
    # The native initializer fills the table's log and counter slots in place.
    # Derive the expected bytes separately from the pinned, pre-initialization inputs.
    initialize = engine.lib.free_init
    initialize(data.ctypes.data_as(ct.c_void_p), meta.ctypes.data_as(ct.c_void_p),
               job.arrays['constants'].ctypes.data_as(ct.c_void_p), len(job.materials))
    return Driver(job, engine, platform.machine(), array_sha(data))


def cuda_driver(job, cp):
    engine = free.CUDA(cp, job.materials, job.arrays)
    device = cp.cuda.Device()
    name = cp.cuda.runtime.getDeviceProperties(device.id)['name']
    data, meta = _table_inputs(job)
    device_data, device_meta, constants = map(cp.asarray, (data, meta, job.arrays['constants']))
    module = cp.RawModule(code=free.source_text('gpu.cu'), options=free.cuda_options(), backend='nvrtc')
    module.get_function('free_init_gpu')((1,), (1,), (device_data, device_meta, constants, np.int32(len(job.materials))))
    device.synchronize()
    device_data.get(out=data)
    return Driver(job, engine, name.decode() if isinstance(name, bytes) else name,
                  array_sha(data), cuda=True)


def _table_inputs(job):
    data, meta = therapy.pack(job.materials)
    for name, array in (('data', data), ('meta', meta)):
        if array_sha(array) != job.condition['arrays'][name]['sha256']:
            raise ValueError(f'observation mismatch: packed {name}')
    return data, meta


def _check_health(health, count):
    # Same ledger columns and conservation formulas as the B1 worker.
    keys = {'unresolved', 'abnormal', 'side_exits', 'max_residual_MeV',
            'grid_MeV', 'outside_MeV', 'deposited_MeV'}
    if (set(health) != keys or not np.isfinite(list(health.values())).all()
            or min(health.values()) < 0 or health['unresolved'] or health['abnormal']
            or type(health['side_exits']) is not int or health['side_exits'] > count
            or health['max_residual_MeV'] > 1e-9
            or abs(health['grid_MeV'] + health['outside_MeV'] - health['deposited_MeV'])
            > 1e-9 * health['deposited_MeV']):
        raise ValueError('batch health: nonfinite values, unresolved histories or energy balance')


def _check_grid(grid, shape):
    if (grid.shape != shape or grid.dtype != np.float64 or not grid.flags.c_contiguous
            or not np.isfinite(grid).all() or np.any(grid < 0)):
        raise ValueError('batch grid: expected finite nonnegative C-order float64 grid')


def batch_health(result, grid, n):
    ledger, counts, values, outside = (result[k] for k in ('ledger', 'counts', 'grid', 'outside'))
    _check_grid(values, grid.shape)
    if (ledger.shape != (n, 7) or counts.shape != (n, 5) or outside.shape != (n,)
            or not all(np.isfinite(x).all() for x in (ledger, counts, outside))
            or np.any(outside < 0)):
        raise ValueError('batch history health: shape or nonfinite values')
    residual = ledger[:, 0] - ledger[:, 1] - ledger[:, 2] - ledger[:, 3] - ledger[:, 4]
    health = dict(unresolved=int(np.count_nonzero(ledger[:, 3])),
                  abnormal=int(np.count_nonzero(counts[:, 2])),
                  side_exits=int(np.count_nonzero(counts[:, 4])),
                  max_residual_MeV=float(max(np.abs(residual).max(), np.abs(ledger[:, 6]).max())),
                  grid_MeV=float(values.sum()), outside_MeV=float(outside.sum()),
                  deposited_MeV=float(ledger[:, 1].sum()))
    _check_health(health, n)
    return health


def write_record(path, record):
    pending = path.with_suffix('.pending')
    contracts.write(pending, dict(record, record_sha256=sha256(record)))
    pending.replace(path)


def read_record(path):
    record = json.loads(path.read_text())
    if record.pop('record_sha256', None) != sha256(record):
        raise ValueError(f'{path.name}: record SHA256 mismatch')
    return record


def _check_observation(job, observation, count, start, name, gate=None):
    observed = dict(observation)
    build = observed.pop('build', {})
    _check_build(job.condition, build)
    table_sha = observed['arrays']['data']['sha256']
    if not isinstance(table_sha, str) or not re.fullmatch('[0-9a-f]{64}', table_sha):
        raise ValueError(f'observation mismatch: {name} initialized table SHA256')
    if gate is not None:
        gate_observed = gate['observed']
        if build != gate_observed['build'] or table_sha != gate_observed['arrays']['data']['sha256']:
            raise ValueError(f'observation mismatch: {name} gate build or initialized tables')
    contracts.check_observation(observed, _expected(job, count, start, table_sha), name)


def read_gate(out, job):
    path = out/'gates.json'
    if not path.exists():
        return None
    gate = read_record(path)
    if gate['condition_sha256'] != sha256(job.condition) or gate['status'] != 'pass':
        raise ValueError('gates.json: resume requires matching condition and passing gate')
    _check_health(gate['health'], GATE_COUNT)
    _check_observation(job, gate['observed'], GATE_COUNT, 0, 'gate')
    return gate


def save_batch(out, job, key, result, observed, gate):
    n = key['count']
    _check_observation(job, observed, n, key['start'], 'batch', gate)
    health = batch_health(result, job.translated.grid, n)
    p = out/f'batch_{key["batch"]:03d}.npz'
    pending = p.with_suffix('.pending.npz')
    # Remove any orphan receipt before publishing its replacement NPZ.
    p.with_suffix('.json').unlink(missing_ok=True)
    np.savez_compressed(pending, grid=result['grid'], outside_MeV=health['outside_MeV'],
                        deposited_MeV=health['deposited_MeV'])
    pending.replace(p)
    write_record(p.with_suffix('.json'), dict(identity=key, sha256=sha(p), observed=observed, health=health))


def read_batch(out, job, batch, gate):
    p = out/f'batch_{batch:03d}.npz'
    rp = p.with_suffix('.json')
    if not p.exists() or not rp.exists():
        return None
    key = batch_identity(job.condition, batch)
    receipt = read_record(rp)
    if receipt['identity'] != key or receipt['sha256'] != sha(p):
        raise ValueError(f'{p.name}: batch identity/SHA256 mismatch')
    _check_observation(job, receipt['observed'], key['count'], key['start'], p.name, gate)
    health = receipt['health']
    _check_health(health, key['count'])
    with np.load(p, allow_pickle=False) as z:
        if set(z.files) != {'grid', 'outside_MeV', 'deposited_MeV'}:
            raise ValueError(f'{p.name}: batch keys mismatch')
        grid = z['grid']
        _check_grid(grid, job.translated.grid.shape)
        if (grid.sum() != health['grid_MeV'] or
                any(z[k].shape != () or float(z[k]) != health[k] for k in ('outside_MeV', 'deposited_MeV'))):
            raise ValueError(f'{p.name}: batch health summary mismatch')
    return grid, receipt


def check_results(out, job):
    gate = read_gate(out, job)
    permitted = {f'batch_{i:03d}{suffix}' for i in range(BATCHES) for suffix in ('.npz', '.json')}
    batch_files = {p.name for p in out.glob('batch_*') if not p.name.endswith(('.pending', '.pending.npz'))}
    if batch_files - permitted or (batch_files and gate is None):
        raise ValueError('unexpected batch name or missing matching gate')
    completed = out/'receipt.json'
    if completed.exists():
        final = read_record(completed)
        if final['condition_sha256'] != sha256(job.condition) or final['sha256'] != sha(out/'dose.npz'):
            raise ValueError('final receipt condition/SHA256 mismatch')
        if final['batches'] != list(range(BATCHES)):
            raise ValueError('final receipt batch inventory mismatch')
        for batch in final['batches']:
            if not any(f'batch_{batch:03d}{suffix}' in batch_files for suffix in ('.npz', '.json')):
                raise ValueError(f'batch_{batch:03d}: missing completed batch')
    return gate


def run_batches(out, job, driver_factory, *, on_result=None):
    out.mkdir(parents=True, exist_ok=True)
    gate = check_results(out, job)
    missing = [i for i in range(BATCHES) if read_batch(out, job, i, gate) is None]
    if gate is not None and not missing:
        return
    driver = driver_factory()
    if gate is None:
        result, observed = driver.run(GATE_COUNT, 0)
        health = batch_health(result, job.translated.grid, GATE_COUNT)
        gate = dict(condition_sha256=sha256(job.condition), status='pass', health=health, observed=observed)
        write_record(out/'gates.json', gate)
    else:
        # A resumed engine must agree with the saved gate before doing any work.
        _check_observation(job, dict(_expected(job, GATE_COUNT, 0, driver.initialized_sha),
                                     build=driver.build), GATE_COUNT, 0, 'resume', gate)
    for b in missing:
        key = batch_identity(job.condition, b)
        result, observed = driver.run(key['count'], key['start'])
        save_batch(out, job, key, result, observed, gate)
        if on_result is not None:
            on_result(b, result, observed)


def mass_grid(scene, grid):
    from .free.reference import locate
    ijk = np.indices(grid.shape).reshape(3, -1).T
    corners = np.asarray(grid.low) + ijk * grid.width
    mass = np.zeros(len(corners))
    for offset in product((.125, .375, .625, .875), repeat=3):
        _, material = locate(scene, corners + np.asarray(offset)*grid.width)
        if np.any(material < 0):
            raise ValueError('mass_g: scoring point outside world')
        mass += scene.rho[material]
    return mass.reshape(grid.shape) * (grid.width**3 / 64)


def dose_from_energy(energy, mass, n):
    if np.any(mass <= 0) or not np.isfinite(mass).all():
        raise ValueError('mass_g: positive finite mass required')
    return energy * 1.602176634e-10 / mass / n


def collect(out, job):
    from ..tally import relative_error
    cond, t = job.condition, job.translated
    gate = check_results(out, job)
    if gate is None:
        raise ValueError('missing completed gate')
    energy = np.zeros(t.grid.shape)
    squares = np.zeros_like(energy)
    hits = np.zeros(t.grid.shape, dtype=np.int64)
    maximum = np.zeros_like(energy)
    minimum = np.full_like(energy, np.inf)
    n = 0
    for b in range(BATCHES):
        batch = read_batch(out, job, b, gate)
        if batch is None:
            raise ValueError(f'batch_{b:03d}: missing completed batch')
        grid, receipt = batch
        count = receipt['identity']['count']
        energy += grid
        squares += grid**2 / count
        hits += grid > 0
        np.minimum(minimum, grid, out=minimum)
        np.maximum(maximum, grid, out=maximum)
        n += count
    if n != cond['histories']:
        raise ValueError('history count mismatch')
    mass = mass_grid(t.scene, t.grid)
    dose = dose_from_energy(energy, mass, n)
    relative = relative_error(energy, squares, BATCHES, n)
    # The moment formula can leave a positive roundoff residual for constant batches.
    relative[(hits > 0) & (minimum == maximum)] = 0
    quantities = dict(quantity='absorbed-dose', unit='Gy/history', normalization='per-history',
                      energy_unit='MeV', mass_unit='g', mass_method=MASS_METHOD, densities=DENSITIES)
    path = out/'dose.npz'
    pending = path.with_suffix('.pending.npz')
    np.savez_compressed(pending, origin_cm=t.grid.low, shape=t.grid.shape, voxel_size_cm=t.grid.width,
                        dose_per_history_Gy=dose, rel_err_dose=relative, n_batches=BATCHES,
                        n_batches_hit=hits, energy_MeV=energy, mass_g=mass, n_histories=n,
                        condition_sha256=sha256(cond), display_sha256=t.display_sha256,
                        physics_set=cond['physics_set']['name'], quantities=canonical(quantities))
    pending.replace(path)
    write_record(out/'receipt.json', dict(condition_sha256=sha256(cond), sha256=sha(path),
                                         quantities=quantities, batches=list(range(BATCHES))))


def execute(out, job, *, client=None):
    contracts.require(out, job.condition, verify)
    results = out/'results'
    if job.condition['engine'] == 'cpu_local':
        run_batches(results, job, lambda: cpu_driver(job, out))
    else:
        from . import free_colab
        free_colab.run(out, job, client=client)
    collect(results, job)


def main(argv, *, scene, yaml_text):
    parser = argparse.ArgumentParser(prog='chatcarlo (electron-transport)')
    commands = parser.add_subparsers(dest='command', required=True)
    for name in ('validate', 'preview', 'approve', 'run'):
        command = commands.add_parser(name)
        command.add_argument('scene')
        if name in ('preview', 'run'):
            command.add_argument('-o', '--out', type=Path)
        if name == 'preview':
            command.add_argument('--dose', type=Path)
            command.add_argument('--quantity', choices=('dose', 'h10'))
        if name == 'approve':
            command.add_argument('--preview', required=True, type=Path)
    args = parser.parse_args(argv)
    translated = translate(scene, yaml_text=yaml_text)
    if args.command == 'validate':
        print(f'OK: {args.scene}（物体 {translated.scene.count} 個 / 格子 {translated.grid.shape} / 密度 [g/cm³] {DENSITIES}、肺 0.26）')
        return 0
    if args.command == 'preview' and args.dose:
        from ..dose3d import build_explicit_dose_overlay
        if args.quantity != 'dose':
            raise ValueError(DOSE_ONLY)
        grid = translated.grid
        with np.load(args.dose, allow_pickle=False) as data:
            _check_display(translated, data)
        adapter, _ = display_scene(translated)
        overlay = build_explicit_dose_overlay(args.dose, adapter, grid.low, grid.width, grid.shape, mask_air=False)
        target = args.out or args.dose.with_name(args.dose.stem+'_3d.html')
        page, _ = _render(translated, overlay=overlay)
        target.write_text(page)
        print(f'3D表示: {target}')
        return 0

    bundle = therapy_inputs.DEFAULT_BUNDLE
    job = load_job(translated, bundle)
    out = getattr(args, 'out', None) or Path.home()/'.cache/chatcarlo/b2/runs'/sha256(job.condition)[:12]
    if args.command == 'approve':
        check_condition_sha(args.preview, job.condition)
        contracts.approve(args.preview, verify)
        print(f'承認記録: {args.preview / "approval.json"}')
    elif args.command == 'preview':
        prepare(out, job, bundle)
        print(f'3D表示: {out / "preview.html"}')
    else:
        if (out/'approval.json').exists():
            check_condition_sha(out, job.condition)
        try:
            execute(out, job)
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(f'CPU build failed: {exc.stderr}') from exc
        print(f'結果: {out / "results/dose.npz"}')
    return 0
