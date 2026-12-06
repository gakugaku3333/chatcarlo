"""One T4 session for C3 compile smoke, R4 agreement, and R5 event timing."""
import argparse
import hashlib
import importlib
import inspect
import json
import re
import shutil
import statistics
import subprocess
import sys
import tarfile
import tempfile
import time
import uuid
from pathlib import Path
from unittest.mock import patch

import numpy as np

import c3_gate as gate
from a0_speed import EventDelegate
from a1_speed import measure as measure_old
from chatcarlo.gpu import bundle, colab_driver, core, g2_core, validation

HERE = Path(__file__).resolve().parent
MODES = ('compile', 'r4', 'r5')
VERSIONS = ('old', 'before', 'after')
SPEED_CASES = ('g2b:500000', 'g2b:100000', 'g4:100000')
MARKER = 'C3_STATE='


def hash_text(value):
    return hashlib.sha256(value.encode()).hexdigest()


def runtime(base, version):
    if version == 'after':
        return core, g2_core, bundle
    name = '_c3_speed_' + version
    import types
    package = types.ModuleType(name)
    package.__path__ = [str(base/'bundles'/version/'g2b')]
    for key in tuple(sys.modules):
        if key.startswith(name + '.'):
            del sys.modules[key]
    sys.modules[name] = package
    return tuple(importlib.import_module(name+'.'+k) for k in ('core', 'g2_core', 'bundle'))


def diagnostic_options(mod, legacy=False):
    if 'physics_sets' not in vars(mod):
        return mod.CUDA_OPTIONS
    info = mod.physics_sets.declaration()
    return mod.CUDA_OPTIONS + ('-DG5_PHOTON_STACK_CAP=32', '-DG5_PHOTON_FAULT=0',
                               '-DG5_TEST_TWO_PHOTONS=0', f'-DG5_TEST_LEGACY_LOCAL={int(legacy)}',
                               f'-DG5_SET_ID={info["id"]}', f'-DG5_SET_TAG={info["tag"]}ULL')


def compile_modules(base):
    from chatcarlo.gpu import seed_core, therapy
    rows = {}
    electron = ('-DP5_GPU', '-DP5_RNG_PHILOX', '-DT2_FIELD=1', '-DT2_SOURCE_CHECK=0',
                '-DG5_SET_ID=2', '-DG5_SET_TAG=1ULL', '-DP8G_STACK_CAP=18')
    seed = ('-DP5_GPU', '-DP5_RNG_PHILOX', '-DT2_SEED=1', '-DT2S_CHECK=0',
            '-DT2_SEED_FAULT=0', '-DG5_SET_ID=2', '-DG5_SET_TAG=1ULL', '-DP8G_STACK_CAP=18')
    for legacy in (0, 1):
        rows[f'local-deposition legacy={legacy}'] = (core.cuda_source(), diagnostic_options(core, legacy))
        rows[f'electron-transport legacy={legacy}'] = (therapy.cuda_source(), electron+(f'-DG5_TEST_LEGACY_ELECTRON={legacy}',))
        rows[f'seed legacy={legacy}'] = (seed_core.cuda_source(), seed+(f'-DG5_TEST_LEGACY_ELECTRON={legacy}',))
    rows['diagnostic probes (CUDA_OPTIONS only)'] = (core.cuda_source(), core.CUDA_OPTIONS)
    for version in ('old', 'before'):
        module, _, _ = runtime(base, version)
        rows[version] = (module.cuda_source(), diagnostic_options(module))
    return rows


def compiled_input(source, flags):
    return dict(source_sha256=hash_text(source), flags=list(flags), flags_sha256=gate.digest(flags))


def inventory(base):
    return {k: compiled_input(*v) for k, v in compile_modules(base).items()}


def prepare(base, frozen):
    from a3_t4_gates import verify_old_diagnostic
    from chatcarlo.gpu import photon_totals
    verify_old_diagnostic(frozen)
    gate.prepare_baseline(base/'frozen-before', full=True)
    before_source = base/'frozen-before/chatcarlo/gpu'
    cfg = gate.configs()
    entries = {}
    for cid, (c, scene, plane) in gate.scenarios().items():
        if cid == 'hz':
            continue
        after = base/'bundles/after'/cid
        times = []
        original = photon_totals.photon_totals_table

        def timed(arrays):
            begin = time.perf_counter()
            packed = original(arrays)
            times.append(time.perf_counter()-begin)
            return packed

        with patch.object(photon_totals, 'photon_totals_table', timed):
            (_, _, _, _, am), entry = gate.make_bundle(after, c, scene, plane)
        old = base/'bundles/old'/cid
        shutil.copytree(Path(frozen)/cid, old)
        before = base/'bundles/before'/cid
        before.mkdir(parents=True)
        files = {}
        for name in am['files']:
            if name in ('c3_totals.npz', 'photon_totals.py', 'photon_table.h',
                        'g5_mixed.h', 'g5_mixed_gpu.cu', 'g5_mixed_cpu.cpp'):
                continue
            source = before_source/name
            if name in ('run_gates.py', 'run_egs5_60kev.py'):
                source = base/'frozen-before/docs/validation/gpu/g2'/name
            if name in (*gate.PHYSICAL, 'settings.json', 'catalog.json', 'g2_tables.npz'):
                source = after/name
            shutil.copyfile(source, before/name)
            files[name] = bundle.sha(before/name)
        gate.write(before/'manifest.json', dict(format=am['format'], files=files))
        entries[cid] = dict(table_s=times[0], entry_s=entry)
    names, flags, r1_table_s = gate.seal_r1(base/'r1.npz')
    with np.load(base/'r1.npz', allow_pickle=False) as z:
        synthetic = gate.synthetic_selection(dict(z), names.index('water'))
    np.savez(base/'synthetic.npz', **synthetic)
    manifests = {v: {c['id']: bundle.sha(base/'bundles'/v/c['id']/'manifest.json')
                     for c in cfg['configurations']} for v in VERSIONS}
    return dict(config=cfg, config_sha256=bundle.sha(HERE/'a1_speed_configs.json'),
                manifest_sha256=manifests, r1_sha256=bundle.sha(base/'r1.npz'),
                synthetic_sha256=bundle.sha(base/'synthetic.npz'),
                names=names, flags=flags, r1_table_s=r1_table_s, entries=entries,
                compile_inventory=inventory(base))


def check_inputs(base, job):
    if job['config'] != gate.configs() or job['config_sha256'] != bundle.sha(HERE/'a1_speed_configs.json'):
        raise ValueError('registered speed configurations differ')
    if (bundle.sha(base/'r1.npz') != job['r1_sha256']
            or bundle.sha(base/'synthetic.npz') != job['synthetic_sha256']
            or inventory(base) != job['compile_inventory']):
        raise ValueError('C3 coefficient or native source/flag identity differs')
    for version, scenes in job['manifest_sha256'].items():
        _, _, loader = runtime(base, version)
        for cid, sha in scenes.items():
            folder = base/'bundles'/version/cid
            if bundle.sha(folder/'manifest.json') != sha:
                raise ValueError('speed bundle version mismatch')
            loader.load(folder)


def compile_smoke(base, job, cp):
    rows = []
    for label, (source, flags) in compile_modules(base).items():
        started = time.perf_counter()
        names = sorted(set(re.findall(r'extern "C" __global__ void (\w+)\(', source)))
        error = None
        compiled = 0
        try:
            module = cp.RawModule(code=source, backend='nvrtc', options=flags)
            for name in names:
                module.get_function(name).compile()
                compiled += 1
        except Exception as exc:
            error = str(exc)
        rows.append(dict(module=label, kernels=compiled, symbols=names,
                         status='pass' if error is None and compiled else 'fail', error=error,
                         seconds=time.perf_counter()-started, identity=compiled_input(source, flags)))
    failed = [r['module'] for r in rows if r['status'] != 'pass']
    return dict(status='fail' if failed else 'pass', rows=rows,
                done=dict(total=len(rows), failed=failed, seconds=sum(r['seconds'] for r in rows)))


def load_case(base, version, c, device):
    module, grids, loader = runtime(base, version)
    directory = base/'bundles'/version/c['id']
    a, source, spectrum, settings, manifest = loader.load(directory)
    if settings['scene_sha256'] != c['scene_model_sha256'] or settings['fluorescence'] != c['flags']['fluorescence']:
        raise ValueError('transport scene or fluorescence differs')
    det = c['detector']
    expected = (np.r_[det['center_cm'], det['normal'], det['u_axis'],
                      np.cross(det['normal'], det['u_axis']), det['size_cm'], det['shape']].astype(np.float64)
                if det else np.array([]))  # bundle stores float64; JSON integers would make int64 (T4 2026-12-06)
    if not gate.exactly(a['detector'], expected):
        raise ValueError('transport detector differs')
    begin = time.perf_counter()
    obj = (grids.Core(a, device, grid=grids.grid_from(c['grid']))
           if c['grid'] else module.Core(a, device))
    init_s = time.perf_counter()-begin
    identity = gate.native_identity(module, obj)
    for name in module.SOURCES:
        if identity['sources'][name] != manifest['files'][name]:
            raise ValueError('compiled source does not match its bundle')
    from chatcarlo.gpu.source_host import sample_source_photons
    return dict(obj=obj, init_s=init_s, native=identity, arrays=a, source=source, spectrum=spectrum,
                sample=sample_source_photons, manifest=manifest)


def paired_grid(a, b, key):
    sa, sb = a[key], b[key]
    ka, kb = a['grid_additions'], b['grid_additions']
    if any(v.shape != sa.shape for v in (sb, ka, kb)) or not sa.size:
        raise ValueError('R4 grid and addition shape differ')
    # The one-batch equation in g2/run_gates.py:grid_paired_judge.
    scale = np.maximum(np.abs(sa), np.abs(sb))
    absolute = 1e-9*float(scale.max())
    violations = int(np.count_nonzero(np.abs(sb-sa) > 1e-6*scale + absolute))
    total_difference = float(abs(sb.sum()-sa.sum()))
    bound = float((ka.sum()+kb.sum()+20)*2.**-52 * (np.abs(sa)+np.abs(sb)).sum())
    return dict(status='pass' if not violations and total_difference <= bound else 'fail',
                voxel_failures=violations, total_difference=total_difference, total_rounding_bound=bound)


def compare_transport(a, b, config):
    integs = ('i', 'endings', 'escaped_spectrum', 'completed', 'created', 'scatter_sum', 'n_fluorescence')
    if config['detector']:
        integs += ('category_count',)
    exact = {k: gate.exactly(a[k], b[k]) for k in integs}
    energy = {'d': gate.relative(a['d'], b['d'])}
    classes = gate.classification(a['d'], b['d'])
    if config['detector']:
        exact['image_counts'] = gate.exactly(a['images'][4], b['images'][4])
        image_energy = [0, 1, 2, 3, 5, 6]
        energy['images'] = gate.relative(a['images'][image_energy], b['images'][image_energy])
        classes &= gate.classification(a['images'][image_energy], b['images'][image_energy])
    terminal = [r['terminals'][np.lexsort(r['terminals'].T[::-1])] for r in (a, b)]
    exact['terminal_keys_and_multiplicity'] = gate.exactly(terminal[0][:, :3], terminal[1][:, :3])
    if exact['terminal_keys_and_multiplicity']:
        ta, tb = (x[:, 3] for x in terminal)
        energy['terminals'] = gate.relative(ta, tb)
        classes &= gate.classification(ta, tb)
    grid = {k: paired_grid(a, b, k) for k in ('kerma', 'h10')} if config['grid'] else {}
    passed = (all(exact.values()) and classes and max(energy.values()) <= 1e-9
              and all(v['status'] == 'pass' for v in grid.values()))
    return dict(status='pass' if passed else 'fail', exact=exact, relative_energy=energy, grid=grid)


def r4(base, job, cp):
    from chatcarlo.gpu.photon_totals import elements
    with np.load(base/'r1.npz', allow_pickle=False) as z:
        arrays = dict(z)
    cpu = core.Core(arrays)
    gpu = core.Core(arrays, 'cuda')
    names = job['names']
    coefficients = gate.verify_coefficients(gpu, arrays, names)
    def paired_selection(drivers, material, cases):
        a, b = [gate.probe(obj, 'c3_selection_probe', material, cases, 14) for obj in drivers]
        integers = [0, 1, 2, 3, 4, 9, 10, 11, 12, 13]
        return bool(gate.exactly(a[:, integers], b[:, integers])
                    and np.allclose(a[:, 5:9], b[:, 5:9], atol=1e-12, rtol=1e-12))

    selection = {}
    for name in ('water', 'water_reversed', 'lead'):
        m = names.index(name)
        ne = len(list(elements(arrays, m)))
        weights = gate.probe(cpu, 'c3_table_probe', m, [60.], 8+6*ne)[0, 3:3+3*ne].reshape(3, ne)
        selection[name] = paired_selection((cpu, gpu), m, list(gate.selection_cases(weights)))
    with np.load(base/'synthetic.npz', allow_pickle=False) as z:
        synthetic = dict(z)
    fixed = [[60., channel, 5, u] for channel in range(3) for u in (.25-1e-10, .25+1e-10)]
    selection['synthetic'] = paired_selection([core.Core(synthetic, d) for d in ('cpu', 'cuda')],
                                              names.index('water'), fixed)
    scenes = {}
    for c in job['config']['configurations']:
        states = [load_case(base, 'after', c, device) for device in ('cpu', 'cuda')]
        if c['grid']:
            for state in states:
                state['obj'].count_additions = True
        sample = states[0]['sample'](states[0]['source'], gate.N, np.random.default_rng(c['source_seed']),
                                     states[0]['spectrum'])
        results = [s['obj'].run(*sample, seed=c['seed'], start=c['start'],
                                **dict(c['flags'], record=True, observe=False)) for s in states]
        if any(r['completed'] != gate.N for r in results):
            raise ValueError('R4 history count')
        scenes[c['id']] = dict(compare_transport(*results, c), config=c, n=gate.N,
                               native=[s['native'] for s in states],
                               source_sha256=[core.array_sha(a) for a in sample])
    passed = (all(r['status'] == 'pass' for r in coefficients.values()) and all(selection.values())
              and all(r['status'] == 'pass' for r in scenes.values()))
    return dict(status='pass' if passed else 'fail', coefficients=coefficients, selection=selection,
                scenes=scenes, native=gate.native_identity(core, gpu))


def ordered_cases(config):
    for repeat, order in [(-1, config['warmup_order']), *enumerate(config['round_orders'])]:
        for case in order:
            label, task = case.split('-', 1)
            yield repeat, ('old' if label == 'old' else 'before'), task
            if label == 'new':
                yield repeat, 'after', task


def check_physical(states, grid):
    after = states['after']
    for version in ('old', 'before'):
        other = states[version]
        old = other['arrays']
        new = after['arrays']
        if not (gate.exactly(old['offsets'], new['offsets'][:len(old['offsets'])])
                and gate.exactly(old['data'], new['data'][:len(old['data'])])
                and all(gate.exactly(old[k], new[k]) for k in core.GEOMETRY_INPUTS)
                and other['source'] == after['source']
                and all(gate.exactly(x, y) for x, y in zip(other['spectrum'], after['spectrum']))):
            raise ValueError('cross-version physics or source inputs differ')
        if grid and not gate.exactly(old['g2_table'], new['g2_table']):
            raise ValueError('cross-version grid physics inputs differ')
        if version == 'before' and any(other['manifest']['files'][k] != after['manifest']['files'][k]
                                       for k in gate.PHYSICAL):
            raise ValueError('before/after physical bundle hashes differ')


def timed_diagnostic(c, state, n):
    a = state['sample'](state['source'], n, np.random.default_rng(c['source_seed']), state['spectrum'])
    timer = state['timer']
    timer.seconds.clear()
    begin = time.perf_counter()
    obj = state['obj']
    _, observed = obj.run(*a, seed=c['seed'], start=c['start'], **c['flags'])
    entry_s = time.perf_counter()-begin
    if len(timer.seconds) != 1:
        raise ValueError('one timed kernel required')
    kernel_s = timer.seconds[0]
    replay = obj.run(*a, seed=c['seed'], start=c['start'], **dict(c['flags'], record=True, observe=False))
    rebuilt = validation.record_reduce(replay, obj.a)
    annotated = replay if 'category_count' in replay else dict(replay, category_count=np.zeros((4, 1, 1)))
    bounds = validation.reconstruction_bounds(annotated, rebuilt, n)
    if replay['completed'] != n or any(np.any(np.abs(rebuilt[k]-replay[k]) > bounds[k]) for k in rebuilt):
        raise ValueError('R5 history count or reconstruction')
    if observed['14:n'] != n or observed['12:seed'] != c['seed'] or observed['13:start'] != c['start']:
        raise ValueError('R5 native launch arguments differ')
    return dict(kernel_s=kernel_s, call_s=entry_s, health=dict(status='pass', histories=n))


def speed(base, job, cp):
    """H6 C2/C3 event/replay timing using the three C3 versions."""
    states = {}
    diagnostics = {}
    configs = {c['id']: c for c in job['config']['configurations']}
    for cid, c in configs.items():
        states[cid] = {v: load_case(base, v, c, 'cuda') for v in VERSIONS}
        check_physical(states[cid], c['grid'])
        for version, s in states[cid].items():
            obj = s['obj']
            if version != 'old':
                cp.cuda.Stream.null.synchronize()
                start = time.perf_counter()
                transferred = tuple(cp.asarray(obj.a[k]) for k in ('data', 'offsets'))
                cp.cuda.Stream.null.synchronize()
                transfer_s = time.perf_counter()-start
                del transferred
                table_transfer_s = None
                if version == 'after':
                    start = time.perf_counter()
                    transferred = tuple(cp.asarray(obj.a[k]) for k in ('c3_totals', 'c3_offsets'))
                    cp.cuda.Stream.null.synchronize()
                    table_transfer_s = time.perf_counter()-start
                    del transferred
            else:
                transfer_s = table_transfer_s = None
            diagnostics[version+'-'+cid] = dict(entry_s=s['init_s'], transfer_s=transfer_s,
                                                table_transfer_s=table_transfer_s, native=s['native'])
            timer = EventDelegate(obj.native if c['grid'] else obj.fn, cp)
            if c['grid']:
                obj.native = timer
            else:
                obj.fn = timer
            s['timer'] = timer
    rows = []
    for repeat, version, task in ordered_cases(job['config']):
        cid, count = task.split(':')
        n = int(count)
        run = measure_old if version == 'old' else timed_diagnostic
        row = run(configs[cid], states[cid][version], n)
        if row['health']['histories'] != n:
            raise ValueError('R5 timed histories differ')
        rows.append(dict(row, repeat=repeat, version=version, task=task, n=n,
                         seed=configs[cid]['seed'], source_seed=configs[cid]['source_seed'],
                         config_sha256=job['config_sha256']))
    return dict(rows=rows, diagnostics=diagnostics, host_entries=job['entries'])


def summarize_speed(raw, job):
    rows = raw['rows']
    config = job['config']
    configs = {c['id']: c for c in config['configurations']}
    if [(r['repeat'], r['version'], r['task']) for r in rows] != list(ordered_cases(config)):
        raise ValueError('R5 timing order or row count differs')
    for r in rows:
        cid, count = r['task'].split(':')
        c = configs[cid]
        if (r['n'] != int(count) or r['health']['histories'] != r['n']
                or r['seed'] != c['seed'] or r['source_seed'] != c['source_seed']
                or r['config_sha256'] != job['config_sha256'] or r['health']['status'] != 'pass'
                or not np.isfinite(r['kernel_s']) or r['kernel_s'] <= 0):
            raise ValueError('R5 timing configuration or health differs')
    ratios = {}
    for task in SPEED_CASES:
        medians = {v: statistics.median(r['kernel_s'] for r in rows
                                       if r['repeat'] >= 0 and r['task'] == task and r['version'] == v)
                   for v in VERSIONS}
        ratios[task] = dict(medians_s=medians, after_over_before=medians['after']/medians['before'],
                            after_over_old=medians['after']/medians['old'])
    passed = all(r['after_over_before'] <= 1.02 for r in ratios.values())
    return dict(raw, status='pass' if passed else 'fail', ratios=ratios,
                g2b_goal={k: ratios[k]['after_over_old'] <= 1.10 for k in SPEED_CASES[:2]})


def result_identity(job, mode):
    return dict(job_sha256=gate.digest(job), stage=mode)


def worker(base, mode, sha):
    import cupy as cp
    job_path = base/'job.json'
    if bundle.sha(job_path) != sha:
        raise ValueError('worker job hash differs')
    job = json.loads(job_path.read_text())
    check_inputs(base, job)
    props = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
    device = props['name'].decode() if isinstance(props['name'], bytes) else props['name']
    if 'T4' not in device or (props['major'], props['minor']) != (7, 5):
        raise ValueError('T4 sm_75 required')
    result = {'compile': compile_smoke, 'r4': r4, 'r5': speed}[mode](base, job, cp)
    colab_driver.write_result(base/'results', mode+'.json', result, result_identity(job, mode))


def observed_nvrtc(native):
    return dict(source_sha256=native['sources']['expanded_cuda'], flags=native['flags'],
                flags_sha256=native['flags_sha256'])


def verify_stage(mode, result, job):
    expected = job['compile_inventory']
    if mode == 'compile':
        got = {r['module']: r['identity'] for r in result['rows']}
        if (got != expected or len(result['rows']) != len(expected)
                or any(r['status'] != 'pass' or r['kernels'] != len(r['symbols']) or r['kernels'] < 1
                       for r in result['rows'])):
            raise ValueError('compile smoke failure or incomplete module results')
        return result
    if mode == 'r4':
        configs = {c['id']: c for c in job['config']['configurations']}
        if (set(result['coefficients']) != set(job['names']) or set(result['scenes']) != set(configs)
                or set(result['selection']) != {'water', 'water_reversed', 'lead', 'synthetic'}
                or observed_nvrtc(result['native']) != expected['local-deposition legacy=0']):
            raise ValueError('R4 missing result or wrong native version')
        for cid, row in result['scenes'].items():
            if (row['config'] != configs[cid] or row['n'] != gate.N or len(row['source_sha256']) != 3
                    or observed_nvrtc(row['native'][1]) != expected['local-deposition legacy=0']):
                raise ValueError('R4 wrong transport inputs or version')
        if (not all(row['status'] == 'pass' for row in result['coefficients'].values())
                or not all(row['status'] == 'pass' for row in result['scenes'].values())
                or not all(result['selection'].values())):
            raise ValueError('R4 comparison failed')
        return result
    labels = dict(old='old', before='before', after='local-deposition legacy=0')
    wanted = {v+'-'+c: expected[label] for v, label in labels.items() for c in ('g2b', 'g4')}
    if {k: observed_nvrtc(v['native']) for k, v in result['diagnostics'].items()} != wanted:
        raise ValueError('R5 timing used the wrong native version')
    if result['host_entries'] != job['entries']:
        raise ValueError('R5 host timing inputs differ')
    return summarize_speed(result, job)


def pack_payload(work, base):
    archive = work/'payload.tar'
    files = [p for p in (gate.ROOT/'chatcarlo').rglob('*')
             if p.is_file() and p.suffix in ('.py', '.cpp', '.h', '.cu')]
    files += [HERE/name for name in ('c3_speed.py', 'c3_gate.py', 'a0_speed.py', 'a1_speed.py',
                                    'a1_health.py', 'a1_speed_configs.json', 'a0_configs.json')]
    with tarfile.open(archive, 'w') as tar:
        for path in files:
            tar.add(path, arcname=str(path.relative_to(gate.ROOT)))
        for name in ('bundles', 'r1.npz', 'synthetic.npz', 'job.json'):
            tar.add(base/name, arcname=name)
    files = work/'payload'
    files.mkdir()
    archive.rename(files/archive.name)
    return colab_driver.split_bundle(files, work/'parts', part_bytes=20*1024**2)


def cli(session, exe):
    def call(action, *args, code=None, retry=True):
        for attempt in range(3 if retry else 1):
            try:
                return subprocess.run([exe, action, '-s', session, *map(str, args)],
                                      input=code if code is not None else '', text=True, capture_output=True,  # never wait on stdin (auth prompt)
                                      check=True, timeout=300).stdout
            except (subprocess.TimeoutExpired, subprocess.CalledProcessError):
                if not retry or attempt == 2:
                    raise
                time.sleep(5)
    return call


def run_session(call, work, job, remote, out, *, poll=5):
    """Stage results are downloaded and checked before starting the next stage."""
    out.mkdir(parents=True, exist_ok=True)
    transport = json.loads((work/'transfer.json').read_text())
    job_sha = bundle.sha(work/'job.json')

    def remote_code(code, retry=True):
        compile(code, '<c3 VM command>', 'exec')
        return call('exec', code=code, retry=retry)

    def state(code):
        lines = [line[len(MARKER):] for line in remote_code(code).splitlines() if line.startswith(MARKER)]
        if len(lines) != 1:
            raise ValueError('missing or duplicate C3_STATE marker')
        return json.loads(lines[0])

    stage = None
    started = time.perf_counter()
    try:
        call('new', '--gpu', 'T4', retry=False)
        remote_code(f"from pathlib import Path\nr=Path({remote!r})\n(r/'parts').mkdir(parents=True,exist_ok=True)\n")
        for file in sorted((work/'parts').iterdir()):
            call('upload', file, f'{remote}/parts/{file.name}')
        assemble = f'''
from pathlib import Path
import hashlib,tarfile
{inspect.getsource(colab_driver.digest)}
{inspect.getsource(colab_driver.assemble)}
r=Path({remote!r})
assemble(r/'parts',r,{transport!r})
with tarfile.open(r/'payload.tar') as tar:
 tar.extractall(r,filter='data')
'''
        remote_code(assemble)
        durations = dict(upload_s=time.perf_counter()-started)
        for stage in MODES:
            begin = time.perf_counter()
            worker_path = f'{remote}/docs/validation/gpu/g5/c3_speed.py'
            snippet = f'''
import pathlib,subprocess,sys
r=pathlib.Path({remote!r})
with (r/{stage+'.log'!r}).open('wb') as log:
 p=subprocess.Popen([sys.executable,{worker_path!r},'_worker',{remote!r},{stage!r},{job_sha!r}],
                    cwd=r,stdout=log,stderr=log,start_new_session=True)
(r/{stage+'.pid'!r}).write_text(str(p.pid))
'''
            remote_code(snippet, retry=False)
            query = f'''
import pathlib,json
r=pathlib.Path({remote!r})
pid=int((r/{stage+'.pid'!r}).read_text())
try:
 alive=(pathlib.Path('/proc')/str(pid)/'stat').read_text().rsplit(')',1)[1].split()[0]!='Z'
except OSError:
 alive=False
print({MARKER!r}+json.dumps(dict(alive=alive,done=(r/'results'/{stage+'.json.receipt.json'!r}).exists())))
'''
            while True:
                status = state(query)
                if status['done']:
                    break
                if not status['alive']:
                    raise ValueError('C3 stage stopped before writing a receipt: '+stage)
                if time.perf_counter()-begin > 1800:
                    raise TimeoutError('C3 stage exceeded 30 minutes: '+stage)
                time.sleep(poll)
            for name in (stage+'.json', stage+'.json.receipt.json'):
                call('download', f'{remote}/results/{name}', out/name)
            result = colab_driver.read_result(out, stage+'.json', result_identity(job, stage))
            if result is None:
                raise ValueError('C3 result or receipt missing: '+stage)
            report = verify_stage(stage, result, job)
            gate.write(out/(stage+'_verdict.json'), report)
            if report['status'] != 'pass':
                raise ValueError('C3 stage did not pass: '+stage)
            durations[stage+'_s'] = time.perf_counter()-begin
            gate.write(out/'t4_timings.json', durations)
    except Exception as exc:
        gate.write(out/'t4_failure.json', dict(stage=stage, error=str(exc)))
        if stage is not None:
            for remote_file, filename in ((stage+'.log', stage+'.log'),
                                          ('results/'+stage+'.json', stage+'.json'),
                                          ('results/'+stage+'.json.receipt.json', stage+'.json.receipt.json')):
                if not (out/filename).exists():
                    try:
                        call('download', f'{remote}/{remote_file}', out/filename, retry=False)
                    except Exception:
                        pass
        raise
    finally:
        primary_error = sys.exc_info()[1]
        try:
            call('stop')
        except Exception as exc:
            if primary_error is None:
                raise
            gate.write(out/'t4_stop_failure.json', dict(error=str(exc)))


def main():
    if len(sys.argv) > 1 and sys.argv[1] == '_worker':
        _, _, base, mode, sha = sys.argv
        worker(Path(base), mode, sha)
        return
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--old-diagnostic', type=Path, required=True)
    args = parser.parse_args()
    if any((args.out/name).exists() for name in ('compile_verdict.json', 'r4_verdict.json', 'r5_verdict.json')):
        raise ValueError('use a fresh T4 result directory')
    with tempfile.TemporaryDirectory(prefix='chatcarlo-c3-speed-') as name:
        work = Path(name)
        base = work/'base'
        base.mkdir()
        job = prepare(base, args.old_diagnostic)
        gate.write(base/'job.json', job)
        shutil.copyfile(base/'job.json', work/'job.json')
        gate.write(work/'transfer.json', pack_payload(work, base))
        session = 'g5-c3-'+uuid.uuid4().hex[:12]
        run_session(cli(session, 'colab'), work, job, '/content/'+session, args.out)


if __name__ == '__main__':
    main()
