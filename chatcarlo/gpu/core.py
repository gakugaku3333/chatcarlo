"""NumPy/ctypes driver; no diagnostic physics packages are required on a VM."""
import ctypes
import os
import hashlib
from pathlib import Path
import shutil
import subprocess
import tempfile
import json
import re

import numpy as np
from . import physics_sets

HERE=Path(__file__).resolve().parent
FIELDS='n_elem zs fracs log_e step n_grid photo compt rayl incoh_q incoh_s rayl_x rayl_a k_edge k_omega k_line_e k_line_p n_lines k_frac density_g_cm3'.split()
CPU_FLAGS=('-O2','-ffp-contract=off','-std=c++11','-shared','-fPIC')
CUDA_OPTIONS=('-DP5_GPU','-DP5_RNG_PHILOX','--fmad=false')
SOURCES=('g5_base.h','physics_set.h','g2_tally.h','g1_common.h','photon_physics.h','photon_table.h','g1_geometry.h','g1_history.h','g1_cpu.cpp','g1_gpu.cu')

class Geometry(ctypes.Structure):
    _fields_=[('centers',ctypes.c_void_p),('halves',ctypes.c_void_p),('materials',ctypes.c_void_p),('nb',ctypes.c_int),('bg',ctypes.c_int),('world',ctypes.c_void_p),('det',ctypes.c_void_p)]

def pack(tables):
    chunks=[np.asarray(getattr(tables,f),np.float64).ravel() for f in FIELDS]
    from .generate_photon_tables import material
    photons=[material(tables.zs[m,:int(tables.n_elem[m])],tables.fracs[m,:int(tables.n_elem[m])])[0] for m in range(len(tables.material_names))]
    starts=np.r_[len(photons),len(photons)+np.cumsum([len(p) for p in photons])[:-1]]
    chunks.append(np.r_[starts,*photons])
    offsets=np.r_[0,np.cumsum([len(c) for c in chunks])[:-1]].astype(np.int64)
    return dict(data=np.concatenate(chunks),offsets=offsets,me=np.array(tables.zs.shape[1]),ng=np.array(tables.log_e.shape[2]),nm=np.array(len(tables.material_names)),photon_generator_sha256=np.frombuffer(hashlib.sha256((HERE/'generate_photon_tables.py').read_bytes()).digest(),dtype=np.uint8).copy())

# Apply these transformations to each physical file before expanding its includes.
_FLOAT_LITERAL = re.compile(r'(?<![\w.])((?:\d+\.\d*|\.\d+)(?:[eE][+-]?\d+)?|\d+[eE][+-]?\d+)(?![\w.])')
_TABLE_POINTER = ('const double *', 'const acc_t *')
MIXED_REPLACEMENTS = {
    'g5_base.h': (
        ('((w[0]>>5)*67108864.0+(w[1]>>6))/9007199254740992.0',
         '((w[0]>>9)+0.5)*1.1920928955078125e-07', 1),
    ),
    'photon_physics.h': (
        (*_TABLE_POINTER, 47),
        ('const acc_t *c,double total', 'const double *c,double total', 1),
        ('const acc_t *r,double total', 'const double *r,double total', 1),
        ('const acc_t *cs,double total', 'const double *cs,double total', 1),
        ('double u=logarithmic?log(x/a[lo])/log(a[hi]/a[lo]):(x-a[lo])/(a[hi]-a[lo]);',
         'acc_t u=logarithmic?log(x/a[lo])/log(a[hi]/a[lo]):(x-a[lo])/(a[hi]-a[lo]);', 1),
        ('double l=v[lo*stride+column]', 'acc_t l=v[lo*stride+column]', 1),
        ('double hi=tail[1+3*i+channel]', 'acc_t hi=tail[1+3*i+channel]', 1),
        ('P5_FN int g5_shell(const acc_t *p,int el,double e,RngState *rng)',
         'template<class Stream> P5_FN int g5_shell(const acc_t *p,int el,double e,Stream *rng)', 1),
        ('int field,RngState *rng){\n    double total=0.',
         'int field,Stream *rng){\n    double total=0.', 1),
        ('P5_FN int g5_choose_element(', 'template<class Stream> P5_FN int g5_choose_element(', 1),
        ('int used=0;double emitted=0.', 'int used=0;acc_t emitted=0.', 1),
        ('double e=lines[4*selected+1]', 'acc_t e=lines[4*selected+1]', 1),
    ),
    'photon_table.h': (
        (*_TABLE_POINTER, 15),
        ('const acc_t *x,double *out', 'const double *x,double *out', 1),
        ('int n,k;double u;', 'int n,k;acc_t u;', 1),
        ('double u=log(energy/nodes[k])*inverse_width[k];',
         'acc_t u=log(energy/nodes[k])*inverse_width[k];', 1),
        ('double le=log(energy);', 'acc_t le=log(acc_t(energy));', 1),
        ('const C3Interval *q,RngState *rng)', 'const C3Interval *q,Stream *rng)', 1),
        ('P5_FN int c3_element(', 'template<class Stream> P5_FN int c3_element(', 1),
    ),
}

MIXED_RUNTIME = ('g5_mixed.h', 'g5_mixed_gpu.cu')
MIXED_LITERAL_COUNTS = {'g5_base.h': 2, 'g1_common.h': 1, 'photon_table.h': 13, 'photon_physics.h': 114}


def mixed_file(name):
    source = (HERE/name).read_text()
    for before, after, count in MIXED_REPLACEMENTS.get(name, ()):
        actual = source.count(before)
        if actual != count:
            raise ValueError(f'{name}: expected {count} replacements for {before!r}, found {actual}')
        source = source.replace(before, after)
    if name in MIXED_LITERAL_COUNTS:
        source, count = _FLOAT_LITERAL.subn(r'\1f', source)
        if count != MIXED_LITERAL_COUNTS[name]:
            raise ValueError(f'{name}: unexpected floating literal replacement count {count}')
    return source


def mixed_source(entry='g5_mixed_gpu.cu'):
    def expand(name):
        return '\n'.join(expand(line.split('"')[1]) if line.startswith('#include "') else line
                         for line in mixed_file(name).splitlines())
    return expand(entry) + '\n'


def cuda_source(precision='double'):
    if precision == 'mixed':
        return mixed_source()
    if precision != 'double':
        raise ValueError('precision must be double or mixed')
    def expand(name):
        lines=[]
        for line in (HERE/name).read_text().splitlines():
            if line.startswith('#include "'):lines.append(expand(line.split('"')[1]))
            else:lines.append(line)
        return '\n'.join(lines)
    probes=(HERE/'g1_cpu.cpp').read_text()
    probes=probes[probes.index('extern "C" void g1_direction_probe'):probes.index('#include "g1_history.h"')]
    probes=probes.replace('#include "g1_geometry.h"','')
    for name in ('g1_direction_probe','g1_physics_probe','g1_geometry_probe','g5_relax_probe'):
        probes=probes.replace('extern "C" void '+name+'(', 'extern "C" __global__ void '+name+'_kernel(')
    # Probes deliberately run serially; each input consumes the same single stream.
    probes=probes.replace('{\n    RngState rng;', '{\n    if(blockIdx.x || threadIdx.x)return;RngState rng;')
    probes=probes.replace('G1Tables t={data,offsets,me,ng,nm};RngState', 'if(blockIdx.x || threadIdx.x)return;G1Tables t={data,offsets,me,ng,nm};RngState')
    probes=probes.replace('    for(int i=0;i<n;++i){const double *a=x+10*i;', '    if(blockIdx.x || threadIdx.x)return;for(int i=0;i<n;++i){const double *a=x+10*i;')
    return (HERE/'g1_gpu.cu').read_text().replace('//@@COMMON@@',expand('g1_history.h'))+'\n'+probes

def cpu_library(build_dir, flags):
    build_dir = Path(build_dir)
    build_dir.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(''.join((HERE/s).read_text() for s in SOURCES).encode()
                            + repr(CPU_FLAGS + tuple(flags)).encode()).hexdigest()[:20]
    target = build_dir/f'g1-{digest}.so'
    if not target.exists():
        compiler = shutil.which('clang++') or shutil.which('g++')
        if compiler is None:
            raise RuntimeError('clang++ or g++ is required for CPU twin')
        subprocess.run([compiler, *CPU_FLAGS, *flags, str(HERE/'g1_cpu.cpp'), '-o', str(target)],
                       check=True, capture_output=True)
    return target


def execution_arrays(arrays):
    """Make the native diagnostic input from the original catalogue and sealed C3 table."""
    if 'c3_totals' not in arrays or 'c3_offsets' not in arrays:
        raise ValueError('C3 totals missing; regenerate bundle')
    table = arrays['c3_totals']
    starts = arrays['c3_offsets']
    if starts.shape != (int(arrays['nm'].item()),):
        raise ValueError('C3 material offsets shape')
    return dict(data=np.concatenate((arrays['data'], starts + len(starts), table)),
                offsets=np.append(arrays['offsets'], len(arrays['data'])))

def set_options(declaration, stack_capacity=32, photon_fault=0, two_photons=False, legacy_physics=False):
    return (f'-DG5_PHOTON_STACK_CAP={int(stack_capacity)}',f'-DG5_PHOTON_FAULT={int(photon_fault)}',f'-DG5_TEST_TWO_PHOTONS={int(two_photons)}',f'-DG5_TEST_LEGACY_LOCAL={int(legacy_physics)}',f'-DG5_SET_ID={declaration["id"]}',f'-DG5_SET_TAG={declaration["tag"]}ULL')


def compilation(precision, code=None, options=None, backend='nvrtc'):
    code = cuda_source(precision) if code is None else code
    options = CUDA_OPTIONS + set_options(physics_sets.declaration()) if options is None else options
    return dict(precision=precision, source_sha256=hashlib.sha256(code.encode()).hexdigest(),
                options=list(options), backend=backend)


def precision_device(precision, device):
    if precision not in ('double', 'mixed'):
        raise ValueError('precision must be double or mixed')
    if precision == 'mixed' and device not in ('cuda', 'colab'):
        raise ValueError('mixed precision requires CUDA')


def _merge_faces(faces):
    canonical = np.empty_like(faces)
    for axis in range(3):
        order = np.argsort(faces[:, axis])
        anchor = -np.inf
        for i in order:
            value = faces[i, axis]
            if value - anchor > 1e-9:
                anchor = value
            canonical[i, axis] = anchor
    return canonical


def _spacing_warning(message):
    import warnings
    warnings.warn(message + '; running anyway, results may differ from double near these faces', RuntimeWarning, stacklevel=3)


def mixed_precision_check(arrays, grid, detector, source, boxes=()):
    """Return the exact float32 transport faces used by the CUDA ABI."""
    from .source_host import beam_basis
    if isinstance(source, dict):
        direction = np.asarray(source['direction'], dtype=np.float64)
        origins = np.asarray(source['position'], dtype=np.float64)
        if not np.isfinite(direction).all() or abs(np.linalg.norm(direction) - 1) > 1e-6:
            raise ValueError('mixed precision requires finite unit source directions')
        field = source['field']
        if field.get('shape') == 'parallel':
            u, v = beam_basis(direction)
            w, h = field['size_cm']
            origins = np.array([origins + i*w/2*u + j*h/2*v for i in (-1, 1) for j in (-1, 1)])
    else:
        origins, direction = source
    if not np.isfinite(direction).all() or np.any(np.abs(np.linalg.norm(direction, axis=-1) - 1) > 1e-6):
        raise ValueError('mixed precision requires finite unit source directions')
    if not np.isfinite(origins).all() or not np.isfinite(detector).all():
        raise ValueError('mixed precision requires finite source origins and detector')
    centers = np.vstack((arrays['centers'], arrays['world'][:3]))
    halves = np.vstack((arrays['halves'], arrays['world'][3:]))
    n = len(centers)
    transport = _merge_faces(np.vstack((centers-halves, centers+halves)))
    faces = transport.astype(np.float32)
    s = 16 * np.finfo(np.float32).eps * max(np.max(np.abs(transport[[n-1, 2*n-1]])), np.max(np.abs(origins)))
    # User decision 2026-12-07: spacing below s is a warning, not a rejection (measure the
    # effect instead). Only geometry that float32 turns empty or non-finite is rejected.
    # Rounding is monotonic, so a width can only collapse to 0, never turn negative. A collapsed
    # box (thinner than ~1 float32 step at its coordinate) is skipped by the t method
    # (zero-length intervals never count): warn and run (user decision 2026-12-07).
    # A collapsed world would leave nothing to transport and stays an error.
    if np.any(faces[[2*n-1]] <= faces[[n-1]]):
        raise ValueError('mixed precision world width collapses in float32')
    if np.any(faces[n:] <= faces[:n]):
        _spacing_warning('mixed precision box width collapses to 0 in float32 (the box is ignored)')
    if np.any(faces[n:] - faces[:n] < s):
        _spacing_warning(f'mixed precision box or world width below {s:g} cm')
    scoring = []
    if not np.isfinite(faces).all() or not np.isfinite(origins.astype(np.float32)).all():
        raise ValueError('mixed precision requires representable geometry and source origins')
    for _, lo, hi in boxes:
        if np.any(np.asarray(hi, np.float32) - np.asarray(lo, np.float32) < s):
            _spacing_warning(f'mixed precision scoring box width below {s:g} cm')
        scoring.extend((lo, hi))
    grid_planes = []
    if grid is not None:
        origin = np.asarray(grid.origin_cm, np.float32)
        step = np.float32(grid.voxel_size_cm)
        if step < s:
            _spacing_warning(f'mixed precision grid cell width below {s:g} cm')
        # Check distinct planes axis by axis. Form them exactly as the kernel does.
        for axis, size in enumerate(grid.shape):
            planes = origin[axis] + np.arange(size+1, dtype=np.float32)*step
            if np.any(np.diff(planes) < s):
                _spacing_warning(f'mixed precision grid cell width below {s:g} cm')
            grid_planes.append(planes)
    raw = np.vstack((transport, *scoring)) if scoring else transport
    for axis in range(3):
        distinct = np.unique(_merge_faces(raw)[:, axis])
        rounded = distinct.astype(np.float32)
        if grid_planes:
            exact_grid = grid.origin_cm[axis] + np.arange(grid.shape[axis]+1)*grid.voxel_size_cm
            # Combine actual float planes, keeping the double coordinates to
            # distinguish a shared plane from a collapsed gap.
            all_exact = np.r_[distinct, exact_grid]
            all_rounded = np.r_[rounded, grid_planes[axis]]
            order = np.argsort(all_exact)
            exact_gaps = np.diff(all_exact[order])
            rounded_gaps = np.diff(all_rounded[order])
            gaps = rounded_gaps[(exact_gaps > 1e-9) | (rounded_gaps != 0)]
        else:
            gaps = np.diff(rounded)
        if np.any(gaps == 0):
            _spacing_warning('mixed precision distinct faces collapse in float32')
        elif np.any(gaps < s):
            _spacing_warning(f'mixed precision face separation below {s:g} cm (min {gaps.min():.3g} cm, axis {axis})')
    return {'centers': faces[:n-1].copy(), 'halves': faces[n:-1].copy(),
            'world': faces[[n-1, 2*n-1]].ravel(), 'detector': np.asarray(detector, np.float32)}


class Core:
    precision = 'double'

    def __init__(self,arrays,device='cpu',*,build_dir=None,precision='double',rng='philox',fault=0,physics_set=physics_sets.DIAGNOSTIC,physics_declaration=None,_test_legacy_physics=False,_test_photon_fault=0,_test_two_photons=False,_test_stack_capacity=32,_test_c3_trace=False):
        if device not in ('cpu','cuda'):raise ValueError('device must be cpu or cuda')
        precision_device(precision, device)
        self.precision = precision
        if rng not in ('mt','philox') or (device=='cuda' and rng!='philox'):raise ValueError('MT is CPU verification only')
        if physics_set != physics_sets.DIAGNOSTIC:
            raise ValueError('physics_set not implemented by diagnostic core: '+str(physics_set))
        self.physics_set=physics_sets.declaration(physics_set, specialization=physics_sets.LOCAL)
        if physics_declaration is not None:physics_sets.check(physics_declaration,self.physics_set)
        self.set_options = set_options(self.physics_set, _test_stack_capacity,
                                       _test_photon_fault, _test_two_photons, _test_legacy_physics)
        if _test_c3_trace:
            if device != 'cpu':raise ValueError('C3 trace is CPU verification only')
            self.set_options += ('-DC3_TEST_TRACE',)
        self.cuda_options=CUDA_OPTIONS+self.set_options+((f'-DP5_FAULT={fault}',) if fault else ())
        self.a={k:np.ascontiguousarray(v) for k,v in arrays.items()};self.device=device;self.rng=rng
        if not _test_legacy_physics and self.a['offsets'].shape!=(21,):raise ValueError('A4u photon tables missing; regenerate bundle')
        if not _test_legacy_physics:
            self.a.update(execution_arrays(self.a))
        self.me=int(self.a['me'].item());self.ng=int(self.a['ng'].item());self.nm=int(self.a['nm'].item())
        if not 1<=self.me<=32 or not 1<=self.nm<=32:raise ValueError('G1 table capacity exceeded')
        self._hash_cache = {}
        self.npix=0 if not self.a['detector'].size else int(np.prod(self.a['detector'][14:16]))
        if device=='cpu':
            self._temp=None
            if build_dir is None:self._temp=tempfile.TemporaryDirectory(prefix='chatcarlo-g1-');build_dir=self._temp.name
            self.cpu_flags=self.set_options+('-DP5_RNG_'+rng.upper(),f'-DP5_FAULT={fault}')
            target=cpu_library(build_dir,self.cpu_flags)
            self.lib=ctypes.CDLL(str(target));self.fn=self.lib.g1_histories
            self.fn.restype=None
            self.fn.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.POINTER(Geometry),ctypes.c_uint64,ctypes.c_uint64,ctypes.c_int,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int,ctypes.c_int,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int]
        else:
            import cupy as cp
            self.cp=cp;self.gpu={k:cp.asarray(v) for k,v in self.a.items() if k not in ('c3_totals', 'c3_offsets')}
            code = cuda_source(precision)
            self.module=cp.RawModule(code=code,backend='nvrtc',options=self.cuda_options)
            self.compilation = compilation(precision, getattr(self.module, 'code', code),
                                           getattr(self.module, 'options', self.cuda_options),
                                           getattr(self.module, 'backend', 'nvrtc'))
            if self.compilation != compilation(precision, code, self.cuda_options):
                raise ValueError('RawModule compilation mismatch')
            self.fn=self.module.get_function('g1_histories_kernel')
            self.fn.compile()
            cp.cuda.Stream.null.synchronize()
        self.check_physics_set()
        self.max_log_energy=self._energy_limit()
        # Immutable static inputs are hashed once, at construction. Cache keys
        # retain the ABI position and actual address, so a pointer swap misses.
        layout = CPU_INPUTS if device == 'cpu' else CUDA_INPUTS
        for position, name in layout.items():
            if name not in {'data', 'offsets', *GEOMETRY_INPUTS}: continue
            if precision == 'mixed' and name in MIXED_GEOMETRY: continue
            if device == 'cpu':
                if name in ('data', 'offsets'):
                    self._hash_cache[(position, name, self.a[name].ctypes.data)] = array_sha(self.a[name])
            else:
                null_detector = name == 'detector' and not self.npix
                pointer = 0 if null_detector else int(self.gpu[name].data.ptr)
                value = np.array([]) if null_detector else self.cp.asnumpy(self.gpu[name])
                self._hash_cache[(position, name, pointer)] = array_sha(value)
        if device == 'cpu':
            for name in GEOMETRY_INPUTS:
                pointer = None if name == 'detector' and not self.npix else self.a[name].ctypes.data
                self._hash_cache[('geometry', name, pointer)] = array_sha(self.a[name])

    def check_physics_set(self):
        out=np.zeros(2,np.uint64)
        if self.device=='cpu':
            fn=self.lib.g5_physics_set
            fn.argtypes=[ctypes.c_void_p];fn.restype=None
            fn(out.ctypes.data)
        else:
            gpu=self.cp.zeros(2,self.cp.uint64)
            self.module.get_function('g5_physics_set_kernel')((1,),(1,),(gpu,))
            out=self.cp.asnumpy(gpu)
        if tuple(map(int,out))!=(self.physics_set['id'],self.physics_set['tag']):
            raise ValueError('compiled physics_set ID/tag mismatch')
        return physics_sets.observation(self.physics_set['name'],int(out[0]),int(out[1]))

    def _energy_limit(self):
        a=self.a
        logs=a['data'][a['offsets'][3]:a['offsets'][4]].reshape(self.nm,self.me,self.ng)
        counts=a['data'][a['offsets'][5]:a['offsets'][6]].reshape(self.nm,self.me)
        elements=a['data'][a['offsets'][0]:a['offsets'][1]]
        return max(float(logs[m,j,int(counts[m,j])-1]) for m in range(self.nm) for j in range(int(elements[m])))

    def _observe(self, args, arrays):
        layout = CPU_INPUTS if self.device == 'cpu' else (MIXED_INPUTS if self.precision == 'mixed' else CUDA_INPUTS)
        observed = {'physics_set': self.check_physics_set()}
        if self.precision == 'mixed':
            observed['compilation'] = self.compilation
            observed['abi'] = argument_abi(args)
        for position, name in layout.items():
            value = args[position]
            if name in ARRAY_INPUTS:
                # Hash the actual array associated with this pointer position.
                device_array = self.device == 'cuda' and isinstance(args[position], self.cp.ndarray)
                cache_key = (position, name, int(args[position].data.ptr) if device_array else int(args[position]))
                static = name not in ('origins', 'directions', 'energies')
                if static and cache_key in self._hash_cache:
                    value = self._hash_cache[cache_key]
                else:
                    if self.device == 'cuda':
                        value = self.cp.asnumpy(args[position]) if device_array else np.array([])
                    else:
                        value = next(v for v in arrays.values() if v.ctypes.data == args[position])
                    value = array_sha(value)
                    if static: self._hash_cache[cache_key] = value
            else:
                value = int(value.value) if hasattr(value, 'value') else int(value)
            observed[f'{position}:{name}'] = value
        if self.device == 'cpu':
            geometry = ctypes.cast(args[5], ctypes.POINTER(Geometry)).contents
            for name in GEOMETRY_INPUTS:
                pointer = getattr(geometry, 'det' if name == 'detector' else name)
                array = np.array([]) if pointer is None else next(v for v in self.a.values() if v.ctypes.data == pointer)
                key = ('geometry', name, pointer)
                if key not in self._hash_cache: self._hash_cache[key] = array_sha(array)
                observed['5:geometry.'+name] = self._hash_cache[key]
            observed['5:geometry.nb'] = geometry.nb
            observed['5:geometry.bg'] = geometry.bg
        return observed

    def run(self,origins,directions,energies,*,seed,start=0,fluorescence=True,record=False,trace_capacity=0,observe=False):
        o,d,e=[np.ascontiguousarray(v,np.float64) for v in (origins,directions,energies)]
        n=len(e)
        if o.shape!=(n,3) or d.shape!=(n,3) or e.shape!=(n,) or n<1:raise ValueError('source array shape')
        if not all(np.isfinite(v).all() for v in (o,d,e)) or np.any(e<=0):raise ValueError('invalid source values')
        if np.any(np.log(e)>self.max_log_energy+1e-12):raise ValueError('source energy exceeds table upper bound')
        if self.precision == 'mixed':
            if np.any(e > 150):
                raise ValueError('source energy exceeds 150 keV')
            surface = mixed_precision_check(self.a, getattr(self, 'grid', None), self.a['detector'],
                                            (o, d), getattr(self, 'boxes', ()))
            if not hasattr(self, '_mixed_geometry'):
                self._mixed_geometry = {k:self.cp.asarray(v) for k,v in surface.items()}
            o, d, e = (np.ascontiguousarray(v, np.float32) for v in (o, d, e))
        if trace_capacity and n!=1:raise ValueError('diagnostic replay requires exactly one history')
        a=self.a;agg=np.zeros(self.nm+6+11*self.npix+2+10001+1+(n*8*4 if record else 0));rd=np.zeros((n if record else 1,self.nm+2));ri=np.zeros((n if record else 1,9),np.int64);trace=np.full((trace_capacity,8),np.nan)
        fault = os.environ.get('CHATCARLO_G4_FAULT')
        seed = int(seed) + (fault == 'seed')
        start = int(start) + (fault == 'start')
        observed = None
        if self.device=='cpu':
            g=Geometry(a['centers'].ctypes.data,a['halves'].ctypes.data,a['materials'].ctypes.data,len(a['materials']),int(a['background'].item()),a['world'].ctypes.data,a['detector'].ctypes.data if self.npix else None)
            args=(a['data'].ctypes.data,a['offsets'].ctypes.data,self.me,self.ng,self.nm,ctypes.byref(g),seed,start,n,o.ctypes.data,d.ctypes.data,e.ctypes.data,int(fluorescence),int(record),rd.ctypes.data,ri.ctypes.data,agg.ctypes.data,trace.ctypes.data if trace_capacity else None,trace_capacity)
            args=tuple(kind(value) if kind in (ctypes.c_int, ctypes.c_uint64) else value for kind,value in zip(self.fn.argtypes,args))
            if observe:
                observed = self._observe(args, dict(data=a['data'], offsets=a['offsets'], origins=o, directions=d, energies=e))
            self.fn(*args)
        else:
            cp=self.cp;g=self.gpu
            if self.precision == 'mixed':
                g = dict(g, **self._mixed_geometry)
            go,gd,ge=map(cp.asarray,(o,d,e));ga=cp.zeros_like(cp.asarray(agg));grd=cp.zeros_like(cp.asarray(rd));gri=cp.zeros_like(cp.asarray(ri));gt=cp.asarray(trace)
            args=(g['data'],g['offsets'],np.int32(self.me),np.int32(self.ng),np.int32(self.nm),g['centers'],g['halves'],g['materials'],np.int32(len(a['materials'])),np.int32(a['background'].item()),g['world'],g['detector'] if self.npix else np.uint64(0),np.uint64(seed),np.uint64(start),np.int32(n),go,gd,ge,np.int32(fluorescence),np.int32(record),grd,gri,ga,gt if trace_capacity else np.uint64(0),np.int32(trace_capacity))
            if self.precision == 'mixed':
                host_inputs = {0:a['data'], 1:a['offsets'], 5:surface['centers'], 6:surface['halves'],
                               7:a['materials'], 10:surface['world'],
                               11:surface['detector'] if self.npix else None, 15:o, 16:d, 17:e}
                device_inputs = {0:g['data'], 1:g['offsets'], 5:g['centers'], 6:g['halves'],
                                 7:g['materials'], 10:g['world'], 11:g['detector'], 15:go, 16:gd, 17:ge}
                check_cuda_arguments(args, host_inputs, device_inputs)
                check_cuda_arguments(args, {20: rd, 21: ri, 22: agg, 23: trace if trace_capacity else None},
                                   {20: grd, 21: gri, 22: ga, 23: gt if trace_capacity else None}, role='output')
            if observe:
                observed = self._observe(args, dict(g, origins=go, directions=gd, energies=ge))
            self.fn(((n+127)//128,),(128,),args)
            cp.cuda.Stream.null.synchronize();agg,rd,ri,trace=map(cp.asnumpy,(ga,grd,gri,gt))
        if agg[self.nm+5+11*self.npix]!=0:raise ValueError('invalid history output in device aggregation')
        result=dict(deposits=agg[:self.nm],endings=agg[self.nm:self.nm+3],scatter_sum=agg[self.nm+3],n_fluorescence=agg[self.nm+4])
        result.update(completed=agg[self.nm+6+11*self.npix],created=agg[self.nm+7+11*self.npix],escaped_spectrum=agg[self.nm+8+11*self.npix:self.nm+8+11*self.npix+10001])
        if self.npix:
            result['images']=agg[self.nm+5:self.nm+5+7*self.npix].reshape(7,int(a['detector'][14]),int(a['detector'][15]))
            result['category_count']=agg[self.nm+5+7*self.npix:self.nm+5+11*self.npix].reshape(4,int(a['detector'][14]),int(a['detector'][15]))
        if record:
            count=int(agg[self.nm+6+11*self.npix+10003]);result.update(d=rd,i=ri,terminals=agg[self.nm+6+11*self.npix+10004:].reshape(n*8,4)[:count])
        if trace_capacity:result['trace']=trace[np.isfinite(trace[:,0])]
        health(result,n,self.nm,a['detector'])
        if self.precision == 'mixed' and record:
            check_energy(result, e)
        return (result, observed) if observe else result

def health(result,n,nm,plane):
    if not all(np.isfinite(v).all() for v in result.values()):raise ValueError('nonfinite batch output')
    if np.any(result['deposits']<0) or np.any(result['endings']<0) or result.get('completed',n)!=n or result['endings'].sum()!=result.get('created',n):raise ValueError('invalid deposits/endings or history conservation')
    if 'escaped_spectrum' in result and result['escaped_spectrum'].sum()!=result['endings'][1]:raise ValueError('escaped photon conservation')
    if 'terminals' in result and len(result['terminals'])!=result['created']:raise ValueError('terminal photon conservation')
    if 'images' in result:
        if np.any(result['images']<0) or np.any(result['category_count']<0):raise ValueError('negative detector output')
        if result['category_count'].sum()!=result['endings'][2] or result['images'][4].sum()!=result['endings'][2]:raise ValueError('detector counts do not match endings')
    if 'i' in result:
        i=result['i'];d=result['d'];hit=i[:,3]==2
        if np.any(i[:,8]) or np.any((i[:,3]<0)|(i[:,3]>2)) or np.any(d[:,1:]<0):raise ValueError('invalid history output')
        if hit.any() and (not len(plane) or np.any(i[hit,4:6]<0) or np.any(i[hit,4]>=plane[14]) or np.any(i[hit,5]>=plane[15]) or np.any((i[hit,6]<0)|(i[hit,6]>3))):raise ValueError('detector pixel out of bounds')


def check_energy(result, incident):
    terminals = result['terminals']
    escaped_or_detected = terminals[terminals[:, 1] >= -1, 3].sum()
    incident_total = np.sum(incident, dtype=np.float64)
    if abs(result['deposits'].sum() + escaped_or_detected - incident_total) > 1e-9 * incident_total:
        raise ValueError('energy conservation mismatch')


def check_cuda_arguments(args, host, device, *, role='input'):
    for position, expected in host.items():
        actual = args[position]
        if expected is None:
            valid = isinstance(actual, np.integer) and int(actual) == 0
        else:
            valid = (getattr(actual, 'dtype', None) == expected.dtype
                     and actual.shape == expected.shape
                     and int(actual.data.ptr) == int(device[position].data.ptr))
        if not valid:
            raise ValueError(f'{role} ABI mismatch at position {position}')


MIXED_GEOMETRY = ('centers', 'halves', 'world', 'detector')
GEOMETRY_INPUTS = ('centers', 'halves', 'materials', 'world', 'detector')
ARRAY_INPUTS = {'data', 'offsets', *GEOMETRY_INPUTS, 'origins', 'directions', 'energies', 'lo', 'hi'}
CPU_INPUTS = {0:'data', 1:'offsets', 2:'me', 3:'ng', 4:'nm', 6:'seed', 7:'start', 8:'n', 9:'origins', 10:'directions', 11:'energies', 12:'fluorescence', 13:'record', 18:'trace_capacity'}
CUDA_INPUTS = {0:'data', 1:'offsets', 2:'me', 3:'ng', 4:'nm', 5:'centers', 6:'halves', 7:'materials', 8:'nb', 9:'bg', 10:'world', 11:'detector', 12:'seed', 13:'start', 14:'n', 15:'origins', 16:'directions', 17:'energies', 18:'fluorescence', 19:'record', 24:'trace_capacity'}

MIXED_INPUTS = dict(CUDA_INPUTS)
MIXED_INPUTS.update({5:'lo', 6:'hi'})


def array_sha(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def argument_abi(args):
    return {str(i): [str(v.dtype), list(v.shape)] for i, v in enumerate(args)}


def expected_observation(a, o, d, e, seed, start, fluorescence, device, *, precision='double'):
    if precision == 'mixed':
        geometry = mixed_precision_check(a, None, a['detector'], (o, d))
        a = dict(a, **geometry)
        o, d, e = (np.ascontiguousarray(v, np.float32) for v in (o, d, e))
    values = {k:array_sha(v) for k,v in execution_arrays(a).items()}
    values.update({k:array_sha(a[k]) for k in GEOMETRY_INPUTS})
    values.update({k:int(a[k].item()) for k in ('me','ng','nm')})
    values.update(seed=int(seed), start=int(start), n=len(e), origins=array_sha(o), directions=array_sha(d), energies=array_sha(e), fluorescence=int(fluorescence), record=0, trace_capacity=0, nb=len(a['materials']), bg=int(a['background'].item()))
    if precision == 'mixed':
        values.update(lo=values['centers'], hi=values['halves'])
    layout = CPU_INPUTS if device == 'cpu' else (MIXED_INPUTS if precision == 'mixed' else CUDA_INPUTS)
    observed = {f'{i}:{name}':values[name] for i,name in layout.items()}
    if device == 'cpu':
        observed.update({'5:geometry.'+name:values[name] for name in GEOMETRY_INPUTS})
        observed.update({'5:geometry.nb':values['nb'], '5:geometry.bg':values['bg']})
    observed['physics_set'] = physics_sets.declaration()
    if precision == 'mixed':
        observed['compilation'] = compilation(precision)
        nm = values['nm']
        npix = int(np.prod(a['detector'][14:16])) if a['detector'].size else 0
        packed = execution_arrays(a)
        abi = {0: packed['data'], 1: packed['offsets'], 5: a['centers'], 6: a['halves'],
               7: a['materials'], 10: a['world'], 15: o, 16: d, 17: e}
        abi[11] = a['detector'] if npix else np.uint64(0)
        for i in (2, 3, 4, 8, 9, 14, 18, 19, 24):
            abi[i] = np.int32(0)
        for i in (12, 13, 23):
            abi[i] = np.uint64(0)
        observed['abi'] = {str(i): [str(v.dtype), list(v.shape)] for i,v in abi.items()}
        observed['abi'].update({'20': ['float64', [1,nm+2]], '21': ['int64', [1,9]],
                                '22': ['float64', [nm+11*npix+10010]]})
    return observed
