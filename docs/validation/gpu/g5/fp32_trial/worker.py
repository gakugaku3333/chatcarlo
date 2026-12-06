"""Scratch trial: g2b diagnostic kernel, fp64 vs an all-fp32 text variant, same session.

Upper bound only: every `double` becomes float, float literals get an f suffix, the RNG
uniform becomes 24-bit. Work per history is compared statistically, never bitwise.
usage: python worker.py DEVICE N REPEATS   (DEVICE cpu = CPU twin check, cuda = timing)
"""
import importlib, json, os, re, subprocess, sys, tempfile, time, types
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
pkg = types.ModuleType('b'); pkg.__path__ = [str(HERE/'g2b')]; sys.modules['b'] = pkg
core, g2_core, bundle, g2_tables, source_host = (importlib.import_module('b.'+k) for k in
                                                 ('core', 'g2_core', 'bundle', 'g2_tables', 'source_host'))
PARTIAL = {'phys': {'photon_table.h', 'photon_physics.h'}, 'phys_tally': {'photon_table.h', 'photon_physics.h', 'g2_tally.h'}}
VARIANTS = tuple((v, np.float32 if v in ('fp32', 'mixed', 'snap', 'tray', 'tray64o', 'step64', 'tray_t64') else np.float64) for v in os.environ.get('VARIANTS', 'fp64,snap,tray').split(','))
ACC = dict(tray_t64=np.float64, step64=np.float64, tray64o=np.float64, tray=np.float64, tray64=np.float64, snap64=np.float64, snap=np.float64, fp64=np.float64, fp32=np.float32, mixed=np.float64, phys=np.float64, phys_tally=np.float64)
SCENE = os.environ.get('SCENE', 'g2b')
CFG = json.loads((HERE/f'{SCENE}_config.json').read_text())
NPIX = 0
LIT = re.compile(r'(?<![\w.])((?:\d+\.\d*|\.\d+)(?:[eE][+-]?\d+)?|\d+[eE][+-]?\d+)(?![\w.])')
UNIFORM = 'return ((w[0]>>5)*67108864.0+(w[1]>>6))/9007199254740992.0;'


SNAP_COUNTS = {}


TABLE_FILES = ('photon_physics.h', 'photon_table.h')


def tables64(text):
    """Physics tables stay double: every const pointer in the photon files reads acc_t (double)."""
    for name in TABLE_FILES:
        body = (HERE/'g2b'/name).read_text()
        if body in text:
            new = body.replace('const double *', 'const acc_t *')
            for x in ('*c,double total', '*r,double total', '*cs,double total', '*x,double *out'):  # local float arrays (old g1 path)
                new = new.replace('const acc_t '+x, 'const double '+x)
            text = text.replace(body, new)
    return text


def to_fp32(text, cpu=False, mixed=False, snap=False, single=True, tray=False, o64=False, step=False, t64=False):
    if o64 or t64:
        text = tables64(text)
    if UNIFORM not in text and 'P5_FN double uniform' in text:
        raise ValueError('uniform() changed')
    # 23-bit (k+0.5)/2^23: open interval (0,1), no -log(0) (Codex review 1).
    text = text.replace(UNIFORM, 'return ((w[0]>>9)+0.5)*1.1920928955078125e-07;')
    if mixed or tray:
        for a, b in (('double u=log(energy/nodes[k])*inverse_width[k];', 'double u=float(log(acc_t(energy)/acc_t(nodes[k]))*acc_t(inverse_width[k]));'),
                     ('double u=logarithmic?log(x/a[lo])/log(a[hi]/a[lo]):(x-a[lo])/(a[hi]-a[lo]);', 'double u=float(logarithmic?log(acc_t(x)/acc_t(a[lo]))/log(acc_t(a[hi])/acc_t(a[lo])):(acc_t(x)-acc_t(a[lo]))/(acc_t(a[hi])-acc_t(a[lo])));')):
            SNAP_COUNTS['w:'+a] = SNAP_COUNTS.get('w:'+a, 0) + text.count(a)
            text = text.replace(a, b)
    if o64 or t64:
        text = text.replace('const double *data,const long long *offsets', 'const acc_t *data,const long long *offsets')
        text = text.replace('const double *pt=g1_photons(t,m);', 'const acc_t *pt=g1_photons(t,m);')
        # Probes take float input arrays; not needed by the trial (CPU file and the CUDA tail).
        if 'extern "C" void g1_direction_probe' in text and 'extern "C" void g1_histories' in text:
            cut = text[text.index('extern "C" void g1_direction_probe'):text.index('extern "C" void g1_histories')]
            keep = '\n'.join(l for l in cut.splitlines() if l.startswith('#include'))
            text = text.replace(cut, keep + '\n')
        if 'extern "C" __global__ void g1_direction_probe_kernel(' in text:
            text = text[:text.index('extern "C" __global__ void g1_direction_probe_kernel(')]
        for a, b in (() if not o64 else (('double e=photon.energy,x=photon.xyz[0],y=photon.xyz[1],z=photon.xyz[2];', 'double e=photon.energy,x=photon.xyz[0],y=photon.xyz[1],z=photon.xyz[2];acc_t px0=photon.xyz[0],py0=photon.xyz[1],pz0=photon.xyz[2];'),
                     ('double x=origin[0],y=origin[1],z=origin[2],dx=direction[0],dy=direction[1],dz=direction[2];', 'double x=origin[0],y=origin[1],z=origin[2],dx=direction[0],dy=direction[1],dz=direction[2];acc_t px0=origin[0],py0=origin[1],pz0=origin[2];'),
                     ('struct G5Photon {double xyz[3],dir[3],energy;', 'struct G5Photon {acc_t xyz[3];double dir[3],energy;'),
                     ('child.xyz[0]=x;child.xyz[1]=y;child.xyz[2]=z;', 'child.xyz[0]=px;child.xyz[1]=py;child.xyz[2]=pz;'))):
            SNAP_COUNTS['o:'+a] = SNAP_COUNTS.get('o:'+a, 0) + text.count(a)
            text = text.replace(a, b)
    if tray:
        for a, b in (('int m=g1_material(x,y,z,g);', 'if(dx!=rdx||dy!=rdy||dz!=rdz){ox=x;oy=y;oz=z;tt=0.;rdx=dx;rdy=dy;rdz=dz;}double rb[4];g1_ray(ox,oy,oz,dx,dy,dz,tt,g,rb);int m=int(rb[2]);'),
                     ('g1_boundary(x,y,z,dx,dy,dz,g,boundary);', 'boundary[0]=rb[0];boundary[1]=rb[1];'),
                     ('x+=dx*ds;y+=dy*ds;z+=dz*ds;', 'tt=interact?tt+ds:rb[3];x=ox+dx*tt;y=oy+dy*tt;z=oz+dz*tt;'),
                     ('x+=dx*1e-6;y+=dy*1e-6;z+=dz*1e-6;', ''),
                     ('for(int step=0;step<1000000;++step)', 'double ox=x,oy=y,oz=z,tt=0.,rdx=dx,rdy=dy,rdz=dz;for(int step=0;step<1000000;++step)'),
                     ('P5_FN void g1_detector(', (('#define G1_O64 1\n'+(HERE/'tray.h').read_text()) if o64 else (HERE/'tray.h').read_text())+'\nP5_FN void g1_detector(')):
            SNAP_COUNTS[a] = SNAP_COUNTS.get(a, 0) + text.count(a)
            text = text.replace(a, b)
    if tray and o64:
        for a, b in (('double ox=x,oy=y,oz=z,tt=0.,rdx=dx,rdy=dy,rdz=dz;', 'acc_t ox=px0,oy=py0,oz=pz0,px=px0,py=py0,pz=pz0;double tt=0.,rdx=dx,rdy=dy,rdz=dz;'),
                     ('ox=x;oy=y;oz=z;tt=0.;', 'ox=px;oy=py;oz=pz;tt=0.;'),
                     ('g1_ray(ox,oy,oz,dx,dy,dz,tt,g,rb);', 'g1_ray_o(ox,oy,oz,dx,dy,dz,tt,g,rb);'),
                     ('x=ox+dx*tt;y=oy+dy*tt;z=oz+dz*tt;', 'px=ox+acc_t(dx)*tt;py=oy+acc_t(dy)*tt;pz=oz+acc_t(dz)*tt;x=px;y=py;z=pz;')):
            SNAP_COUNTS['p:'+a] = SNAP_COUNTS.get('p:'+a, 0) + text.count(a)
            text = text.replace(a, b)
        if step:  # restart the ray at every step end (O in double, t back to 0); collision distance in double
            a = 'tt=interact?tt+ds:rb[3];px=ox+acc_t(dx)*tt;py=oy+acc_t(dy)*tt;pz=oz+acc_t(dz)*tt;x=px;y=py;z=pz;'
            b = 'acc_t adv=interact?acc_t(tau)/acc_t(mu>0?mu:1e-30):acc_t(rb[3]);px=ox+acc_t(dx)*adv;py=oy+acc_t(dy)*adv;pz=oz+acc_t(dz)*adv;x=px;y=py;z=pz;ox=px;oy=py;oz=pz;tt=0.;'
            SNAP_COUNTS['s:'+a] = SNAP_COUNTS.get('s:'+a, 0) + text.count(a)
            text = text.replace(a, b)
    if snap:
        for a, b in (('boundary[2];g1_boundary(x,y,z,dx,dy,dz,g,boundary);', 'boundary[5];g1_boundary_snap(x,y,z,dx,dy,dz,g,skip,boundary);'),
                     ('tau-=tb;x+=dx*1e-6;y+=dy*1e-6;z+=dz*1e-6;', 'tau-=tb;g1_snap(&x,&y,&z,dx,dy,dz,boundary,g);skip=int(boundary[2]);'),
                     ('for(int step=0;step<1000000;++step)', 'int skip=-1;for(int step=0;step<1000000;++step)'),
                     ('++ints[0];', 'skip=-1;++ints[0];'),
                     ('P5_FN void g1_detector(', (HERE/'snap.h').read_text()+'\nP5_FN void g1_detector(')):
            SNAP_COUNTS[a] = SNAP_COUNTS.get(a, 0) + text.count(a)
            text = text.replace(a, b)
    # fp32 ulp at 50 cm is ~4e-6 cm, so the 1e-6 cm boundary nudge is lost (CPU twin: absorbed
    # 10800 -> 11718 of 20000). Widen it to 5e-5 cm (ulp at 65 cm ~8e-6) and the filter to 2e-5 cm; the source sits 1e-4 cm before the water face, so 5e-4 skipped the entry.
    for a, b in () if snap or tray else (('x+=dx*1e-6;y+=dy*1e-6;z+=dz*1e-6;', 'x+=dx*5e-5;y+=dy*5e-5;z+=dz*5e-5;'),
                 ('v[0]>1e-6 && v[0]<obj', 'v[0]>2e-5 && v[0]<obj'), ('v[1]>1e-6 && v[1]<obj', 'v[1]>2e-5 && v[1]<obj')):
        text = text.replace(a, b)
    if mixed:  # tallies stay double: only these pointers and g2_add are retyped
        for a, b in (('double *agg', 'acc_t *agg'), ('double *kerma,*h10,*count,*sum,*sum2,*box_count;', 'acc_t *kerma,*h10,*count,*sum,*sum2,*box_count;'),
                     ('g2_add(double *p,double v)', 'g2_add(acc_t *p,acc_t v)'), ('double *row=agg+', 'acc_t *row=agg+'), ('int n,double *out) {\n    G1Tables t={0,0,0,0,nm}', 'int n,acc_t *out) {\n    G1Tables t={0,0,0,0,nm}'), ('double *sum,double *sum2,double *count)', 'acc_t *sum,acc_t *sum2,acc_t *count)'),
                     ('double *kerma,double *h10,double *count,double *sum,double *sum2,double *box_count', 'acc_t *kerma,acc_t *h10,acc_t *count,acc_t *sum,acc_t *sum2,acc_t *box_count')):
            text = text.replace(a, b)
        if 'extern "C" void g2_probe(' in text:  # CPU-only probes, unused here
            text = text[:text.index('extern "C" void g2_probe(')]
    head = '#include <cmath>\n#include <cstdint>\n' if cpu else ''
    head += ('#define G1_EPS 1.1920929e-07\n' if single else '#define G1_EPS 2.220446049250313e-16\n') + '#define G1_SNAP_ULPS 4.\n' if snap else ''
    if not single:
        return head + text
    return head + '#ifndef ACC_T_DEF\n#define ACC_T_DEF\ntypedef double acc_t;\n#define double float\n#endif\n' + LIT.sub(r'\1f', text)


SCALAR = re.compile(r'\bdouble\b(?!\s*\*)(?!\s+\w+\s*\[)')


def scalar_fp32(text):
    """Scalar locals, parameters and returns become float; pointers stay double."""
    return SCALAR.sub('float', LIT.sub(r'\1f', text))


def partial_source(files):
    """core.cuda_source() with only `files` given scalar fp32 (positions, pointers stay double)."""
    here = HERE/'g2b'
    def expand(name, change):
        out = []
        for line in (here/name).read_text().splitlines():
            if line.startswith('#include "'):
                out.append(expand(line.split('"')[1], change))
            else:
                out.append(scalar_fp32(line) if change and name in files else line)
        return '\n'.join(out)
    full = core.cuda_source()
    plain = expand('g1_history.h', False)
    if full.count(plain) != 1:
        raise ValueError('cuda_source layout changed')
    return full.replace(plain, expand('g1_history.h', True))

def o64_source():
    """core.cuda_source() with the table files' const pointers made acc_t before expansion."""
    here = HERE/'g2b'
    def expand(name, change):
        out = []
        for line in (here/name).read_text().splitlines():
            if line.startswith('#include "'):
                out.append(expand(line.split('"')[1], change))
            elif change and name in TABLE_FILES:
                line = line.replace('const double *', 'const acc_t *')
                for x in ('*c,double total', '*r,double total', '*cs,double total', '*x,double *out'):
                    line = line.replace('const acc_t '+x, 'const double '+x)
                out.append(line)
            else:
                out.append(line)
        return '\n'.join(out)
    full = core.cuda_source()
    plain = expand('g1_history.h', False)
    if full.count(plain) != 1:
        raise ValueError('cuda_source layout changed')
    return full.replace(plain, expand('g1_history.h', True))


def inputs(n):
    a, source, spectrum, settings, manifest = bundle.load(HERE/SCENE)
    o, d, e = source_host.sample_source_photons(source, n, np.random.default_rng(CFG['source_seed']), spectrum)
    grid = g2_core.grid_from(CFG['grid']) if CFG['grid'] else None
    cfg = g2_tables.config(a, grid, (), -1)
    x = core.execution_arrays(a)
    global NPIX; NPIX = int(np.prod(a['detector'][14:16])) if a['detector'].size else 0
    nv = int(np.prod(grid.shape)) if grid else 0
    return a, x, cfg, nv, (o, d, e)


def unpack(agg, nm, kerma, h10):
    return dict(deposits=agg[:nm].tolist(), endings=agg[nm:nm+3].tolist(), scatter_sum=float(agg[nm+3]),
                n_fluorescence=float(agg[nm+4]), completed=float(agg[nm+6+11*int(NPIX)]), kerma_sum=float(kerma.sum()),
                h10_sum=float(h10.sum()), finite=bool(np.isfinite(agg).all() and np.isfinite(kerma).all()))


def cpu(n):
    """Build the CPU twin from fp32-substituted copies of every source and run it."""
    a, x, cfg, nv, (o, d, e) = inputs(n)
    rows = {}
    with tempfile.TemporaryDirectory() as tmp:
        for label, dt in VARIANTS:
            src = Path(tmp)/label; src.mkdir()
            for name in core.SOURCES:
                text = (HERE/'g2b'/name).read_text()
                (src/name).write_text(to_fp32(text, cpu=True, mixed=True, tray=True, t64=True) if label == 'tray_t64' else to_fp32(text, cpu=True, mixed=True, tray=True, o64=True, step=True) if label == 'step64' else to_fp32(text, cpu=True, mixed=True, tray=True, o64=True) if label == 'tray64o' else to_fp32(text, cpu=True, tray=True, single=False) if label == 'tray64' else to_fp32(text, cpu=True, mixed=True, tray=True) if label == 'tray' else to_fp32(text, cpu=True, snap=True, single=False) if label == 'snap64' else to_fp32(text, cpu=True, mixed=True, snap=True) if label == 'snap' else text if label == 'fp64' else '\n'.join(scalar_fp32(l) if not l.startswith('#include') else l for l in text.splitlines()) if label in PARTIAL and name in PARTIAL[label] else text if label in PARTIAL else to_fp32(text, cpu=True, mixed=label == 'mixed'))
            lib = src/'lib.so'
            flags = [f'-DG5_PHOTON_STACK_CAP=32', '-DG5_PHOTON_FAULT=0', '-DG5_TEST_TWO_PHOTONS=0',
                     '-DG5_TEST_LEGACY_LOCAL=0', '-DG5_SET_ID=1', '-DG5_SET_TAG=17852070779063545495ULL',
                     '-DP5_RNG_PHILOX', '-DP5_FAULT=0']
            r = subprocess.run(['clang++', *core.CPU_FLAGS, *flags, '-Wno-everything', str(src/'g1_cpu.cpp'), '-o', str(lib)],
                               capture_output=True, text=True)
            if r.returncode:
                raise RuntimeError(r.stderr[-2000:])
            import ctypes
            fn = ctypes.CDLL(str(lib)).g2_histories; fn.restype = None
            arr = {k: np.ascontiguousarray(a[k], dt) for k in ('centers', 'halves', 'world')}
            mats = np.ascontiguousarray(a['materials'], np.int64)
            npix = int(np.prod(a['detector'][14:16])) if a['detector'].size else 0
            det = np.ascontiguousarray(a['detector'], dt) if npix else None
            g = core.Geometry(arr['centers'].ctypes.data, arr['halves'].ctypes.data, mats.ctypes.data,
                              len(mats), int(a['background'].item()), arr['world'].ctypes.data, det.ctypes.data if npix else None)
            data = np.ascontiguousarray(x['data'], np.float64 if label in ('tray64o', 'step64', 'tray_t64') else dt); off = np.ascontiguousarray(x['offsets'], np.int64)
            oo, dd, ee = (np.ascontiguousarray(v, dt) for v in (o, d, e))
            nm = int(a['nm'].item())
            agg = np.zeros(nm+6+11*npix+2+10001+1, ACC[label]); rd = np.zeros((1, nm+2), dt); ri = np.zeros((1, 9), np.int64)
            table = np.ascontiguousarray(a['g2_table'], dt); c = np.ascontiguousarray(cfg, dt)
            kerma = np.zeros(nv, ACC[label]); h10 = np.zeros(nv, ACC[label])
            V = ctypes.c_void_p
            args = [V(data.ctypes.data), V(off.ctypes.data), ctypes.c_int(int(a['me'].item())), ctypes.c_int(int(a['ng'].item())),
                    ctypes.c_int(nm), ctypes.byref(g), ctypes.c_uint64(CFG['seed']), ctypes.c_uint64(0), ctypes.c_int(n),
                    V(oo.ctypes.data), V(dd.ctypes.data), V(ee.ctypes.data), ctypes.c_int(1), ctypes.c_int(0),
                    V(rd.ctypes.data), V(ri.ctypes.data), V(agg.ctypes.data), None, ctypes.c_int(0),
                    V(table.ctypes.data), V(c.ctypes.data), V(kerma.ctypes.data), V(h10.ctypes.data), None, None, None, None]
            t0 = time.perf_counter(); fn(*args)
            rows[label] = dict(unpack(agg.astype(np.float64), nm, kerma, h10), seconds=time.perf_counter()-t0)
    return rows


def ptx_f64(source, options):
    from cupy.cuda import nvrtc
    prog = nvrtc.createProgram(source, 'k.cu', [], [])
    try:
        nvrtc.compileProgram(prog, list(options))
    except Exception:
        raise RuntimeError(nvrtc.getProgramLog(prog))
    ptx = nvrtc.getPTX(prog)
    ptx = ptx.decode() if isinstance(ptx, bytes) else ptx
    return sum('.f64' in line for line in ptx.splitlines()), sum('.f32' in line for line in ptx.splitlines())


def cuda(n, repeats):
    import cupy as cp
    a, x, cfg, nv, (o, d, e) = inputs(n)
    nm = int(a['nm'].item())
    opts = core.CUDA_OPTIONS + ('-DG5_PHOTON_STACK_CAP=32', '-DG5_PHOTON_FAULT=0', '-DG5_TEST_TWO_PHOTONS=0',
                                '-DG5_TEST_LEGACY_LOCAL=0', '-DG5_SET_ID=1', '-DG5_SET_TAG=17852070779063545495ULL')
    props = cp.cuda.runtime.getDeviceProperties(0)
    out = dict(device=props['name'].decode() if isinstance(props['name'], bytes) else props['name'], n=n,
               options=list(opts), variants={}, runs=[])
    built = {}
    for label, dt in VARIANTS:
        src = core.cuda_source()
        if label in PARTIAL:
            src = partial_source(PARTIAL[label])
        elif label == 'tray_t64':
            SNAP_COUNTS.clear(); src = to_fp32(o64_source(), mixed=True, tray=True, t64=True)
            bad = {k: v for k, v in SNAP_COUNTS.items() if v != (1 if k.startswith('w:') or 'P5_FN void g1_detector(' in k else 2)}
            if bad:
                raise ValueError(f'tray_t64 replacement counts {bad}')
        elif label == 'step64':
            SNAP_COUNTS.clear(); src = to_fp32(o64_source(), mixed=True, tray=True, o64=True, step=True)
            bad = {k: v for k, v in SNAP_COUNTS.items() if v != (1 if k.startswith('w:') or 'P5_FN void g1_detector(' in k or k.startswith('o:') else 2)}
            if bad:
                raise ValueError(f'step64 replacement counts {bad}')
        elif label == 'tray64o':
            SNAP_COUNTS.clear(); src = to_fp32(o64_source(), mixed=True, tray=True, o64=True)
            bad = {k: v for k, v in SNAP_COUNTS.items() if v != (1 if k.startswith('w:') or 'P5_FN void g1_detector(' in k or k.startswith('o:') else 2)}
            if bad:
                raise ValueError(f'tray64o replacement counts {bad}')
        elif label == 'tray':
            SNAP_COUNTS.clear(); src = to_fp32(src, mixed=True, tray=True)
            if [v for k, v in SNAP_COUNTS.items() if not k.startswith('w:')] != [2, 2, 2, 2, 2, 1] or [v for k, v in SNAP_COUNTS.items() if k.startswith('w:')] != [1, 1]:
                raise ValueError(f'tray replacement counts {SNAP_COUNTS}')
        elif label == 'snap':
            SNAP_COUNTS.clear(); src = to_fp32(src, mixed=True, snap=True)
            if list(SNAP_COUNTS.values()) != [2, 2, 2, 2, 1]:
                raise ValueError(f'snap replacement counts {SNAP_COUNTS}')
        elif label != 'fp64':
            src = to_fp32(src, mixed=label == 'mixed')
        f64, f32 = ptx_f64(src, opts)
        t0 = time.perf_counter()
        fn = cp.RawModule(code=src, backend='nvrtc', options=opts).get_function('g2_histories_kernel'); fn.compile()
        out['variants'][label] = dict(ptx_f64_lines=f64, ptx_f32_lines=f32, compile_s=time.perf_counter()-t0)
        g = {k: cp.asarray(np.ascontiguousarray(a[k], dt)) for k in ('centers', 'halves', 'world')}
        built[label] = dict(fn=fn, dt=dt, acc=ACC[label], g=g, mats=cp.asarray(np.ascontiguousarray(a['materials'], np.int64)),
                            data=cp.asarray(x['data'].astype(np.float64 if label in ('tray64o', 'step64', 'tray_t64') else dt)), off=cp.asarray(x['offsets'].astype(np.int64)),
                            src=[cp.asarray(v.astype(dt)) for v in (o, d, e)],
                            table=cp.asarray(a['g2_table'].astype(dt)), det=cp.asarray(np.ascontiguousarray(a['detector'], dt)), cfg=cp.asarray(cfg.astype(dt)))

    def launch(b):
        dt = b['dt']
        npix = int(np.prod(a['detector'][14:16])) if a['detector'].size else 0
        agg = cp.zeros(nm+6+11*npix+2+10001+1, b['acc']); rd = cp.zeros((1, nm+2), dt); ri = cp.zeros((1, 9), cp.int64)
        kerma = cp.zeros(nv, b['acc']); h10 = cp.zeros(nv, b['acc']); z = np.uint64(0)
        args = (b['data'], b['off'], np.int32(int(a['me'].item())), np.int32(int(a['ng'].item())), np.int32(nm),
                b['g']['centers'], b['g']['halves'], b['mats'], np.int32(len(a['materials'])), np.int32(int(a['background'].item())),
                b['g']['world'], b['det'] if npix else z, np.uint64(CFG['seed']), np.uint64(0), np.int32(n), *b['src'], np.int32(1), np.int32(0),
                rd, ri, agg, z, np.int32(0), b['table'], b['cfg'], kerma, h10, z, cp.zeros(0, b['acc']), cp.zeros(0, b['acc']), z)
        start, stop = cp.cuda.Event(), cp.cuda.Event()
        start.record(); b['fn'](((n+127)//128,), (128,), args); stop.record(); stop.synchronize()
        ms = cp.cuda.get_elapsed_time(start, stop)
        return ms/1000, unpack(cp.asnumpy(agg).astype(np.float64), nm, cp.asnumpy(kerma), cp.asnumpy(h10))

    for label in built:
        launch(built[label])  # warm-up
    for r in range(repeats):
        order = tuple(built)
        for label in (order if r % 2 == 0 else order[::-1]):
            s, res = launch(built[label])
            out['runs'].append(dict(variant=label, repeat=r, kernel_s=s, **res))
    import statistics
    med = {v: statistics.median(x['kernel_s'] for x in out['runs'] if x['variant'] == v) for v in built}
    out['median_kernel_s'] = med
    out['ratio_over_fp64'] = {v: med[v]/med['fp64'] for v in med}
    return out


if __name__ == '__main__':
    device, n, repeats = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    result = cpu(n) if device == 'cpu' else cuda(n, repeats)
    Path('results.json').write_text(json.dumps(result, indent=1)+'\n')
    print(json.dumps(result)[:1500])
