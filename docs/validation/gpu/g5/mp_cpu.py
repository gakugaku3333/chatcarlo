"""Local mixed-precision gates. The CPU twin is the unchanged reference."""
import argparse
import ctypes as ct
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3] if HERE.name == 'g5' else HERE
sys.path.insert(0, str(ROOT))

from chatcarlo.gpu import bundle, core, g2_core
from chatcarlo.gpu.g2_tables import config
from chatcarlo.gpu.photon_totals import elements
from chatcarlo.gpu.source_host import sample_source_photons

DOUBLE_SHA = '6538c35588994c160c87b28df4e139951f9b0c9e450db274335ec4ce386aaf94'
CPU_DIGEST = 'g1-e538d72a6579b0926d6d.so'
BASELINE = '8aa38c58a298c7d6a2fc6ff8fc75258bb53b9f22'
CPU_FLAGS = ('-DP5_RNG_PHILOX',)
KERNELS = ('g1_histories_kernel', 'g2_histories_kernel', 'g5_physics_set_kernel',
           'mixed_history_probe', 'mixed_ray_probe', 'mixed_table_probe',
           'mixed_selection_probe', 'mixed_shell_probe', 'mixed_sum_probe')
NAMES = ('g2b', 'g4', 'hz')


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def options():
    return tuple(core.compilation('mixed')['options'])


def syntax_check():
    shim = '''
#include <cmath>
#define __device__
#define __global__
struct Shape {int x;};
extern Shape blockIdx, threadIdx, blockDim;
double atomicAdd(double*,double);
float atomicAdd(float*,float);
double __longlong_as_double(unsigned long long);
#undef INFINITY
#undef NAN
'''
    flags = [opt for opt in options() if opt.startswith('-D')]
    subprocess.run(['clang++', '-x', 'c++', '-std=c++11', '-fsyntax-only', *flags, '-'],
                   text=True, input=shim+core.cuda_source('mixed'), check=True)


def assembly(work):
    syntax_check()
    assert sha(core.cuda_source('double')) == DOUBLE_SHA
    assert core.cuda_source() == core.cuda_source('double')
    native = core.cpu_library(work, CPU_FLAGS)
    assert native.name == CPU_DIGEST
    # Build the pinned source at the same output path (Mach-O embeds it).
    before = work/'baseline-source'
    before.mkdir(exist_ok=True)
    for filename in core.SOURCES:
        source = subprocess.check_output(['git', 'show', f'{BASELINE}:chatcarlo/gpu/{filename}'], cwd=ROOT)
        (before/filename).write_bytes(source)
    reference_path = work/'baseline-copy.so'
    compiler = shutil.which('clang++') or shutil.which('g++')
    current_sha = bundle.sha(native)
    native.replace(reference_path)
    try:
        subprocess.run([compiler,*core.CPU_FLAGS,*CPU_FLAGS,str(before/'g1_cpu.cpp'),
                        '-o',str(native)],check=True)
        assert bundle.sha(native) == current_sha
    finally:
        reference_path.replace(native)
    assert set(core.MIXED_RUNTIME) <= set(bundle.RUNTIME)
    assert not set(core.MIXED_RUNTIME) & set(core.SOURCES)
    return dict(double_sha256=DOUBLE_SHA, mixed=core.compilation('mixed'),
                cpu_digest=native.name, cpu_sha256=bundle.sha(native))


def build_inputs(work):
    from c3_gate import scenarios
    scenes = scenarios()
    inputs = {}
    for name in NAMES:
        cfg, scene, plane = scenes[name]
        path = Path(work)/name
        bundle.create(scene, plane, path, g2_tally=True)
        loaded = bundle.load(path)
        if name in ('g2b', 'g4') and loaded[3]['scene_sha256'] != cfg['scene_model_sha256']:
            raise ValueError('scene registration mismatch: '+name)
        inputs[name] = loaded, cfg['grid']
    return inputs


def compile_shared(work, name, source, flags=CPU_FLAGS):
    path = Path(work)/(name+'.cpp')
    path.write_text(source)
    library = path.with_suffix('.so')
    compiler=shutil.which('clang++') or shutil.which('g++')
    subprocess.run([compiler, *core.CPU_FLAGS, *flags, str(path), '-o', str(library)], check=True)
    return ct.CDLL(str(library))


def pointer(value):
    return None if value is None else ct.c_void_p(value.ctypes.data)


def native_call(fn, args):
    fn.restype = None
    fn(*[pointer(arg) if isinstance(arg, np.ndarray) else arg for arg in args])


class CpuProbes:
    def __init__(self, work):
        self.lib = compile_shared(work, 'mixed', core.mixed_source('g5_mixed_cpu.cpp'),
                                  CPU_FLAGS+core.set_options(core.physics_sets.declaration()))
        self.lib.mixed_test_thread.argtypes = [ct.c_uint]
        self.lib.mixed_test_thread.restype = None

    def __call__(self, name, n, args):
        fn = getattr(self.lib, name)
        for t in range(n):
            self.lib.mixed_test_thread(t)
            native_call(fn, args)
        self.lib.mixed_test_thread(0)


def probe_reference(work):
    """Use the double functions and a test-only shell selector with a fixed stream."""
    source = core.cuda_source()
    source = source[:source.index('extern "C" __global__ void g1_histories_kernel')]
    shell_start = source.index('P5_FN int g5_shell(')
    shell_end = source.index('// CK is an unconditional', shell_start)
    shell = source[shell_start:shell_end].replace('RngState *rng', 'C3FixedUniform *rng')
    shell = shell.replace('g5_shell(', 'fixed_shell(')
    return compile_shared(work, 'reference', source+shell+'''
extern "C" void mp_reference(const double *data,const long long *offsets,const double *table,
    const double *cfg,int nm,int m,const double *e,int n,double *out) {
    G1Tables t={data,offsets,0,0,nm};int width=10+6*int(g1_photons(&t,m)[0]);
    G2Tally tally={table,cfg,nm,0,0,0,0,0,0};
    for(int i=0;i<n;++i){
        c3_probe_row(&t,m,e[i],out+i*width);
        out[i*width+width-2]=g2_muen(&tally,m,e[i]);
        out[i*width+width-1]=g2_h10(&tally,e[i]);
    }
}
extern "C" void mp_shell(const double *data,const long long *offsets,int m,int el,
    const double *energy,int n,double *out) {
    G1Tables t={data,offsets,0,0,0};
    const double *p=g1_photons(&t,m),*d=g5_element(p,el),*edges=g5_field(p,el,5);
    for(int i=0;i<n;++i)for(int sh=0;sh<9;++sh){
        double e=energy[i];
        out[18*i+sh]=e>edges[sh];
        out[18*i+9+sh]=e>edges[sh]?g5_interp(e,g5_field(p,el,0),g5_field(p,el,4),int(d[2]),9,sh):0.;
    }
}
extern "C" void mp_select(const double *data,const long long *offsets,int m,const double *x,int n,int *out) {
    G1Tables t={data,offsets,0,0,0};
    const double *p=g1_photons(&t,m);int ne=int(p[0]);
    for(int i=0;i<n;++i,x+=4){
        C3FixedUniform rng={x[3],0};
        C3Interval q=c3_interval(&t,m,x[0]);int channel=int(x[1]);
        if(q.k>=0)out[2*i]=c3_select(&q,ne,channel-1,&rng);
        else {
            double total=0.;
            for(int j=0;j<ne;++j)total+=g5_element(p,j)[1]*g5_value(p,j,channel,x[0]);
            double r=x[3]*total;out[2*i]=ne-1;
            for(int j=0;j<ne;++j){r-=g5_element(p,j)[1]*g5_value(p,j,channel,x[0]);if(r<=0.){out[2*i]=j;break;}}
        }
        out[2*i+1]=fixed_shell(p,int(x[2]),x[0],&rng);
    }
}
''')


def photon_data(a, m):
    start = a['offsets'][20]
    data = a['data'][start+int(a['data'][start+m]):]
    headers = data[2:2+17*int(data[0])].reshape(-1,17)
    edges = [data[int(h[9]):int(h[9])+9] for h in headers]
    lines = [data[int(h[12]):int(h[12])+4*int(h[3])].reshape(-1,4)[:,1] for h in headers]
    return edges, lines


def points(a, m):
    p = a['c3_totals'][a['c3_offsets'][m]:]
    n = int(p[0])
    nodes = p[4+n:4+2*n]
    edges, lines = photon_data(a, m)
    edge = np.unique(np.r_[5., 150., *edges])
    edge = edge[edge>0]
    rounded = edge.astype(np.float32)
    ulps = np.r_[edge, np.nextafter(edge,-np.inf), np.nextafter(edge,np.inf),
                 np.nextafter(rounded,np.float32(-np.inf)), np.nextafter(rounded,np.float32(np.inf))]
    size, nh = map(int,a['g2_sizes'][:2])
    xaamdi = np.exp(a['g2_table'][m*size:m*size+int(a['g2_sizes'][2+m])])
    offset = 5*int(a['nm'])*size+int(a['nm'])
    icrp = np.exp(a['g2_table'][offset:offset+nh])
    interior = nodes[:-1,None]+np.diff(nodes)[:,None]*np.arange(1,9)/9
    return np.unique(np.r_[nodes, interior.ravel(), ulps, *lines, xaamdi, icrp,
                           15.86102294921875, 13.03501033782959, 15.200000762939453])


def close_relative(ref, mixed):
    same = (ref==mixed) | (np.isnan(ref)&np.isnan(mixed))
    with np.errstate(invalid='ignore', divide='ignore'):
        error = np.where(same, 0., np.abs(mixed-ref)/np.abs(ref))
    return np.where(np.isnan(error), np.inf, error)



def selection_boundaries(expected, actual, uniform):
    """Compare the 1,000 fixed uniforms for every row, excluding boundary bands."""
    def cdf(weights):
        cum=weights.cumsum(axis=1)
        total=cum[:,-1:]
        return np.divide(cum,total,out=np.zeros_like(cum),where=total!=0), total[:,0]!=0

    old,old_valid=cdf(expected)
    new,new_valid=cdf(actual)
    old=old[:,:-1]
    new=new[:,:-1]
    lo=np.searchsorted(uniform,old-1e-5,side='left')
    hi=np.searchsorted(uniform,old+1e-5,side='right')
    previous=np.c_[np.zeros(len(hi),int),hi[:,:-1]][:,:hi.shape[1]]
    excluded=int(np.maximum(0,hi-np.maximum(lo,previous)).sum())
    suspicious=np.flatnonzero((old_valid!=new_valid)|np.any(abs(old-new)>1e-5,axis=1))
    mismatches=0
    for i in suspicious:
        within=np.any(abs(old[i, None,:]-uniform[:,None])<=1e-5,axis=1)
        ref=np.searchsorted(old[i],uniform,side='left') if old_valid[i] else -1
        got=np.searchsorted(new[i],uniform,side='left') if new_valid[i] else -1
        mismatches+=int(np.count_nonzero((ref!=got)&~within))
    return excluded,mismatches

def m2(inputs, reference, probe):
    result = {}
    mismatches = []
    uniform = (np.random.default_rng(20261206).integers(0, 2**23, size=1000)+.5)/2**23
    sorted_uniform=np.sort(uniform)
    for name, (loaded, _) in inputs.items():
        a, _, _, settings, _ = loaded
        execution = core.execution_arrays(a)
        data = execution['data'], execution['offsets']
        nm = int(a['nm'])
        cfg = config(a)
        for m, material in enumerate(settings['material_names']):
            key = name+'/'+material
            original = points(a,m)
            energy, inverse = np.unique(original.astype(np.float32),return_inverse=True)
            ne = len(list(elements(a,m)))
            width = 8+6*ne
            exact = np.empty((len(energy),width+2))
            mixed = np.empty_like(exact)
            base = [*data,a['g2_table']]
            native_call(reference.mp_reference, [*base,cfg,nm,m,energy.astype(float),len(energy),exact])
            raw = np.empty((len(original),width+2))
            native_call(reference.mp_reference, [*base,cfg,nm,m,original,len(original),raw])
            probe('mixed_table_probe',len(energy),[*base,cfg.astype(np.float32),nm,m,energy,len(energy),mixed])
            cols = np.r_[np.arange(width-2), width, width+1]
            err = close_relative(exact[:,cols],mixed[:,cols])
            at, col = np.unravel_index(np.argmax(err),err.shape)
            max_error = float(err[at,col])
            branch = int(np.count_nonzero(exact[:,width-2]!=mixed[:,width-2]))
            row = dict(points=len(energy), max_relative_error=max_error if np.isfinite(max_error) else None,
                       worst_energy_keV=float(energy[at]), worst_column=int(cols[col]), c3_branch_mismatch=branch,
                       shell_threshold_mismatch=0, selection_mismatch=0, excluded=0,
                       native_selection_mismatch=0, native_excluded=0, rounding_crossings=[])
            raw_branch=raw[:,width-2]
            rounded_branch=exact[inverse,width-2]
            changed=(raw_branch<0)!=(rounded_branch<0)
            row['c3_rounding_crossings']=[[float(e),float(f),int(i),int(j)] for e,f,i,j in
                zip(original[changed],energy[inverse[changed]],raw_branch[changed],rounded_branch[changed])]
            edges,_ = photon_data(a,m)
            for limit in np.unique(np.r_[5.,150.,*edges]):
                ef = original.astype(np.float32).astype(float)
                changed = ((original>limit)!=(ef>limit)) | ((original<limit)!=(ef<limit))
                row['rounding_crossings'].extend([float(limit),float(e),float(f)]
                                                 for e,f in zip(original[changed],ef[changed]))
            selection_index = np.linspace(0,len(energy)-1,len(uniform),dtype=int)
            for c in range(3):
                weight_slice=slice(6+3*ne+c*ne,6+3*ne+(c+1)*ne)
                count,miss=selection_boundaries(exact[:,weight_slice],mixed[:,weight_slice],sorted_uniform)
                row['excluded']+=count
                row['selection_mismatch']+=miss
            for el in range(ne):
                shell_ref = np.empty((len(energy),18))
                shell_mixed = np.empty_like(shell_ref)
                native_call(reference.mp_shell,[*data,m,el,energy.astype(float),len(energy),shell_ref])
                probe('mixed_shell_probe',len(energy),[*data,m,el,energy,len(energy),shell_mixed])
                row['shell_threshold_mismatch'] += int(np.count_nonzero(shell_ref[:,:9]!=shell_mixed[:,:9]))
                count,miss=selection_boundaries(shell_ref[:,9:],shell_mixed[:,9:],sorted_uniform)
                row['excluded']+=count
                row['selection_mismatch']+=miss
                for c in range(3):
                    x = np.column_stack((energy[selection_index],np.full(1000,c+1),np.full(1000,el),uniform))
                    old = np.zeros((1000,2),np.int32)
                    new = np.zeros_like(old)
                    native_call(reference.mp_select,[*data,m,x,len(x),old])
                    probe('mixed_selection_probe',len(x),[*data,m,x.astype(np.float32),len(x),new])
                    weights = exact[selection_index,6+3*ne+c*ne:6+3*ne+(c+1)*ne]
                    for k,w in enumerate((weights,shell_ref[selection_index,9:])):
                        cumulative = w.cumsum(axis=1)
                        total = cumulative[:,-1:]
                        boundaries = np.divide(cumulative,total,out=np.zeros_like(cumulative),where=total!=0)
                        skip = np.any(np.abs(boundaries[:,:-1]-uniform[:,None])<=1e-5,axis=1)
                        row['native_excluded'] += int(skip.sum())
                        row['native_selection_mismatch'] += int(np.count_nonzero((old[:,k]!=new[:,k])&~skip))
            row['fixed_uniform_comparisons']=len(energy)*len(uniform)*(3+ne)
            if max_error>1e-5 or branch or any(row[k] for k in (
                    'shell_threshold_mismatch','selection_mismatch','native_selection_mismatch')):
                mismatches.append(key)
            result[key]=row
    return dict(status='fail' if mismatches else 'pass', failed=mismatches, materials=result)


def m7(probe):
    contributions = np.tile([1.,1e-8],5_000_000)
    sequential = float(np.cumsum(contributions)[-1])
    analytic = 5_000_000*(1.+1e-8)
    out = np.zeros(2)
    probe('mixed_sum_probe',1,[len(contributions),out])
    delta = abs(out[1]-analytic)/analytic
    return dict(status='pass' if out[0]==sequential and delta>1e-9 else 'fail',
                mixed=float(out[0]), reference=sequential, fp32_relative_error=float(delta))


def cpu_report(work, inputs):
    probe = CpuProbes(work)
    identity = dict(assembly=assembly(work),
                    bundles={k: v[0][-1] for k,v in inputs.items()},
                    rays_sha256=bundle.sha(HERE/'mp_rays.json'))
    ref = probe_reference(work)
    geometry=m3(inputs,probe,ref)
    accumulation=m7(probe)
    accumulation['moments']={k:geometry['rays'][k]['mismatch'] for k in
                             ('short_box','parent_fluorescent_pixel')}
    if any(accumulation['moments'].values()):
        accumulation['status']='fail'
    return dict(identity=identity, m2=m2(inputs,ref,probe),
                m3=geometry, m7=accumulation, health=health_faults())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',required=True,type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='chatcarlo-mp-') as temp:
        work=Path(temp)
        report=cpu_report(work,build_inputs(work/'bundles'))
    report['status'] = 'pass' if all(report[k]['status']=='pass' for k in ('m2','m3','m7','health')) else 'fail'
    write(args.out/'mp_cpu.json',report)
    print(report['status'])
    return int(report['status']!='pass')


def analytic_box(o, d, lo, hi):
    bounds = []
    for axis in range(3):
        if d[axis] == 0:
            if not lo[axis]<=o[axis]<=hi[axis]:
                return None
        else:
            p, q = sorted(((lo[axis]-o[axis])/d[axis],(hi[axis]-o[axis])/d[axis]))
            bounds.append((p,q,axis,lo[axis] if d[axis]>0 else hi[axis],
                           hi[axis] if d[axis]>0 else lo[axis]))
    front = max(bounds,key=lambda x:x[0])
    back = min(bounds,key=lambda x:x[1])
    if front[0]>=back[1]:
        return None
    return (front[0],front[2],front[3]),(back[1],back[2],back[4])


def analytically_trace(o,d,centers,halves,mats,world,det,stop=None):
    w = analytic_box(o,d,world[:3]-world[3:],world[:3]+world[3:])
    if w and w[1][0]<0:
        return [], 1, None
    intervals = [(analytic_box(o,d,c-h,c+h), int(m)) for c,h,m in zip(centers,halves,mats)] if w else []
    intervals = [(v,m) for v,m in intervals if v]
    detector = None
    if len(det):
        denom = d@det[3:6]
        if denom < 0:
            distance = (det[:3]-o)@det[3:6]/denom
            rel = o+distance*d-det[:3]
            p = np.array([rel@det[6:9],rel@det[9:12]])
            x = (p+det[12:14]/2)/(det[12:14]/det[14:16])
            if distance>=0 and np.all(x>=0) and np.all(x<det[14:16]):
                detector = distance, tuple(x.astype(int))
    end = w[1] if w else (np.inf,-1,0)
    ending = 1
    if stop is not None and stop<end[0]:
        end = stop,-1,0
        ending = 0
    if detector is not None and detector[0]<=end[0]:
        end = detector[0],-1,0
        ending = 2
    middle = {p[0]:p for v,_ in intervals for p in v if 0<p[0]<end[0]}
    steps = []
    left = 0.
    for right,axis,face in [*sorted(middle.values()),end]:
        midpoint = left+(right-left)/2
        mat = 0
        for (entry,exit),m in intervals:
            if entry[0]<=midpoint<exit[0]:
                mat = m
        if right>left:
            tolerance = (4*2**-23*(abs(o[axis])+abs(face)+right)/abs(d[axis])
                         if axis>=0 else 4*2**-23*(1+abs(right)))
            steps.append((mat,float(left),float(right),float(tolerance)))
        left = right
    return steps,ending,detector[1] if ending==2 else None


def ray_buffers(a,test):
    if test.get('bundle') == 'g4':
        return a['centers'],a['halves'],a['materials'],a['world'],a['detector']
    boxes = test['boxes']
    return (np.array([b[0] for b in boxes],float).reshape(-1,3),
            np.array([b[1] for b in boxes],float).reshape(-1,3),
            np.array([b[2] for b in boxes],np.int64),np.array(test['world'],float),
            np.array([0,0,0,0,0,1,1,0,0,0,1,0,2,2,2,2],float)
            if test.get('detector') else np.array([],float))


def ray_case(inputs, probe, reference, test):
    from chatcarlo.gpu.core import _merge_faces
    name = test.get('bundle','g2b')
    a=inputs[name][0][0]
    centers,halves,mats,world,det=ray_buffers(a,test)
    n=len(mats)+1
    c=np.vstack((centers,world[:3]));h=np.vstack((halves,world[3:]))
    geo=_merge_faces(np.vstack((c-h,c+h))).astype(np.float32)
    lo,hi=geo[:n-1].copy(),geo[n:-1].copy()
    w=geo[[n-1,2*n-1]].ravel()
    o,d=np.array(test['o'],float),np.array(test['d'],float)
    fd=det.astype(np.float32) if det.size else None
    eo=np.array([60.],np.float32)
    collision=test.get('collision')
    turn=np.array(test['turn'],float) if 'turn' in test else None
    expected,end,pixel=analytically_trace(o,d,centers,halves,mats,world,det,collision)
    direct_end=3 if end==0 else end
    if turn is not None:
        second_leg,end,pixel=analytically_trace(o+d*collision,turn,centers,halves,mats,world,det)
        expected+=second_leg
        direct_end=end
    direct = np.full((len(mats)*4+20,6),np.nan)
    probe('mixed_ray_probe',1,[lo,hi,mats,len(mats),0,w,fd,o.astype(np.float32),d.astype(np.float32),
                               direct,len(direct),None if collision is None else np.array([collision],np.float32),
                               None if turn is None else turn.astype(np.float32)])
    observed = direct[np.isfinite(direct[:,0])]
    mismatch=[]
    if np.isfinite(expected[-1][2] if expected else 0.):
        actual = [row for row in observed if row[2]>row[1]]
        if len(actual)!=len(expected) or any(int(v[0])!=u[0] or abs(v[2]-u[2])>u[3]
                                              for u,v in zip(expected,actual)):
            mismatch.append('boundary intervals')
        if not len(observed) or observed[-1,3]!=direct_end:
            mismatch.append('boundary ending')
        if pixel is not None and tuple(observed[-1,4:6])!=pixel:
            mismatch.append('boundary pixel')
    nm=int(a['nm']);npix=4 if test.get('detector') else int(np.prod(det[14:16])) if len(det) else 0
    r=core.execution_arrays(a)
    tau=1e30
    if 'collision' in test:
        c0=np.zeros((1,10+6*len(list(elements(a,0)))))
        native_call(reference.mp_reference,[r['data'],r['offsets'],a['g2_table'],config(a),nm,0,eo.astype(float),1,c0])
        col=3+3*len(list(elements(a,0)))
        density=np.float32(r['data'][r['offsets'][19]])
        mu=np.sum(c0[0,col:col+3].astype(np.float32),dtype=np.float32)*density
        tau=np.float32(mu*np.float32(test['collision']))
    grid=SimpleNamespace(origin_cm=np.zeros(3),shape=(2,2,2),voxel_size_cm=1.) if test.get('grid') else None
    boxes=[('probe',*test['score_box'])] if test.get('score_box') else []
    cfg=config(a,grid,boxes,-1).astype(np.float32)
    nv=8 if grid else 0
    dose=np.zeros(nv);h10=np.zeros(nv)
    scoring=np.zeros(len(boxes));second=np.zeros_like(scoring);count=np.zeros_like(scoring)
    rx=np.zeros(nm+2);ri=np.zeros(9,np.int64);agg=np.zeros(nm+11*npix+10042)
    trace=np.full((len(mats)*4+20,8),np.nan)
    mode=3 if test.get('pair') else 1 if 'turn' in test else 0
    verify=np.array([tau,*test.get('turn',[0,0,0]),20.,0.,0.,-1.,0.],np.float32)
    verify.view(np.int32)[8]=mode
    args=[r['data'],r['offsets'],int(a['me']),int(a['ng']),nm,lo,hi,mats,len(mats),0,w,fd,
          ct.c_ulonglong(445),ct.c_ulonglong(0),1,o.astype(np.float32),d.astype(np.float32),
          eo,1,1,rx,ri,agg,trace,len(trace),a['g2_table'],cfg,dose,h10,None,scoring,second,count,verify]
    probe('mixed_history_probe',1,args)
    ending=0 if 'collision' in test and 'turn' not in test else end
    if ri[8] or ri[3]!=ending:
        mismatch.append('history ending or step limit')
    if pixel is not None and (tuple(ri[4:6])!=pixel or agg[nm+2]!=(2 if mode==3 else 1)):
        mismatch.append('history pixel or count')
    if test.get('tie') and (rx[3]!=60 or rx[2]!=0):
        mismatch.append('optical distance tie deposit')
    valid_trace=trace[np.isfinite(trace[:,0])]
    expected_materials=[p[0] for p in expected]
    if ri[8]!=0:
        mismatch.append('abnormal termination')
    if 'collision' not in test and not test.get('pair') and expected and list(valid_trace[:len(expected),4])!=expected_materials:
        mismatch.append('history material sequence')
    if 'turn' in test and list(valid_trace[:,4])!=expected_materials:
        mismatch.append('history turn material sequence')
    if grid:
        actual_cells=np.flatnonzero(dose).tolist()
        wanted={'two_axes':[0,6],'three_axes':[0,7],'grid_upper':[]}[test['id']]
        if actual_cells!=wanted:
            mismatch.append('history grid cells')
    if boxes:
        both=np.empty((1,10+6*len(list(elements(a,0)))))
        native_call(reference.mp_reference,[r['data'],r['offsets'],a['g2_table'],
                    config(a),nm,0,eo.astype(float),1,both])
        density=a['g2_table'][5*nm*int(a['g2_sizes'][0])]
        lo_box,hi_box=map(np.asarray,test['score_box'])
        overlap=analytic_box(o,d,lo_box,hi_box)
        expected_length=overlap[1][0]-overlap[0][0]
        actual_length=scoring[0]/(60*both[0,-2]*density)
        if (abs(actual_length-expected_length)>4*2**-23*(abs(o[0])+abs(hi_box[0])+overlap[1][0])
                or second[0]!=scoring[0]**2 or count[0]!=1):
            mismatch.append('box sum, sum2 or count')
    if test.get('pair'):
        start=nm+5
        if agg[start+6*npix+3]!=60.**2 or agg[start+5*npix+3]!=60.:
            mismatch.append('detector energy cross term')
    finite=lambda x:float(x) if np.isfinite(x) else None
    tracks=[[float(v[0]),finite(v[1]),finite(v[2])] for v in observed]
    def material_lengths(rows):
        totals={}
        for m,left,right,*_ in rows:
            if right is not None and np.isfinite(right):
                totals[int(m)]=totals.get(int(m),0.)+max(0.,right-left)
        return totals
    lm,le=material_lengths(tracks),material_lengths(expected)
    depth = {str(k):lm.get(k,0.)-le.get(k,0.) for k in set(lm)|set(le)}
    return dict(classification=test['classification'],mismatch=mismatch,ending=int(ri[3]),
                history_materials=valid_trace[:,4].astype(int).tolist(),pixel=ri[4:6].tolist(),
                cells=np.flatnonzero(dose).tolist(),segments=tracks,material_length_delta_cm=depth)


def m3(inputs,probe,reference):
    rays=json.loads((HERE/'mp_rays.json').read_text())
    rows={r['id']:ray_case(inputs,probe,reference,r) for r in rays}
    failed=[k for k,r in rows.items() if r['classification']=='match' and r['mismatch']]
    return dict(status='fail' if failed else 'pass',failed=failed,rays=rows)


def health_faults():
    correct = dict(deposits=np.array([20.]),terminals=np.array([[0,-1,-1,40.]]))
    core.check_energy(correct,[60.])
    failures=[]
    for name,bad in [('deposit',dict(correct,deposits=np.array([19.]))),
                     ('terminal',dict(correct,terminals=np.empty((0,4))))]:
        try:
            core.check_energy(bad,[60.])
        except ValueError:
            failures.append(name)
    return dict(status='pass' if len(failures)==2 else 'fail',caught=failures)


if __name__=='__main__':
    sys.exit(main())
