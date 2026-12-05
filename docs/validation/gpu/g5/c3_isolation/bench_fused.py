import sys,time,json,statistics,tempfile
from pathlib import Path
sys.path.insert(0,sys.argv[1]);sys.path.insert(0,'.')
import numpy as np
from chatcarlo.gpu import core,g2_core
from chatcarlo.gpu.bundle import create,load
from chatcarlo.scene import load_scene
from chatcarlo.source import sample_source_photons
R='/Users/oishifamily/Projects/viveMonte/'
cfg={c['id']:c for c in json.load(open(R+'docs/validation/gpu/g5/a1_speed_configs.json'))['configurations']}
case=sys.argv[2];c=cfg[case];n=int(sys.argv[3])
sc=load_scene(R+c['scene'])
tmp=Path(tempfile.mkdtemp(dir=sys.argv[1]))
det=None
if c['detector']:
    from chatcarlo.gpu import engine
det=None
create(sc,None,tmp,g2_tally=bool(c['grid']))
a,src,spec,settings,_=load(tmp)
o,d,e=sample_source_photons(sc.raw['source'],n,np.random.default_rng(c['source_seed']))
variants=sys.argv[4].split(',')
drivers={}
for v in variants:
    legacy=v=='L';flag=0 if legacy else int(v)
    core.CPU_FLAGS=('-O2','-ffp-contract=off','-std=c++11','-shared','-fPIC',f'-DC3_FAST={flag}')
    kw=dict(grid=g2_core.grid_from(c['grid'])) if c['grid'] else {}
    cls=g2_core.Core if c['grid'] else core.Core
    drivers[v]=cls(a,'cpu',build_dir=tmp/('b'+v),_test_legacy_physics=legacy,**kw)
    if v=='3':
        import ctypes,c3table
        T,O=c3table.build(drivers[v].lib,a,int(a['nm']));drivers[v]._c3=(T,O)
        drivers[v].lib.c3_set_table(T.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),O.ctypes.data_as(ctypes.POINTER(ctypes.c_longlong)))
times={v:[] for v in variants};ints={}
for rep in range(4):
    for v in (variants if rep%2==0 else variants[::-1]):
        t0=time.perf_counter();r=drivers[v].run(o,d,e,seed=c['seed'],start=0,fluorescence=True)
        dt=time.perf_counter()-t0
        if rep:times[v].append(dt)
        rr=r[0] if isinstance(r,tuple) else r
        ints[v]=rr.get('interactions') if isinstance(rr,dict) else None
for v in variants:
    print(v,'median %.3f s'%statistics.median(times[v]),'ratio_vs_L %.3f'%(statistics.median(times[v])/statistics.median(times['L'])) if 'L' in times else '',ints[v])
outs={}
for v in variants:
    r=drivers[v].run(o,d,e,seed=c['seed'],start=0,fluorescence=True);r=r[0] if isinstance(r,tuple) else r
    outs[v]={k:np.asarray(x) for k,x in r.items() if isinstance(x,(np.ndarray,int,float,np.generic))}
b=variants[0]
for v in variants[1:]:
    diff=[k for k in outs[b] if outs[b][k].tobytes()!=outs[v][k].tobytes()]
    print(v,'vs',b,'keys',len(outs[b]),'byte-different',diff)
for k in ('deposits','scatter_sum','escaped_spectrum'):
    print(k,[float(np.sum(outs[v][k])) for v in variants])
print('kerma sum',[float(outs[v]['kerma'].sum()) for v in variants])
