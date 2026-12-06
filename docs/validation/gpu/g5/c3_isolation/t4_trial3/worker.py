"""C3 trial timing worker. Usage: worker.py ROOT DEVICE N_LIST ROUNDS. Writes results.json.pending -> results.json, then done.json."""
import sys,json,time,statistics,traceback,os,numpy as np
from pathlib import Path
root=Path(sys.argv[1]);device=sys.argv[2];sizes=[int(x) for x in sys.argv[3].split(',')];rounds=int(sys.argv[4])
sys.path.insert(0,str(root));out=Path(os.environ.get('C3_OUT',str(root)));out.mkdir(parents=True,exist_ok=True)
from chatcarlo.gpu import core,g2_core
pay=root/'payload';cfg=json.loads((pay/'config.json').read_text());c=cfg['c']
A={k:v for k,v in np.load(pay/'arrays.npz').items()};AC={k:v for k,v in np.load(pay/'arrays_c3.npz').items()}
src=np.load(pay/'source.npz');o,d,e=src['o'],src['d'],src['e']
ALL={'old':dict(legacy=True,defs=()),'prod':dict(defs=()),'c3':dict(defs=('-DC3_FAST=3',),arrays='c3'),
     'exp1':dict(defs=('-DC3_EXP=1',)),'exp2':dict(defs=('-DC3_EXP=2',)),
     'c3x2':dict(defs=('-DC3_FAST=3','-DC3_EXP=2'),arrays='c3'),
     'stk4':dict(defs=(),stack=4),'hit1':dict(defs=('-DC3_HITCAP=1',)),
     'lowmem':dict(defs=('-DC3_HITCAP=1',),stack=4),
     'c4':dict(defs=('-DC3_FAST=4',),arrays='c3'),
     'all':dict(defs=('-DC3_FAST=3','-DC3_EXP=2','-DC3_HITCAP=1'),arrays='c3',stack=4)}
pick=os.environ.get('C3_VARIANTS');variants={k:ALL[k] for k in (pick.split(',') if pick else ALL)}
res=dict(device=device,sizes=sizes,rounds=rounds,started=time.time(),compile={},resources={},rows=[],checks={})
def save():
    p=out/'results.json.pending';p.write_text(json.dumps(res,indent=1));p.replace(out/'results.json')
cp=None
if device=='cuda':
    import cupy as cp
    sys.path.insert(0,str(root/'g5'));import a0_speed
objs={}
for name,v in variants.items():
    t0=time.perf_counter()
    try:
        if device=='cuda':core.CUDA_OPTIONS=('-DP5_GPU','-DP5_RNG_PHILOX','--fmad=false',*v['defs'])
        else:core.CPU_FLAGS=('-O2','-ffp-contract=off','-std=c++11','-shared','-fPIC',*v['defs'])
        arr=AC if v.get('arrays')=='c3' else A
        obj=g2_core.Core(arr,device,grid=g2_core.grid_from(c['grid']),build_dir=out/('build_'+name),_test_legacy_physics=v.get('legacy',False),**({'_test_stack_capacity':v['stack']} if 'stack' in v else {}))
        if device=='cuda':
            res['resources'][name]=a0_speed.resources(cp,obj.native,c)
            timer=a0_speed.EventDelegate(obj.native,cp);obj.native=timer;obj._timer=timer
        objs[name]=obj;res['compile'][name]=dict(status='ok',s=time.perf_counter()-t0)
    except Exception:
        res['compile'][name]=dict(status='fail',error=traceback.format_exc()[-3000:])
    save()
def one(name,n):
    obj=objs[name];t0=time.perf_counter()
    r=obj.run(o[:n],d[:n],e[:n],seed=c['seed'],start=0,fluorescence=True)
    wall=time.perf_counter()-t0;r=r[0] if isinstance(r,tuple) else r
    k=obj._timer.seconds[-1] if device=='cuda' else wall
    return k,wall,r
names=[n for n in variants if n in objs]
for n in sizes:
    for rep in range(-1,rounds):
        order=names if rep%2==0 else names[::-1]
        for name in order:
            k,wall,r=one(name,n)
            res['rows'].append(dict(variant=name,n=n,repeat=rep,kernel_s=k,wall_s=wall))
            if rep==-1:res['checks'][f'{name}:{n}']={kk:float(np.sum(np.asarray(vv))) for kk,vv in r.items() if isinstance(vv,np.ndarray)}
        save()
summary={}
for n in (sizes if rounds>0 else []):
    med={nm:statistics.median(x['kernel_s'] for x in res['rows'] if x['variant']==nm and x['n']==n and x['repeat']>=0) for nm in names}
    summary[n]=dict(median_s=med,ratio_vs_old={nm:med[nm]/med['old'] for nm in med} if 'old' in med else {})
res['summary']=summary;res['finished']=time.time();save()
(out/'done.json').write_text(json.dumps(dict(status='complete')))
