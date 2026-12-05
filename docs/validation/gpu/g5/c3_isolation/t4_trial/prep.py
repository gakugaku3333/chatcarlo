"""Mac side: build g2b bundle arrays, C3 table (sealed), source photons; check table accuracy on CPU."""
import sys,json,ctypes,tempfile,hashlib,numpy as np
from pathlib import Path
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here))
from chatcarlo.gpu import core
from chatcarlo.gpu.bundle import create,load
from chatcarlo.scene import load_scene
from chatcarlo.source import sample_source_photons
import c3build
R='/Users/oishifamily/Projects/viveMonte/'
c=next(x for x in json.load(open(R+'docs/validation/gpu/g5/a1_speed_configs.json'))['configurations'] if x['id']=='g2b')
out=here/'payload';out.mkdir(exist_ok=True)
tmp=Path(tempfile.mkdtemp(dir=here));sc=load_scene(R+c['scene']);create(sc,None,tmp,g2_tally=True);a,src,spec,settings,_=load(tmp)
core.CPU_FLAGS=('-O2','-ffp-contract=off','-std=c++11','-shared','-fPIC','-DC3_FAST=3')
drv=core.Core(a,'cpu',build_dir=tmp/'b');L=drv.lib
T,stats=c3build.build(L,a);aa=c3build.augment(a,T)
print('table',len(T),stats)
# accuracy: 400k log points + quarter points of every interval, vs unchanged g5_total
P=ctypes.POINTER(ctypes.c_double);PL=ctypes.POINTER(ctypes.c_longlong)
acc=[]
for m in range(int(a['nm'])):
    h0=int(T[m]);n=int(T[h0]);lE=T[h0+5:h0+5+n]
    q=np.exp((lE[:-1,None]+np.diff(lE)[:,None]*np.array([.25,.5,.75])).ravel())
    es=np.r_[np.geomspace(5,150,400000),q,np.exp(lE)]
    ref=np.zeros((len(es),3));got=np.zeros((len(es),3))
    L.c3_total_probe(a['data'].ctypes.data_as(P),a['offsets'].ctypes.data_as(PL),int(a['me']),int(a['ng']),int(a['nm']),m,es.ctypes.data_as(P),len(es),ref.ctypes.data_as(P))
    L.c3_table_probe(aa['data'].ctypes.data_as(P),aa['offsets'].ctypes.data_as(PL),int(a['me']),int(a['ng']),int(a['nm']),m,es.ctypes.data_as(P),len(es),got.ctypes.data_as(P))
    used=got[:,0]>=0;rel=np.abs(got[used]/ref[used]-1).max()
    acc.append(dict(material=settings['material_names'][m],points=len(es),table_used=int(used.sum()),max_rel=float(rel)))
print(acc)
assert all(x['max_rel']<=1e-6 for x in acc)
rng=np.random.default_rng(c['source_seed']);o,d,e=sample_source_photons(sc.raw['source'],500000,rng)
np.savez(out/'arrays.npz',**{k:np.asarray(v) for k,v in a.items()})
np.savez(out/'arrays_c3.npz',**{k:np.asarray(v) for k,v in aa.items()})
np.savez(out/'source.npz',o=o,d=d,e=e)
(out/'config.json').write_text(json.dumps(dict(c=c,table_stats=stats,accuracy=acc),indent=1))
for f in sorted(out.iterdir()):print(f.name,f.stat().st_size,hashlib.sha256(f.read_bytes()).hexdigest()[:16])
