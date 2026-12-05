import sys,ctypes,tempfile,numpy as np
from pathlib import Path
sys.path.insert(0,sys.argv[1]);sys.path.insert(0,'.')
from chatcarlo.gpu import core
from chatcarlo.gpu.bundle import create,load
from chatcarlo.scene import load_scene
import c3table
P=ctypes.POINTER(ctypes.c_double)
tmp=Path(tempfile.mkdtemp(dir=sys.argv[1]));create(load_scene(sys.argv[2]),None,tmp);a,src,spec,settings,_=load(tmp)
core.CPU_FLAGS=('-O2','-ffp-contract=off','-std=c++11','-shared','-fPIC','-DC3_FAST=3')
drv=core.Core(a,'cpu',build_dir=tmp/'b');L=ctypes.CDLL(str(next((tmp/'b').glob('*.so'))))
T,O=c3table.build(L,a,int(a['nm']));L.c3_set_table(T.ctypes.data_as(P),O.ctypes.data_as(ctypes.POINTER(ctypes.c_longlong)))
es=np.geomspace(5,150,400000)
for m,name in enumerate(settings['material_names']):
    ref=np.zeros((len(es),6));L.c3_mu_probe(a['data'].ctypes.data_as(P),a['offsets'].ctypes.data_as(ctypes.POINTER(ctypes.c_longlong)),int(a['me']),int(a['ng']),int(a['nm']),m,es.ctypes.data_as(P),len(es),ref.ctypes.data_as(P))
    got=np.zeros((len(es),3));L.c3_tab_probe(m,es.ctypes.data_as(P),len(es),got.ctypes.data_as(P))
    rel=got/ref[:,3:]-1;tot=got.sum(1)/ref[:,3:].sum(1)-1;n=int(T[O[m]])
    i=np.argmax(abs(tot))
    print(f'{name:12s} nodes {n:5d} max|rel| photo {abs(rel[:,0]).max():.1e} compt {abs(rel[:,1]).max():.1e} rayl {abs(rel[:,2]).max():.1e} total {abs(tot).max():.1e} at E={es[i]:.3f}  |tot|>1e-4: {(abs(tot)>1e-4).sum()} pts')
