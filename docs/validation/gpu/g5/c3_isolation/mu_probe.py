import sys,ctypes,json,tempfile,numpy as np
from pathlib import Path
sys.path.insert(0,sys.argv[1])
from chatcarlo.gpu import core
from chatcarlo.gpu.bundle import create,load
from chatcarlo.scene import load_scene
R='/Users/oishifamily/Projects/viveMonte/'
for case,scene in [('hz','/private/tmp/claude-501/s/906377995671/scratchpad/c3f/hz.yaml')]:
    tmp=Path(tempfile.mkdtemp(dir=sys.argv[1]));create(load_scene(scene if scene.startswith('/') else R+scene),None,tmp);a,src,spec,settings,_=load(tmp)
    drv=core.Core(a,'cpu',build_dir=tmp/'b');lib=drv.lib if hasattr(drv,'lib') else None
    so=next((tmp/'b').glob('*.so'));L=ctypes.CDLL(str(so));P=ctypes.POINTER(ctypes.c_double)
    es=np.geomspace(5,150,400000);out=np.zeros((len(es),6))
    for m,name in enumerate(settings['material_names']):
        L.c3_mu_probe(a['data'].ctypes.data_as(P),a['offsets'].ctypes.data_as(ctypes.POINTER(ctypes.c_longlong)),int(a['me']),int(a['ng']),int(a['nm']),m,es.ctypes.data_as(P),len(es),out.ctypes.data_as(P))
        rel=out[:,:3]/out[:,3:]-1;tot=out[:,:3].sum(1)/out[:,3:].sum(1)-1
        print(case,name,'max|rel| photo %.2e compt %.2e rayl %.2e total %.2e'%(*np.nanmax(abs(rel),0),np.nanmax(abs(tot))),'at E=%.2f'%es[np.nanargmax(abs(tot))])
        bad=abs(tot)>1e-4
        if bad.any():
            idx=np.where(bad)[0];print('   >1e-4 at',len(idx),'pts; E ranges:',[(round(es[i],4)) for i in idx[[0,-1]]],'sample',[(round(es[i],5),round(tot[i],4)) for i in idx[:: max(1,len(idx)//6)]])
