import sys,tempfile,numpy as np
from pathlib import Path
sys.path.insert(0,sys.argv[1])
from chatcarlo.gpu.bundle import create,load
from chatcarlo.scene import load_scene
R='/Users/oishifamily/Projects/viveMonte/'
for scene in [R+'docs/validation/gpu/water60_100M/scene_100M.yaml',sys.argv[1]+'/hz.yaml']:
    tmp=Path(tempfile.mkdtemp(dir=sys.argv[1]));create(load_scene(scene),None,tmp);a,_,_,st,_=load(tmp)
    d=a['data'];base=int(a['offsets'][20])
    for m,name in enumerate(st['material_names']):
        p0=base+int(d[base+m]);nz=int(d[p0]);els=[]
        for i in range(nz):
            h=d[p0+2+17*i:p0+2+17*(i+1)];n=int(h[2]);E=d[p0+int(h[4]):p0+int(h[4])+n]
            V=[d[p0+int(h[4+f]):p0+int(h[4+f])+n] for f in (1,2,3)];els.append((E,V))
        U=np.unique(np.concatenate([e for e,_ in els]));U=U[(U>=5)&(U<=150)];U=np.unique(np.r_[5.,U,150.])
        lU=np.log(U);h=np.diff(lU)
        for thr in (1e-7,1e-6):
            flag=np.zeros(len(h),bool)
            for c in range(3):
                S=[]
                for E,V in els:
                    with np.errstate(all='ignore'):
                        lv=np.interp(lU,np.log(E),np.log(np.where(V[c]>0,V[c],np.nan)))
                    S.append(np.diff(lv)/h)
                S=np.array(S);B=np.nanmax(S,0)-np.nanmin(S,0)
                flag|=~np.isfinite(B)|(B**2*h**2/32>thr)
            width=h[flag].sum()/h.sum()
            print(f'{name:11s} thr {thr:.0e} intervals {len(h)} flagged {flag.sum()} logwidth_frac {width:.2e}')
