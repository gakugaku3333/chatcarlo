import sys,ctypes,numpy as np,tempfile
from pathlib import Path
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here))
from chatcarlo.gpu import core
A={k:v for k,v in np.load(here/'payload/arrays_c3.npz').items()}
core.CPU_FLAGS=('-O2','-ffp-contract=off','-std=c++11','-shared','-fPIC','-DC3_FAST=4')
tmp=Path(tempfile.mkdtemp(dir=here));drv=core.Core(A,'cpu',build_dir=tmp);L=drv.lib
P=ctypes.POINTER(ctypes.c_double)
for m in range(int(A['nm'])):
    T=A['data'][int(A['offsets'][21]):];h0=int(T[m]);n=int(T[h0]);lE=T[h0+5:h0+5+n]
    es=np.r_[np.geomspace(5,150,200000),np.exp((lE[:-1,None]+np.diff(lE)[:,None]*np.array([.25,.5,.75])).ravel())]
    base=int(A['offsets'][20]);nz=int(A['data'][base+int(A['data'][base+m])])
    out=np.zeros((len(es),3,nz,2));L.c3_weight_probe(A['data'].ctypes.data_as(P),A['offsets'].ctypes.data_as(ctypes.POINTER(ctypes.c_longlong)),int(A['me']),int(A['ng']),int(A['nm']),m,es.ctypes.data_as(P),len(es),out.ctypes.data_as(P))
    used=out[...,0]>=0
    # selection probabilities
    pt=out[...,0]/out[...,0].sum(2,keepdims=True);pr=out[...,1]/out[...,1].sum(2,keepdims=True)
    print(m,'nz',nz,'max|rel w|',np.nanmax(np.abs(out[...,0][used]/out[...,1][used]-1)),'max|dP|',np.nanmax(np.abs(pt-pr)))
