"""Scratch: build per-material union-node total tables from the A4u element tables."""
import ctypes,numpy as np
P=ctypes.POINTER(ctypes.c_double)
def element_nodes(a,m):
    d=a['data'];base=int(a['offsets'][20]);p0=base+int(d[base+m])
    nz=int(d[p0]);nodes=[]
    for i in range(nz):
        h=d[p0+2+17*i:p0+2+17*(i+1)];n=int(h[2]);off=int(h[4])
        nodes.append(d[p0+off:p0+off+n])
    return np.unique(np.concatenate(nodes))
def build(L,a,nm,emin=1.0,emax=200.0,nb=4096):
    chunks=[];offs=[]
    for m in range(nm):
        E=element_nodes(a,m);E=E[(E>=emin)&(E<=emax)]
        out=np.zeros((len(E),6))
        L.c3_mu_probe(a['data'].ctypes.data_as(P),a['offsets'].ctypes.data_as(ctypes.POINTER(ctypes.c_longlong)),int(a['me']),int(a['ng']),int(a['nm']),m,E.ctypes.data_as(P),len(E),out.ctypes.data_as(P))
        V=out[:,3:]
        ok=np.isfinite(V).all(1)&(V>0).all(1)
        if not ok.all():
            last=np.argmin(ok) if not ok[0] else 0
            E,V=E[:last],V[:last]
        lE=np.log(E);lo,hi=lE[0],lE[-1];inv=nb/(hi-lo)
        starts=lo+np.arange(nb)/inv
        bk=np.searchsorted(lE,starts,side='right')-1;bk=np.clip(bk,0,len(E)-2)
        h=np.concatenate([[len(E),nb,lo,inv,hi],lE,np.log(V[:,0]),np.log(V[:,1]),np.log(V[:,2]),bk.astype(float)])
        offs.append(sum(len(c) for c in chunks));chunks.append(h)
    return np.ascontiguousarray(np.concatenate(chunks)),np.array(offs,dtype=np.int64)
