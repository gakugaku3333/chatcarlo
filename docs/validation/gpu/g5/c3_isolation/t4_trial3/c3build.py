"""Trial: per-material union-node total tables with curvature fallback flags."""
import ctypes,numpy as np
P=ctypes.POINTER(ctypes.c_double);PL=ctypes.POINTER(ctypes.c_longlong)
def elements(a,m):
    d=a['data'];base=int(a['offsets'][20]);p0=base+int(d[base+m]);out=[]
    for i in range(int(d[p0])):
        h=d[p0+2+17*i:p0+2+17*(i+1)];n=int(h[2])
        out.append((d[p0+int(h[4]):p0+int(h[4])+n],[d[p0+int(h[4+f]):p0+int(h[4+f])+n] for f in (1,2,3)],float(h[1])))
    return out
def build(L,a,emin=5.,emax=150.,nb=4096,thr=1e-6):
    nm=int(a['nm']);mats=[];stats=[]
    for m in range(nm):
        els=elements(a,m)
        U=np.unique(np.r_[emin,np.concatenate([x[0] for x in els]),emax]);U=U[(U>=emin)&(U<=emax)]
        lU=np.log(U);h=np.diff(lU)
        V=np.zeros((len(U),3));L.c3_total_probe(a['data'].ctypes.data_as(P),a['offsets'].ctypes.data_as(PL),int(a['me']),int(a['ng']),int(a['nm']),m,U.ctypes.data_as(P),len(U),V.ctypes.data_as(P))
        flag=np.zeros(len(h),bool)
        for c in range(3):
            S=[]
            for E,vals,_w in els:
                v=vals[c]
                with np.errstate(all='ignore'):lv=np.interp(lU,np.log(E),np.log(np.where(v>0,v,np.nan)))
                S.append(np.diff(lv)/h)
            S=np.array(S)
            with np.errstate(all='ignore'):B=np.nanmax(S,0)-np.nanmin(S,0)
            flag|=~np.isfinite(S).all(0)|(B**2*h**2/32>thr)
        bad=~(np.isfinite(V).all(1)&(V>0).all(1))
        flag|=bad[:-1]|bad[1:]
        with np.errstate(all='ignore'):lV=np.where(bad[:,None],0.,np.log(np.where(V>0,V,1.)))
        lo,hi=lU[0],lU[-1];inv=nb/(hi-lo)
        bk=np.clip(np.searchsorted(lU,lo+np.arange(nb)/inv,side='right')-1,0,len(U)-2)
        ev=[]
        for c in range(3):
            for E,vals,w in els:
                v=vals[c]
                with np.errstate(all='ignore'):lv=np.interp(lU,np.log(E),np.log(np.where(v>0,v,np.nan)))+np.log(w)
                bad_e=~np.isfinite(lv);flag|=bad_e[:-1]|bad_e[1:];ev.append(np.where(bad_e,0.,lv))
        mats.append(np.concatenate([[len(U),nb,lo,inv,hi],lU,lV[:,0],lV[:,1],lV[:,2],bk.astype(float),flag.astype(float),*ev]))
        stats.append(dict(material=m,nodes=len(U),flagged=int(flag.sum()),flag_logwidth=float(h[flag].sum()/h.sum())))
    offs=np.cumsum([nm]+[len(x) for x in mats[:-1]]).astype(float)
    return np.concatenate([offs]+mats),stats
def augment(a,table):
    b=dict(a);b['offsets']=np.r_[a['offsets'],len(a['data'])].astype(a['offsets'].dtype);b['data']=np.ascontiguousarray(np.r_[a['data'],table]);return b
