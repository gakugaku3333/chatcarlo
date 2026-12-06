// Trial only: face snapping instead of a fixed push along the direction.
// g1_boundary_snap returns: [0] distance, [1] world exit, [2] crossed face id (6*box+face, -1 world),
// [3] axis of the crossed face, [4] plane coordinate. The face just crossed is skipped in the next search,
// and the distance filter (>1e-6) is replaced by >0.
P5_FN void g1_box_faces(double ox,double oy,double oz,double dx,double dy,double dz,double hx,double hy,double hz,double *out) {
    double o[3]={ox,oy,oz},d[3]={dx,dy,dz},h[3]={hx,hy,hz};
    double enter=-INFINITY,exit=INFINITY;bool miss=false;int fe=-1,fx=-1;
    for(int j=0;j<3;++j){
        if(fabs(d[j])<1e-12){if(o[j]< -h[j] || o[j]>h[j])miss=true;}
        else {double a=(-h[j]-o[j])/d[j],b=(h[j]-o[j])/d[j];
            double mn=a<b?a:b,mx=a<b?b:a;int fmn=a<b?2*j:2*j+1,fmx=a<b?2*j+1:2*j;
            if(mn>enter){enter=mn;fe=fmn;}if(mx<exit){exit=mx;fx=fmx;}}
    }
    out[0]=enter;out[1]=exit;out[2]=!miss && enter<=exit;out[3]=fe;out[4]=fx;
}
P5_FN void g1_boundary_snap(double x,double y,double z,double dx,double dy,double dz,const G1Geometry *g,int skip,double *out) {
    double obj=INFINITY,v[5];int face=-1;
    for(int b=0;b<g->nb;++b){const double *c=g->centers+3*b,*h=g->halves+3*b;
        g1_box_faces(x-c[0],y-c[1],z-c[2],dx,dy,dz,h[0],h[1],h[2],v);
        if(v[2])for(int s=0;s<2;++s){int f=6*b+int(v[3+s]);if(v[s]>0. && v[s]<obj && f!=skip){obj=v[s];face=f;}}
    }
    const double *w=g->world;g1_box_faces(x-w[0],y-w[1],z-w[2],dx,dy,dz,w[3],w[4],w[5],v);
    double exit=v[2]?v[1]:INFINITY;bool world=exit<=obj;
    out[0]=world?exit:obj;out[1]=world;out[2]=world?-1:face;
    int f=world?int(v[4]):face>=0?face%6:-1;int axis=f>=0?f/2:-1;out[3]=axis;out[4]=0.;
    if(axis>=0){const double *c=world?w:g->centers+3*(face/6),*h=world?w+3:g->halves+3*(face/6);
        out[4]=c[axis]+((f&1)?h[axis]:-h[axis]);}
}
P5_FN void g1_snap(double *x,double *y,double *z,double dx,double dy,double dz,const double *b,const G1Geometry *g) {
    int axis=int(b[3]);if(axis<0)return;
    double *p=axis==0?x:axis==1?y:z;double d=axis==0?dx:axis==1?dy:dz;
    // Material tests use |x-c|<=h, so the push must survive rounding at the world's largest coordinate.
    double plane=b[4],scale=fabs(g->world[axis])+g->world[3+axis];
    *p=plane+(d>0.?1.:-1.)*G1_SNAP_ULPS*scale*G1_EPS;
}
