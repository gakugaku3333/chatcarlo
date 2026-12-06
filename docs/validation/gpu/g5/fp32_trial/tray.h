// Trial only: track the ray parameter t from a fixed origin O and direction D (fixed until the
// direction changes). One pass over all boxes, no arrays (plan B1-B3):
//   material at t = the last box with te <= t < tx (te < tx; zero-length intervals never count),
//   t_next = the smallest box end beyond t, or the world exit. Boundaries assign t = t_next exactly.
// out: [0] distance to next boundary, [1] world exit, [2] material of [t, t_next], [3] t_next.
P5_FN void g1_ray(double ox,double oy,double oz,double dx,double dy,double dz,double t,const G1Geometry *g,double *out) {
    double v[3],tn=INFINITY;int mat=g->bg;
    for(int b=0;b<g->nb;++b){const double *c=g->centers+3*b,*h=g->halves+3*b;
        g1_box(ox-c[0],oy-c[1],oz-c[2],dx,dy,dz,h[0],h[1],h[2],v);
        if(!v[2] || !(v[0]<v[1]))continue;
        if(v[0]<=t && t<v[1])mat=int(g->materials[b]);
        if(v[0]>t && v[0]<tn)tn=v[0];if(v[1]>t && v[1]<tn)tn=v[1];
    }
    const double *w=g->world;g1_box(ox-w[0],oy-w[1],oz-w[2],dx,dy,dz,w[3],w[4],w[5],v);
    // Same as the double code: a ray that misses the world keeps flying as background (tw=inf).
    double tw=v[2]?v[1]:INFINITY;bool world=tw<=tn;if(world)tn=tw;
    out[0]=tn-t;out[1]=world;out[2]=mat;out[3]=tn;
}
#ifdef G1_O64
// Origin in double: the face offsets (face - O) are formed in double and only then rounded, so a
// point 1e-6 cm from a face keeps its side even far from the box centre (Codex review 5).
P5_FN void g1_box_o(acc_t ox,acc_t oy,acc_t oz,double dx,double dy,double dz,const double *c,const double *h,double *out) {
    acc_t o[3]={ox-acc_t(c[0]),oy-acc_t(c[1]),oz-acc_t(c[2])};double d[3]={dx,dy,dz};
    double enter=-INFINITY,exit=INFINITY;bool miss=false;
    for(int j=0;j<3;++j){
        if(fabs(d[j])<1e-12){if(o[j]< -acc_t(h[j]) || o[j]>acc_t(h[j]))miss=true;}
        else {double a=double(-acc_t(h[j])-o[j])/d[j],b=double(acc_t(h[j])-o[j])/d[j];
            double mn=a<b?a:b,mx=a>b?a:b;enter=enter>mn?enter:mn;exit=exit<mx?exit:mx;}
    }
    out[0]=enter;out[1]=exit;out[2]=!miss && enter<=exit;
}
P5_FN void g1_ray_o(acc_t ox,acc_t oy,acc_t oz,double dx,double dy,double dz,double t,const G1Geometry *g,double *out) {
    double v[3],tn=INFINITY;int mat=g->bg;
    for(int b=0;b<g->nb;++b){
        g1_box_o(ox,oy,oz,dx,dy,dz,g->centers+3*b,g->halves+3*b,v);
        if(!v[2] || !(v[0]<v[1]))continue;
        if(v[0]<=t && t<v[1])mat=int(g->materials[b]);
        if(v[0]>t && v[0]<tn)tn=v[0];if(v[1]>t && v[1]<tn)tn=v[1];
    }
    g1_box_o(ox,oy,oz,dx,dy,dz,g->world,g->world+3,v);
    double tw=v[2]?v[1]:INFINITY;bool world=tw<=tn;if(world)tn=tw;
    out[0]=tn-t;out[1]=world;out[2]=mat;out[3]=tn;
}
#endif
