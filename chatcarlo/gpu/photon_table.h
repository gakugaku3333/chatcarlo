// C3 (2026-12-06): diagnostic per-material tables for totals and element selection.
// Kept out of photon_physics.h so its pinned per-function hashes (a4u_d2_fixed.json,
// shared with the therapy bundles) stay unchanged. The _el bodies repeat the sampling
// parts of g5_local_compton/g5_rayleigh; c3_selection_row checks they agree with the
// originals for the same element and random state, so a drift fails the C3 tests.
#if defined(G5_PHOTON_LOCAL) && !defined(G5_PHOTON_TABLE_C3_H)
#define G5_PHOTON_TABLE_C3_H
P5_FN void g5_local_compton_el(const double *pt,int el,double e,RngState *rng,double *sample){
    double alpha=e/511.,emin=1/(1+2*alpha),ep,co;
    for(;;){ep=emin+rng_uniform(rng)*(1-emin);co=1-(1/ep-1)/alpha;
        if(rng_uniform(rng)*(1/emin+emin)>1/ep+ep-(1-co*co))continue;
        if(rng_uniform(rng)<=g5_bound(pt,el,e,co))break;}
    sample[0]=ep;sample[1]=co;
}
P5_FN double g5_rayleigh_el(const double *p,int el,double e,RngState *rng){
    double xmax=(e/12.3984193)*(e/12.3984193);
    const double *x=g5_field(p,el,11),*a=g5_field(p,el,12);
    double cut=g5_interp(xmax,x,a,2000);
    for(;;){double v=g5_interp(rng_uniform(rng)*cut,a,x,2000),mu=1-2*v/xmax;
        if(rng_uniform(rng)<=(1+mu*mu)/2)return mu;}
}
// One lookup per flight step, shared by the total and the interaction.
struct C3Interval {const double *values;int n,k;double u;};
P5_FN C3Interval c3_interval(const G1Tables *t,int m,double energy){
    C3Interval result={0,0,-1,0.};
    if(!(energy>=5. && energy<=150.))return result;
    const double *base=t->data+t->offsets[21];
    const double *p=base+int(base[m]);int n=int(p[0]),bins=int(p[1]);
    const double *logs=p+4,*nodes=logs+n,*index=nodes+n,*flags=index+bins;
    double le=log(energy);
    int bin=int((le-p[2])*p[3]);if(bin<0)bin=0;if(bin>=bins)bin=bins-1;
    int k=int(index[bin]);
    while(k>0 && logs[k]>le)--k;
    while(k<n-2 && logs[k+1]<=le)++k;
    // Raw nodes disambiguate adjacent energies with the same rounded logarithm.
    while(k>0 && energy<nodes[k])--k;
    while(k<n-2 && energy>=nodes[k+1])++k;
    if(flags[k])return result;
    // Match g5_interp's log ratio even just outside a lead edge bracket,
    // where subtracting two rounded logs can exceed R1's weight tolerance.
    const double *inverse_width=flags+n-1;
    double u=log(energy/nodes[k])*inverse_width[k];
    if(!(u>=0. && u<=1.))return result;
    result.values=inverse_width+n-1;result.n=n;result.k=k;result.u=u;return result;
}
P5_FN double c3_value(const C3Interval *q,int column){
    const double *v=q->values+column*q->n+q->k;
    return exp(v[0]+q->u*(v[1]-v[0]));
}
P5_FN double c3_weight(const C3Interval *q,int ne,int channel,int element){
    return c3_value(q,3+channel*ne+element);
}
P5_FN void c3_totals(const double *pt,double energy,const C3Interval *q,double *out){
    for(int c=0;c<3;++c)out[c]=q->k<0?g5_total(pt,energy,c):c3_value(q,c);
}
template<class Stream>
P5_FN int c3_select(const C3Interval *q,int ne,int channel,Stream *rng){
    double w[32],sum=0.;
    for(int i=0;i<ne;++i){w[i]=c3_weight(q,ne,channel,i);sum+=w[i];}
    double r=rng_uniform(rng)*sum;
    for(int i=0;i<ne;++i){r-=w[i];if(r<=0.)return i;}
    return ne-1;
}
P5_FN int c3_element(const double *pt,double energy,int field,const C3Interval *q,RngState *rng){
    if(q->k<0)return g5_choose_element(pt,energy,field,rng);
    return c3_select(q,int(pt[0]),field-1,rng);
}

// Probes share the exact evaluation and selection used by transport.
P5_FN void c3_reference_row(const double *pt,double e,double *out){
    int ne=int(pt[0]);
    for(int c=0;c<3;++c){
        out[c]=g5_total(pt,e,c);
        for(int i=0;i<ne;++i)out[3+c*ne+i]=g5_element(pt,i)[1]*g5_value(pt,i,c+1,e);
    }
}
P5_FN void c3_probe_row(const G1Tables *t,int m,double e,double *out){
    const double *pt=g1_photons(t,m);int ne=int(pt[0]),width=3+3*ne;
    c3_reference_row(pt,e,out);
    const C3Interval q=c3_interval(t,m,e);
    c3_totals(pt,e,&q,out+width);
    for(int c=0;c<3;++c)for(int i=0;i<ne;++i){
        int column=3+c*ne+i;
        out[width+column]=q.k<0?out[column]:c3_weight(&q,ne,c,i);
    }
    out[2*width]=q.k;out[2*width+1]=q.u;
}
struct C3FixedUniform {double value;int calls;};
P5_FN double rng_uniform(C3FixedUniform *s){++s->calls;return s->value;}
P5_FN void c3_selection_row(const G1Tables *t,int m,const double *x,double *out){
    const double *p=g1_photons(t,m);
    double e=x[0];int c=int(x[1]),ne=int(p[0]);
    C3Interval q=c3_interval(t,m,e);
    RngState old_rng,table_rng;rng_init(&old_rng,uint64_t(x[2]),0);table_rng=old_rng;
    out[0]=g5_choose_element(p,e,c+1,&old_rng);
    out[1]=c3_element(p,e,c+1,&q,&table_rng);
    out[2]=old_rng.calls;out[3]=table_rng.calls;out[4]=q.k;
    out[5]=out[6]=out[7]=out[8]=out[9]=out[10]=0.;
    if(c==1){
        g5_local_compton_el(p,int(out[0]),e,&old_rng,out+5);
        rng_init(&table_rng,uint64_t(x[2]),0);g5_local_compton(p,e,&table_rng,out+7);
    }else if(c==2){
        out[5]=g5_rayleigh_el(p,int(out[0]),e,&old_rng);
        rng_init(&table_rng,uint64_t(x[2]),0);out[7]=g5_rayleigh(p,e,&table_rng);
    }
    out[9]=old_rng.calls;out[10]=table_rng.calls;
    C3FixedUniform fixed={x[3],0};
    out[11]=q.k<0?-1:c3_select(&q,ne,c,&fixed);out[12]=fixed.calls;
    double sum=0.;for(int i=0;i<ne;++i)sum+=g5_element(p,i)[1]*g5_value(p,i,c+1,e);
    double r=x[3]*sum;out[13]=ne-1;
    for(int i=0;i<ne;++i){r-=g5_element(p,i)[1]*g5_value(p,i,c+1,e);if(r<=0.){out[13]=i;break;}}
}
#endif
