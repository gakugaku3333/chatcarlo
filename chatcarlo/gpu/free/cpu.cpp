#include <cmath>
using std::isfinite;
#include "driver.h"
#include "../t2_kernel.h"

extern "C" void free_init(double *data,const long long *meta,const double *constants,int nm) {
    for (int j=0;j<nm;++j) {
        P8gMaterial m=p8g_material(data,meta+136*j,constants);
        p8g_initialize(m);
    }
}

extern "C" void free_cpu(const double *data, const long long *meta, const double *constants,
    const double *solids,const double *rho,const double *source,int nobjects,int background,
    const double *edges,const double *cum,int nspec,int method,uint64_t seed,uint64_t start,int n,int maxsteps,
    const double *injected,const double *grid,double *voxels,int nvox,int individual,
    double *outside,double *result,long long *counts,double *records,double *depth) {
    FreeInputs g=free_inputs(solids,rho,source,nobjects,background,edges,cum,nspec,method,depth!=0);
    for (int j=0;j<n;++j) {
        P5State a;
        if (injected) for (int k=0;k<23;++k) a.a[k]=injected[j*23+k];
        FreeTrace trace={records?records+j*free_trace_capacity*free_trace_width:0,0};
        FreeScore score={reinterpret_cast<const FreeGrid*>(grid),voxels+j*individual*nvox,outside+j};
        free_run(data,meta,constants,&g,seed,start+j,maxsteps,injected?&a:0,score,&trace,
                 result+j*7,counts+j*5,depth?depth+j*(P8G_COARSE_CAP+P8G_FINE_CAP):0);
    }
}

extern "C" void free_slab_cpu(const double *data,const long long *meta,const double *constants,
    const P8gGeometry *g,const P6Geometry *fg,uint64_t seed,uint64_t start,int n,int maxsteps,
    double *field,double *ledger,double *result,long long *counts,double *records,double *depth) {
    for (int j=0;j<n;++j) {
        P8g2State q;
        FreeTrace trace={records?records+j*free_trace_capacity*free_trace_width:0,0};
#if FREE_OBSERVE
        q.trace=&trace;
#endif
        p8g2_slot_init(&q,g);
        p8g2_begin(&q,data,meta,constants,g,seed,start+j,0,0,fg,5.,5.,100.,field,ledger,0);
        while (q.phase!=P8G2_D) p8g2_advance(&q,data,meta,constants,g,0,maxsteps,0);
        int f=g->nb+g->nc+g->nf;
        for (int k=0;k<6;++k) result[j*7+k]=q.record.d[f+k];
        result[j*7+6]=q.source_energy-q.dep-q.escaped-result[j*7+3]-q.rest;
        counts[j*5]=q.rng.calls;counts[j*5+1]=trace.used;counts[j*5+2]=q.failed;
        if (depth) for (int k=0;k<g->nc+g->nf;++k) depth[j*(g->nc+g->nf)+k]=q.record.d[g->nb+k];
    }
}

extern "C" void free_geometry(const double *solids,const double *rho,int nobjects,int background,
                               const double *rays,int n,double physical,int method,double *rows) {
    FreeScene scene=free_inputs(solids,rho,0,nobjects,background,0,0,0,method,false).scene;
    for (int j=0;j<n;++j) {
        const double *p=rays+6*j,*u=p+3;
        int object=free_locate(scene,p);
        FreeHit hit=free_step_boundary(scene,p,u,physical,method);
        double *r=rows+7*j;
        r[0]=object;r[1]=free_material(scene,object);r[2]=free_safety(scene,p);
        r[3]=hit.distance;r[4]=hit.next;r[5]=free_material(scene,hit.next);r[6]=hit.surface;
    }
}

extern "C" int free_destination_cpu(const double *solids,const double *rho,int nobjects,int background,
                                    const double *p,const double *u,const double *incoming,int old) {
    FreeScene scene=free_inputs(solids,rho,0,nobjects,background,0,0,0,1,false).scene;
    return free_destination(scene,p,u,incoming,old);
}

extern "C" void free_transition_cpu(const double *data,const long long *meta,const double *constants,
    const double *solids,const double *rho,int nobjects,int background,double *a,uint64_t seed,double *result) {
    FreeScene scene=free_inputs(solids,rho,0,nobjects,background,0,0,0,1,false).scene;
    FreeHit hit=free_boundary(scene,a,a+3);
    int old=free_locate(scene,a);
    a[16]=old;
    for (int k=0;k<3;++k) a[k]+=hit.distance*a[k+3];
    P8gMaterial m=p8g_material(data,meta+free_material(scene,old)*136,constants);
    double ev=p5_max(.01,a[7]),total,G1,info[5];
    p8g_table_rates(ev,m,&total,&G1);
    RngState a_rng,b_rng;rng_init(&a_rng,seed,0);rng_init(&b_rng,seed,0);
    P5State reference;
    for (int k=0;k<23;++k) reference.a[k]=a[k];
    p8g_material_boundary(reference.a,old,hit.next,m,total,G1,p5_rule(ev),&b_rng,info);
    free_transition(scene,hit,a,old,m,total,G1,p5_rule(ev),&a_rng,info);
    result[0]=a_rng.calls;result[1]=b_rng.calls;result[2]=info[0];
    for (int k=0;k<3;++k) result[k+3]=reference.a[k+3];
}

extern "C" void free_score_cpu(const double *grid,const double *records,int n,double *voxels,double *outside) {
    FreeScore score={reinterpret_cast<const FreeGrid*>(grid),voxels,outside};
    for (int j=0;j<n;++j) free_score_record(score,records+8*j);
}
