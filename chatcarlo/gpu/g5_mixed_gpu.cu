#include "g5_mixed.h"

#define MIXED_ARGS const acc_t *data,const long long *offsets,int me,int ng,int nm, \
    const float *lo,const float *hi,const long long *materials,int nb,int bg,const float *world,const float *det, \
    unsigned long long seed,unsigned long long start,int n,const float *origins,const float *directions, \
    const float *energies,int fluor,int record,acc_t *out,long long *ints,acc_t *agg,acc_t *trace,int capacity

#define MIXED_TALLY_ARGS const acc_t *table,const float *cfg,acc_t *kerma,acc_t *h10,acc_t *count, \
    acc_t *sum,acc_t *sum2,acc_t *box_count

#define MIXED_BATCH(tally) \
    int h=blockIdx.x*blockDim.x+threadIdx.x;if(h>=n)return; \
    G1Tables t={data,offsets,me,ng,nm};MixedGeometry g={lo,hi,materials,nb,bg,world,det}; \
    RngState rng;rng_init(&rng,seed,start+uint64_t(h));acc_t local[34];long long li[9]; \
    mixed_history(t,g,&rng,origins+3*h,directions+3*h,energies[h],fluor,local,li,trace,capacity,tally,agg,h,record?n*8:0); \
    if(record){for(int j=0;j<nm+2;++j)out[h*(nm+2)+j]=local[j];for(int j=0;j<9;++j)ints[h*9+j]=li[j];}

extern "C" __global__ void g1_histories_kernel(MIXED_ARGS) {
    MIXED_BATCH(nullptr)
}
extern "C" __global__ void g2_histories_kernel(MIXED_ARGS,MIXED_TALLY_ARGS) {
    MixedTally tally={table,cfg,nm,kerma,h10,count,sum,sum2,box_count};
    MIXED_BATCH(&tally)
}
#undef MIXED_BATCH

extern "C" __global__ void g5_physics_set_kernel(uint64_t *out) {
    if(blockIdx.x || threadIdx.x)return;
    out[0]=G5_SET_ID;out[1]=G5_SET_TAG;
}

extern "C" __global__ void mixed_history_probe(MIXED_ARGS,MIXED_TALLY_ARGS,const MixedTestFlight *test) {
    if(blockIdx.x || threadIdx.x)return;
    G1Tables t={data,offsets,me,ng,nm};MixedGeometry g={lo,hi,materials,nb,bg,world,det};
    MixedTally tally={table,cfg,nm,kerma,h10,count,sum,sum2,box_count};
    RngState rng;rng_init(&rng,seed,start);
    mixed_history<true>(t,g,&rng,origins,directions,energies[0],fluor,out,ints,trace,capacity,
                        cfg?&tally:nullptr,agg,0,8,test);
}

extern "C" __global__ void mixed_ray_probe(const float *lo,const float *hi,const long long *materials,
    int nb,int bg,const float *world,const float *det,const float *o,const float *d,acc_t *out,int capacity,
    const float *collision,const float *turn) {
    if(blockIdx.x || threadIdx.x)return;
    MixedGeometry g={lo,hi,materials,nb,bg,world,det};
    MixedRay ray={{o[0],o[1],o[2]},{d[0],d[1],d[2]}};
    MixedInterval w=mixed_box(ray,world,world+3);
    MixedHit hit=mixed_detector(ray,det);
    float at=0.f;
    bool first=true,collided=false;
    for(int i=0;i<capacity;++i){
        MixedBoundary b=mixed_boundary(ray,at,g,w);
        bool interact=collision && !collided && collision[0]<b.next;
        float end=interact?collision[0]:b.next;
        bool detected=hit.u>=0 && (first?at<=hit.t:at<hit.t) && hit.t<=end;
        out[0]=b.material;out[1]=at;out[2]=detected?hit.t:end;
        out[3]=detected?2:interact?3:b.world?1:0;out[4]=hit.u;out[5]=hit.v;
        if(detected)return;
        if(interact){
            if(!turn)return;
            for(int k=0;k<3;++k){ray.o[k]+=end*ray.d[k];ray.d[k]=turn[k];}
            at=0.f;first=true;collided=true;
            w=mixed_box(ray,world,world+3);hit=mixed_detector(ray,det);
        }else{
            if(b.world || !isfinite(b.next))return;
            at=end;first=false;
        }
        out+=6;
    }
}

extern "C" __global__ void mixed_table_probe(const acc_t *data,const long long *offsets,
    const acc_t *table,const float *cfg,int nm,int m,const float *energy,int n,acc_t *out) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
    G1Tables t={data,offsets,0,0,nm};int width=10+6*int(g1_photons(&t,m)[0]);
    float row[200];c3_probe_row(&t,m,energy[i],row);
    for(int j=0;j<width-2;++j)out[i*width+j]=row[j];
    MixedTally tally={table,cfg,nm,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr};
    out[i*width+width-2]=mixed_muen(tally,m,energy[i]);
    out[i*width+width-1]=mixed_h10(tally,energy[i]);
}

extern "C" __global__ void mixed_selection_probe(const acc_t *data,const long long *offsets,
    int m,const float *inputs,int n,int *out) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
    G1Tables t={data,offsets,0,0,0};
    const acc_t *pt=g1_photons(&t,m);
    const float *x=inputs+4*i;
    C3FixedUniform rng={x[3],0};
    C3Interval q=c3_interval(&t,m,x[0]);
    out[2*i]=c3_element(pt,x[0],int(x[1]),&q,&rng);
    out[2*i+1]=g5_shell(pt,int(x[2]),x[0],&rng);
}

extern "C" __global__ void mixed_shell_probe(const acc_t *data,const long long *offsets,
    int m,int el,const float *energy,int n,acc_t *out) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
    G1Tables t={data,offsets,0,0,0};
    const acc_t *p=g1_photons(&t,m),*d=g5_element(p,el),*edges=g5_field(p,el,5);
    float e=energy[i];
    for(int sh=0;sh<9;++sh){
        out[18*i+sh]=e>edges[sh];
        out[18*i+9+sh]=e>edges[sh]?g5_interp(e,g5_field(p,el,0),g5_field(p,el,4),int(d[2]),9,sh):0.;
    }
}

extern "C" __global__ void mixed_sum_probe(int n,acc_t *out) {
    if(blockIdx.x || threadIdx.x)return;
    MixedLocalSum local=0.;
    float reduced=0.f;
    for(int i=0;i<n;++i){
        acc_t value=i%2?1e-8:1.;
        local+=value;
        reduced+=float(value);
    }
    out[0]=local;
    out[1]=reduced;
}
