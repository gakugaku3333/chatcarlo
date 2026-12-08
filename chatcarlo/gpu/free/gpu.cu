// Same shared history and scoring functions as the CPU twin.
#include "driver.h"

extern "C" __global__ void free_gpu(const double *data,const long long *meta,const double *constants,
    const double *solids,const double *rho,const double *source,int nobjects,int background,
    const double *edges,const double *cum,int nspec,int method,uint64_t seed,uint64_t start,int n,int maxsteps,
    const long long *ids,const double *grid,double *voxels,double *outside,double *result,long long *counts,
    double *records,bool counters) {
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if (j>=n) return;
    FreeInputs g=free_inputs(solids,rho,source,nobjects,background,edges,cum,nspec,method,false);
    FreeTrace trace={records?records+j*free_trace_capacity*free_trace_width:0,0};
    FreeScore score={reinterpret_cast<const FreeGrid*>(grid),voxels,outside+j};
    free_run(data,meta,constants,&g,seed,start+(ids?ids[j]:j),maxsteps,0,score,
             counters?&trace:0,result?result+7*j:0,counts?counts+5*j:0,0);
}

extern "C" __global__ void free_score_gpu(const double *grid,const double *records,int n,
                                          double *voxels,double *outside) {
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if (j>=n) return;
    FreeScore score={reinterpret_cast<const FreeGrid*>(grid),voxels,outside};
    free_score_record(score,records+8*j);
}

extern "C" __global__ void free_init_gpu(double *data,const long long *meta,const double *constants,int nm) {
    for (int j=0;j<nm;++j) {
        P8gMaterial m=p8g_material(data,meta+136*j,constants);
        p8g_initialize(m);
    }
}
