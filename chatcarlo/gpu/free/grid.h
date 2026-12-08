#ifndef CHATCARLO_FREE_GRID_H
#define CHATCARLO_FREE_GRID_H

struct FreeGrid { double low[3], width, shape[3]; };
struct FreeScore { const FreeGrid *grid; double *voxels; double *outside; };

P5_FN void free_add(double *target, double value) {
#ifdef P5_GPU
    atomicAdd(target,value);  // The caller passes the global batch grid or history ledger.
#else
    *target += value;
#endif
}

P5_FN int free_voxel(const FreeGrid &g, const int *i) {
    return (i[0]*int(g.shape[1])+i[1])*int(g.shape[2])+i[2];
}

P5_FN void free_point(const FreeScore &score, const double *p, double energy) {
    if (!score.voxels || energy==0.) return;
    const FreeGrid &g = *score.grid;
    int i[3];
    for (int k=0;k<3;++k) {
        double x = (p[k]-g.low[k])/g.width;
        if (x<0. || x>=g.shape[k]) {
            free_add(score.outside,energy);
            return;
        }
        i[k] = int(x);
    }
    free_add(score.voxels+free_voxel(g,i),energy);
}

P5_FN void free_segment(const FreeScore &score, const double *p, const double *end, double energy) {
    if (!score.voxels || energy==0.) return;
#if FREE_FAULT == 3
    free_point(score,end,energy);
    return;
#endif
    const FreeGrid &g = *score.grid;
    double start[3], delta[3], lo=0., hi=1.;
    bool point = true;
    for (int k=0;k<3;++k) {
        start[k]=(p[k]-g.low[k])/g.width;
        delta[k]=(end[k]-p[k])/g.width;
        if (delta[k]==0.) {
            if (start[k]<0. || start[k]>=g.shape[k]) {
                free_add(score.outside,energy);
                return;
            }
        } else {
            point = false;
            double a=-start[k]/delta[k], b=(g.shape[k]-start[k])/delta[k];
            lo=p5_max(lo,p5_min(a,b));
            hi=p5_min(hi,p5_max(a,b));
        }
    }
    if (point) {
        free_point(score,p,energy);
        return;
    }
    if (lo>=hi) {
        free_add(score.outside,energy);
        return;
    }
    double outside = lo+(1.-hi);
    if (outside>0.) free_add(score.outside,energy*outside);
    int i[3], direction[3];
    double next[3];
    for (int k=0;k<3;++k) {
        double x = start[k]+lo*delta[k];
        direction[k] = delta[k]>0. ? 1 : -1;
        i[k] = int(delta[k]<0. ? ceil(x)-1. : floor(x));
        i[k] = p5_max(0,p5_min(i[k],int(g.shape[k])-1));
        next[k] = delta[k]==0. ? INFINITY : (i[k]+(direction[k]>0)-start[k])/delta[k];
    }
    while (lo<hi) {
        double t = p5_min(hi,p5_min(next[0],p5_min(next[1],next[2])));
        if (t>lo) free_add(score.voxels+free_voxel(g,i),energy*(t-lo));
        if (t>=hi) break;
        for (int k=0;k<3;++k) if (next[k]==t) {
            i[k] += direction[k];
            if (i[k]<0 || i[k]>=int(g.shape[k])) return;
            next[k] = (i[k]+(direction[k]>0)-start[k])/delta[k];
        }
        lo=p5_max(lo,t);
    }
}

#endif
