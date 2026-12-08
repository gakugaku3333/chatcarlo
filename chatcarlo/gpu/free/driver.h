#ifndef CHATCARLO_FREE_DRIVER_H
#define CHATCARLO_FREE_DRIVER_H
#include "kernel.h"

P5_FN FreeInputs free_inputs(const double *solids, const double *rho, const double *source,
                             int nobjects, int background, const double *edges, const double *cum,
                             int nspec, int method, bool depth) {
    const FreeSolid *s=reinterpret_cast<const FreeSolid*>(solids);
    return {{s[0],s+1,rho,nobjects,background},edges,cum,source,nspec,method,depth};
}

P5_FN void free_score_record(FreeScore score, const double *record) {
    if (record[7]) free_segment(score,record,record+3,record[6]);
    else free_point(score,record,record[6]);
}
#endif
