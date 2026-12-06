#ifndef G5_MIXED_H
#define G5_MIXED_H
#ifndef P5_GPU
#include <cmath>
#include <cstdint>
using std::isfinite;
#endif

typedef double acc_t;
using MixedLocalSum = acc_t;
#define double float
#define G5_PHOTON_LOCAL
#include "photon_physics.h"
#include "photon_table.h"
#undef double

#ifndef G5_PHOTON_STACK_CAP
#define G5_PHOTON_STACK_CAP 32
#endif

struct MixedGeometry {
    const float *lo, *hi;
    const long long *materials;
    int nb, bg;
    const float *world, *det;
};
struct MixedRay {float o[3], d[3];};
struct MixedInterval {float enter, exit;};
struct MixedBoundary {float next; int material; bool world;};
struct MixedHit {float t; int u, v;};

P5_FN MixedInterval mixed_box(const MixedRay &ray, const float *lo, const float *hi) {
    MixedInterval out={-float(INFINITY),float(INFINITY)};
    for(int k=0;k<3;++k){
        float o=ray.o[k],d=ray.d[k];
        if(fabsf(d)<1e-12f){
            if(o<lo[k] || o>hi[k])return {0.f,0.f};
        }else{
            float a=(lo[k]-o)/d,b=(hi[k]-o)/d;
            out.enter=fmaxf(out.enter,fminf(a,b));
            out.exit=fminf(out.exit,fmaxf(a,b));
        }
    }
    return out;
}

P5_FN MixedBoundary mixed_boundary(const MixedRay &ray, float t, const MixedGeometry &g,
                                    const MixedInterval &world) {
    MixedBoundary out={float(INFINITY),g.bg,false};
    if(world.enter<world.exit){
        for(int b=0;b<g.nb;++b){
            MixedInterval q=mixed_box(ray,g.lo+3*b,g.hi+3*b);
            if(!(q.enter<q.exit))continue;
            if(q.enter<=t && t<q.exit)out.material=int(g.materials[b]);
            if(q.enter>t && q.enter<out.next)out.next=q.enter;
            if(q.exit>t && q.exit<out.next)out.next=q.exit;
        }
        if(world.exit<=out.next){out.next=world.exit;out.world=true;}
    }
    return out;
}

P5_FN MixedHit mixed_detector(const MixedRay &ray, const float *p) {
    const MixedHit miss={float(INFINITY),-1,-1};
    if(!p)return miss;
    float denom=(ray.d[0]*p[3]+ray.d[1]*p[4])+ray.d[2]*p[5];
    if(!(denom<0.f))return miss;
    float t=(((p[0]-ray.o[0])*p[3]+(p[1]-ray.o[1])*p[4])+(p[2]-ray.o[2])*p[5])/denom;
    if(!isfinite(t) || t<0.f)return miss;
    float rel[3];
    for(int k=0;k<3;++k)rel[k]=ray.o[k]+ray.d[k]*t-p[k];
    float u=(rel[0]*p[6]+rel[1]*p[7])+rel[2]*p[8];
    float v=(rel[0]*p[9]+rel[1]*p[10])+rel[2]*p[11];
    if(!(u>=-p[12]/2.f && u<p[12]/2.f && v>=-p[13]/2.f && v<p[13]/2.f))return miss;
    int iu=int(((u+p[12]/2.f)/p[12])*p[14]);
    int iv=int(((v+p[13]/2.f)/p[13])*p[15]);
    // The projected coordinate has already passed the half-open test.
    return {t,iu<int(p[14])?iu:int(p[14])-1,iv<int(p[15])?iv:int(p[15])-1};
}

P5_FN acc_t mixed_add(acc_t *target, acc_t value) {
#ifdef P5_GPU
    return atomicAdd(target,value);
#else
    acc_t previous=*target;
    *target+=value;
    return previous;
#endif
}

struct MixedTally {
    const acc_t *table;
    const float *cfg;
    int nm;
    acc_t *kerma, *h10, *count, *sum, *sum2, *box_count;
};

P5_FN int mixed_interval(const acc_t *x, int n, acc_t e) {
    int lo=0,hi=n-1;
    while(hi-lo>1){int mid=(lo+hi)/2;if(e<x[mid])hi=mid;else lo=mid;}
    return lo;
}

P5_FN acc_t mixed_muen(const MixedTally &t, int m, float e) {
    int s=int(t.cfg[0]),n=int(t.cfg[2+m]);
    const acc_t *x=t.table+m*s,*c=t.table+t.nm*s+m*4*s;
    acc_t le=log(acc_t(e));
    int i=mixed_interval(x,n,le);
    acc_t u=le-x[i];
    return exp(((c[i]*u+c[s+i])*u+c[2*s+i])*u+c[3*s+i]);
}

P5_FN acc_t mixed_h10(const MixedTally &t, float e) {
    int s=int(t.cfg[0]),n=int(t.cfg[1]);
    const acc_t *x=t.table+5*t.nm*s+t.nm,*y=x+n;
    acc_t le=fmin(x[n-1],fmax(x[0],log(acc_t(e))));
    int i=mixed_interval(x,n,le);
    acc_t u=(le-x[i])/(x[i+1]-x[i]);
    return exp(y[i]+u*(y[i+1]-y[i]));
}

P5_FN float mixed_plane(const MixedRay &ray, const float *lo, float h, int axis, int i) {
    return (lo[axis]+float(i)*h-ray.o[axis])/ray.d[axis];
}

P5_FN void mixed_grid(const MixedTally &t, const MixedRay &ray, float left, float right,
                      acc_t kw, acc_t hw) {
    const float *cfg=t.cfg+2+t.nm;
    if(!int(cfg[0]))return;
    const float *lo=cfg+1;
    float h=cfg[7],hi[3];
    int shape[3],cell[3],step[3];
    float next[3];
    for(int k=0;k<3;++k){shape[k]=int(cfg[4+k]);hi[k]=lo[k]+float(shape[k])*h;}
    MixedInterval interval=mixed_box(ray,lo,hi);
    left=fmaxf(left,interval.enter);right=fminf(right,interval.exit);
    if(!(left<right))return;
    for(int k=0;k<3;++k){
        float d=ray.d[k];
        if(fabsf(d)<1e-12f){
            if(ray.o[k]>=hi[k])return;
            cell[k]=int((ray.o[k]-lo[k])/h);
            if(cell[k]>=shape[k])cell[k]=shape[k]-1;
            next[k]=right;step[k]=0;
        }else{
            // Find the cell immediately downstream of left using the actual face times.
            int a=0,b=shape[k];
            while(b-a>1){
                int mid=(a+b)/2;
                float plane=mixed_plane(ray,lo,h,k,mid);
                if(d>0.f?plane<=left:plane>left)a=mid;else b=mid;
            }
            cell[k]=a;step[k]=d>0.f?1:-1;
            next[k]=mixed_plane(ray,lo,h,k,a+(step[k]>0));
        }
    }
    while(left<right){
        float end=fminf(right,fminf(next[0],fminf(next[1],next[2])));
        if(end>left){
            int i=(cell[0]*shape[1]+cell[1])*shape[2]+cell[2];
            acc_t length=end-left;
            mixed_add(t.kerma+i,kw*length);
            mixed_add(t.h10+i,hw*length);
            if(t.count)mixed_add(t.count+i,1.);
        }
        if(end>=right)return;
        for(int k=0;k<3;++k)if(next[k]==end){
            cell[k]+=step[k];
            if(cell[k]<0 || cell[k]>=shape[k])return;
            next[k]=mixed_plane(ray,lo,h,k,cell[k]+(step[k]>0));
        }
        left=end;
    }
}

P5_FN void mixed_segment(const MixedTally &t, int m, const MixedRay &ray,
                         float left, float right, float e, acc_t *box_local) {
    if(!(left<right))return;
    const float *cfg=t.cfg+2+t.nm;
    acc_t kw=acc_t(e)*mixed_muen(t,m,e)*t.table[5*t.nm*int(t.cfg[0])+m];
    if(int(cfg[0]))mixed_grid(t,ray,left,right,kw,mixed_h10(t,e));
    int filter=int(cfg[9]);
    if(filter>=0 && filter!=m)return;
    int boxes=int(cfg[8]);
#ifdef G5_MP_CROSSINGS
    if(boxes==4)boxes=2;
#endif
    for(int i=0;i<boxes;++i){
        const float *lo=cfg+10+6*i;
        MixedInterval box=mixed_box(ray,lo,lo+3);
        float length=fminf(right,box.exit)-fmaxf(left,box.enter);
        if(length>0.f)box_local[i]+=kw*acc_t(length);
    }
}

P5_FN void mixed_box_moments(const MixedTally &t, const acc_t *local) {
    for(int i=0;i<int(t.cfg[2+t.nm+8]);++i){
        mixed_add(t.sum+i,local[i]);
        mixed_add(t.sum2+i,local[i]*local[i]);
        if(t.box_count && local[i]!=0.)mixed_add(t.box_count+i,1.);
    }
}

struct MixedPhoton {MixedRay ray; float e; int scatter, fluorescent;};
struct MixedTestFlight {
    // Verification only. A negative tau selects the native random path.
    float tau, scatter[3], emission, child[3];
    int interaction; // 0 absorbs; 1 scatters once; 2 emits once.
};

P5_FN void mixed_terminal(acc_t *agg, int nm, const float *det, int np, int ending,
                           int u, int v, int category, acc_t energy) {
    mixed_add(agg+nm+ending,1.);
    if(ending!=2)return;
    int pix=u*int(det[15])+v;
    int a=nm+5;
    acc_t area=acc_t(det[12])*det[13]/np;
    mixed_add(agg+a+(7+category)*np+pix,1.);
    mixed_add(agg+a+category*np+pix,energy/area);
    mixed_add(agg+a+4*np+pix,1.);
    mixed_add(agg+a+5*np+pix,energy);
    mixed_add(agg+a+6*np+pix,energy*energy);
}

template<bool Verify=false>
P5_FN void mixed_history(const G1Tables &t, const MixedGeometry &g, RngState *rng,
                         const float *o, const float *d, float energy, bool fluor,
                         acc_t *out, long long *ints, acc_t *trace, int trace_capacity,
                         const MixedTally *tally, acc_t *agg, int history, int terminal_capacity,
                         const MixedTestFlight *test=nullptr) {
    int np=g.det?int(g.det[14])*int(g.det[15]):0,base=t.nm+6+11*np;
    MixedLocalSum box_local[64]={};
    MixedPhoton stack[G5_PHOTON_STACK_CAP];
    for(int k=0;k<3;++k){stack[0].ray.o[k]=o[k];stack[0].ray.d[k]=d[k];}
    stack[0].e=energy;stack[0].scatter=stack[0].fluorescent=0;
    for(int j=0;j<t.nm+2;++j)out[j]=0.;
    for(int j=0;j<9;++j)ints[j]=0;
    int created=1,ended=0,top=0,hits=0,steps=0,pixels[128];
    if(Verify && test->interaction==3){
        stack[1]=stack[0];
        stack[1].e=test->emission;stack[1].fluorescent=1;
        stack[0].e-=test->emission;
        created=2;top=1;ints[2]=1;
    }
    MixedLocalSum hit_energy[128];
    bool failed=false;
    while(top>=0 && !failed){
        MixedPhoton p=stack[top--];
        float tau=Verify && test->tau>=0.f?test->tau:-logf(rng_uniform(rng));
        float at=0.f;
        bool first=true;
        MixedInterval world=mixed_box(p.ray,g.world,g.world+3);
        MixedHit hit=mixed_detector(p.ray,g.det);
        int ending=-1,category=-1;
        while(steps<1000000){
            MixedBoundary b=mixed_boundary(p.ray,at,g,world);
            int m=b.material;
            float pos[3];
            for(int k=0;k<3;++k)pos[k]=p.ray.o[k]+at*p.ray.d[k];
            if(!isfinite(at) || !isfinite(p.e) || !isfinite(tau) ||
               !isfinite(pos[0]) || !isfinite(pos[1]) || !isfinite(pos[2]))break;
            acc_t *row=trace && steps<trace_capacity?trace+8*steps:nullptr;
            ++steps;
            if(row){row[0]=at;row[1]=pos[0];row[2]=pos[1];row[3]=pos[2];row[4]=m;
                row[5]=rng->calls;row[6]=p.e;row[7]=tau;}
            if(b.world && b.next<at){ending=1;break;}
            if(p.e<5.f){out[1]+=p.e;out[2+m]+=p.e;ending=0;break;}
            const acc_t *pt=g1_photons(&t,m);
            C3Interval q=c3_interval(&t,m,p.e);
            float parts[3];c3_totals(pt,p.e,&q,parts);
            float total=parts[0]+parts[1]+parts[2];
            float mu=total*float(g1_row(&t,DENS)[m]);
            if(!(mu>0.f) || !isfinite(mu))break;
            float optical=mu*(b.next-at);
            bool interact=tau<optical;
            float end=interact?fminf(at+tau/mu,b.next):b.next;
            bool detected=hit.u>=0 && (first?at<=hit.t:at<hit.t) && hit.t<=end;
            if(detected)end=hit.t;
            if(!isfinite(end))break;
            if(tally){
                mixed_segment(*tally,m,p.ray,at,end,p.e,box_local);
#ifdef G5_MP_CROSSINGS
                const float *cfg=tally->cfg+2+tally->nm;
                if(p.fluorescent && int(cfg[8])==4 && p.ray.d[2]!=0.f){
                    const float *lo=cfg+10;
                    const float *hi=lo+3;
                    float crossing=(hi[2]-p.ray.o[2])/p.ray.d[2];
                    if(at<crossing && crossing<=end){
                        float x=p.ray.o[0]+crossing*p.ray.d[0];
                        float y=p.ray.o[1]+crossing*p.ray.d[1];
                        if(lo[0]<=x && x<hi[0] && lo[1]<=y && y<hi[1])
                            box_local[p.ray.d[2]>0.f?2:3]+=1.;
                    }
                }
#endif
            }
            if(detected){
                ending=2;category=p.fluorescent?3:p.scatter==0?0:p.scatter==1?1:2;
                break;
            }
            if(!interact){
                if(b.world){ending=1;break;}
                tau-=optical;at=end;first=false;continue;
            }
            ++ints[0];
            for(int k=0;k<3;++k)p.ray.o[k]+=end*p.ray.d[k];
            if(!isfinite(p.ray.o[0]) || !isfinite(p.ray.o[1]) || !isfinite(p.ray.o[2]))break;
            float rt=rng_uniform(rng)*total;
            int field=rt<parts[0]?1:rt<parts[0]+parts[1]?2:3;
            bool inject=Verify && ints[0]==1;
            if(inject)field=test->interaction==1?3:1;
            int el=inject?0:c3_element(pt,p.e,field,&q,rng);
            float newdir[3];
            if(field==1){
                float emitted[36],local;
                long long tr[27];int events;
                int used=0;
                if(inject){
                    if(test->interaction==2){
                        used=1;emitted[0]=test->emission;
                        for(int k=0;k<3;++k)emitted[1+k]=test->child[k];
                    }
                }else{
                    int sh=g5_shell(pt,el,p.e,rng);
                    if(sh<0)break;
                    used=g5_relax(pt,el,sh,rng,fluor,emitted,&local,tr,&events);
                }
                if(used<0 || top+used>=G5_PHOTON_STACK_CAP || G5_PHOTON_FAULT==3)break;
                acc_t carried=0.;
                for(int j=0;j<used;++j)carried+=acc_t(emitted[4*j]);
                acc_t dep=acc_t(p.e)-carried;
                if(dep<0.)break;
                out[1]+=dep;out[2+m]+=dep;
                created+=used;ints[2]+=used;
                for(int j=0;j<used;++j){
                    if(G5_PHOTON_FAULT==4 && j==0)continue;
                    MixedPhoton &child=stack[++top];child=p;
                    child.e=emitted[4*j];child.fluorescent=1;
                    for(int k=0;k<3;++k)child.ray.d[k]=emitted[4*j+1+k];
                }
                ending=0;break;
            }
            if(inject){
                for(int k=0;k<3;++k)newdir[k]=test->scatter[k];
            }else if(field==2){
                float sample[2];g5_local_compton_el(pt,el,p.e,rng,sample);
                float enew=p.e*sample[0];
                acc_t dep=acc_t(p.e)-acc_t(enew);out[1]+=dep;out[2+m]+=dep;p.e=enew;
                g1_scatter(p.ray.d[0],p.ray.d[1],p.ray.d[2],sample[1],rng,newdir);
            }else{
                float cosine=g5_rayleigh_el(pt,el,p.e,rng);
                g1_scatter(p.ray.d[0],p.ray.d[1],p.ray.d[2],cosine,rng,newdir);
            }
            for(int k=0;k<3;++k)p.ray.d[k]=newdir[k];
            ++p.scatter;++ints[1];
            at=0.f;first=true;
            tau=inject?1e30f:-logf(rng_uniform(rng));
            world=mixed_box(p.ray,g.world,g.world+3);
            hit=mixed_detector(p.ray,g.det);
        }
        if(ending<0){failed=true;break;}
        ++ended;out[0]=p.e;
        ints[3]=ending;ints[4]=ending==2?hit.u:-1;ints[5]=ending==2?hit.v:-1;ints[6]=category;
        int pixel=ending==2?hit.u*int(g.det[15])+hit.v:-1;
        if(terminal_capacity){
            int slot=int(mixed_add(agg+base+10003,1.));
            if(slot>=terminal_capacity){failed=true;break;}
            acc_t *row=agg+base+10004+4*slot;
            row[0]=history;row[1]=ending==0?-2:pixel;row[2]=category;row[3]=p.e;
        }
        mixed_terminal(agg,t.nm,g.det,np,ending,hit.u,hit.v,category,p.e);
        if(ending==1)mixed_add(agg+base+2+int(p.e),1.);
        if(ending==2){
            if(hits==128){failed=true;break;}
            for(int j=0;j<hits;++j)if(pixels[j]==pixel)
                mixed_add(agg+t.nm+5+6*np+pixel,2.*acc_t(p.e)*hit_energy[j]);
            pixels[hits]=pixel;hit_energy[hits++]=p.e;
        }
    }
    failed=failed || ended!=created;
    ints[7]=rng->calls;ints[8]=failed;
    for(int m=0;m<t.nm;++m)mixed_add(agg+m,out[2+m]);
    mixed_add(agg+t.nm+3,ints[0]);mixed_add(agg+t.nm+4,ints[2]);
    mixed_add(agg+base+1,created);
    if(failed)mixed_add(agg+base-1,1.);
    else{
        mixed_add(agg+base,1.);
        if(tally)mixed_box_moments(*tally,box_local);
    }
}
#endif
