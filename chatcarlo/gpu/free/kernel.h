// Transport phases and physics expressions derived from ../t2_kernel.h.
#ifndef CHATCARLO_FREE_KERNEL_H
#define CHATCARLO_FREE_KERNEL_H
#include "../t2_tables.h"
#include "../t2_transport.h"
#include "../physics_set.h"
#include "geometry.h"
#include "grid.h"
#include "trace.h"

enum FreePhase { FREE_P, FREE_C, FREE_E, FREE_H };
enum FreeFailure { FREE_OK, FREE_STEP_LIMIT, FREE_STACK_LIMIT, FREE_NONFINITE, FREE_STALL, FREE_PHYSICS };
struct FreeInputs {
    FreeScene scene;
    const double *edges,*cum,*source;
    int nspec,method;
    bool depth_tallies;
};
struct FreeState {
    P5State stack[P8G_STACK_CAP],state;
    RngState rng;
    FreeScore score;
    FreeTrace *trace;
    double coarse[P8G_COARSE_CAP],fine[P8G_FINE_CAP];
    int phase,top,steps,touch[4],failure,stalls,last_face,boundaries;
    bool failed,annihilated,suspended,side_exit;
    double M,source_energy,dep,escaped,rest,positron_escape_rest;
    double cached_ev,arate,S,rate,total,G1,brate,bsoft;
};

P5_FN bool free_finite(const double *a) {
    for (int k=0;k<7;++k) if (!isfinite(a[k])) return false;
    return true;
}

P5_FN bool free_stalled(FreeState *q, const double *before, int old, int face) {
    bool same = q->state.a[16]==old && face==q->last_face;
    for (int k=0;k<3;++k) same = same && before[k]==q->state.a[k];
    q->last_face=face;
    q->stalls=same ? q->stalls+1 : 0;
    return q->stalls>=2;
}

P5_FN void free_transition(const FreeScene &scene, const FreeHit &hit, double *a, int old,
                           const P8gMaterial &m, double total, double G1, double knew,
                           RngState *s, double *info) {
    free_snap(scene,hit,a);
    if (hit.next>=0 && free_material(scene,old)!=free_material(scene,hit.next)) {
        p8g_material_boundary(a,old,hit.next,m,total,G1,knew,s,info);
        a[16]=free_hit_destination(scene,hit,a+3,old);
    } else a[16]=hit.next;
}

P5_FN double free_depth(const FreeInputs *g, double z) {
    const FreeSolid &world=g->scene.world;
    return g->source[3]>0. ? z-(world.center[2]-world.half[2]) :
                             (world.center[2]+world.half[2])-z;
}

P5_FN void free_deposit(FreeState *q, const FreeInputs *g, const double *a, double energy) {
    free_point(q->score,a,energy);
    if (g->depth_tallies) {
        double depth=free_depth(g,a[2]);
        p5_track_local(q->coarse,P8G_COARSE_CAP,depth,energy,.2,q->touch);
        p5_track_local(q->fine,P8G_FINE_CAP,depth,energy,.05,q->touch+2);
    }
}
P5_FN void free_deposit_segment(FreeState *q, const FreeInputs *g, const double *p, const double *a, double energy) {
    free_segment(q->score,p,a,energy);
    if (g->depth_tallies) {
        double start=free_depth(g,p[2]), end=free_depth(g,a[2]);
        p5_track_segment(q->coarse,P8G_COARSE_CAP,start,end,energy,.2,q->touch);
        p5_track_segment(q->fine,P8G_FINE_CAP,start,end,energy,.05,q->touch+2);
    }
}

P5_FN void free_primary(P5State *state, const FreeInputs *g, RngState *s, double energy) {
    const double *source=g->source;
    double x=(2*rng_uniform(s)-1)*source[4],y=(2*rng_uniform(s)-1)*source[5];
    double ssd=source[6], norm=sqrt(x*x+y*y+ssd*ssd);
    p5_photon(state,energy,source[0],source[1],source[2],x/norm,y/norm,source[3]*ssd/norm,-1,0);
    double *a=state->a;
    FreeInterval t=free_interval(g->scene.world,a,a+3);
    double entrance=p5_max(0.,t.lo);
    if (t.hi<=entrance) return;
    // Reuse the sampled field point when it lies on the entry face. This
    // preserves the slab's initial x/y exactly, including in the D1 build.
    double target[3]={source[0]+x,source[1]+y,source[2]+source[3]*ssd};
    const FreeSolid &world=g->scene.world;
    if (target[2]==world.center[2]-source[3]*world.half[2] && free_contains(world,target)) {
        for (int k=0;k<3;++k) a[k]=target[k];
    } else {
        for (int k=0;k<3;++k) a[k]+=entrance*a[k+3];
        if (entrance>0.) free_snap_solid(world,a,free_faces(world,a,a+3));
    }
    a[16]=free_destination(g->scene,a,a+3,a+3,free_locate(g->scene,a));
}

P5_FN void free_begin(FreeState *q, const FreeInputs *g, const double *constants,
                      uint64_t seed, uint64_t hid, const P5State *injected) {
    q->phase=FREE_P;q->top=0;q->steps=0;q->boundaries=0;q->failure=FREE_OK;
    q->failed=false;q->side_exit=false;q->M=constants[0];
    q->dep=q->escaped=q->rest=q->positron_escape_rest=0.;
    if (g->depth_tallies) {
        for (int k=0;k<P8G_COARSE_CAP;++k) q->coarse[k]=0.;
        for (int k=0;k<P8G_FINE_CAP;++k) q->fine[k]=0.;
        q->touch[0]=P8G_COARSE_CAP;q->touch[1]=-1;q->touch[2]=P8G_FINE_CAP;q->touch[3]=-1;
    }
    RngState *s=&q->rng;
    rng_init(s,seed,hid);
    double u1=rng_uniform(s),u2=rng_uniform(s);int j=0;while(g->cum[j]<u1)++j;
    double width=g->edges[j+1]-g->edges[j];
    q->source_energy=g->edges[j]+u2*width;
    free_primary(q->stack,g,s,q->source_energy);
    if (injected) {
        q->stack[0]=*injected;
        double *a=q->stack[0].a;
        a[16]=free_locate(g->scene,a);
        if(a[19]!=0){double u=rng_uniform(s);a[22]=-log(u);}
        if(a[19]==1){double u=rng_uniform(s);a[21]=-log(u);q->rest=2*q->M;}
        q->source_energy=a[6]+q->rest;
    }
}

P5_FN bool free_side(const FreeScene &scene, const double *p, const double *u) {
    FreeFaces faces=free_faces(scene.world,p,u);
    return faces.planes[0] || faces.planes[1];
}

P5_FN void free_p(FreeState *q,const double *data,const long long *meta,const double *constants,const FreeInputs *g,int maxsteps){
auto &phase=q->phase;
auto &top=q->top;
auto &steps=q->steps;
auto &failed=q->failed;
auto &annihilated=q->annihilated;
auto &suspended=q->suspended;
auto &M=q->M;
auto &dep=q->dep;
auto &escaped=q->escaped;
auto &rest=q->rest;
auto &cached_ev=q->cached_ev;
auto &arate=q->arate;
auto &S=q->S;
auto &rate=q->rate;
auto &total=q->total;
auto &G1=q->G1;
auto &brate=q->brate;
auto &bsoft=q->bsoft;
auto &stack=q->stack;
auto &state=q->state;
RngState *s=&q->rng;
double *a=state.a;
P8gMaterial m=p8g_material(data,meta,constants);const P5Tables *t=&m.p;

        if(top<0){phase=FREE_H;return;}
        state=stack[top--];q->stalls=0;q->last_face=-2;
        if(a[19]==0) {
            ++steps;
            if(steps>maxsteps) {q->failure=FREE_STEP_LIMIT;failed=true;phase=FREE_H;return;}
            double E=a[6];
            if (a[16]<0) { escaped+=E; return; }
            int mid=free_material(g->scene,int(a[16]));
            m=p8g_material(data,meta+p8g_mid(mid)*136,constants);t=&m.p;
            if(E<G5_ELECTRON_PHOTON_CUT) {
                free_deposit(q,g,a,E);
                dep+=E;return;
            }
            double c[5];p8g_coefficients(E,m,c);for(int z=0;z<5;++z)c[z]*=g->scene.rho[mid];double mu=0.;for(int z=0;z<5;++z)mu+=c[z];
            double flight_u=rng_uniform(s),tau=-log(flight_u),flight=tau/mu;
            FreeHit hit=free_step_boundary(g->scene,a,a+3,flight,g->method);
            double bb=hit.distance,length=p5_min(flight,bb);
            bool escaped_photon=false;
            for(;;){double before[3]={a[0],a[1],a[2]};int old=int(a[16]);a[0]+=length*a[3];a[1]+=length*a[4];a[2]+=length*a[5];
                if(!free_finite(a)){q->failure=FREE_NONFINITE;failed=true;phase=FREE_H;return;}
                if(bb>flight){a[16]=free_destination(g->scene,a,a+3,a+3,int(a[16]));break;}
                free_snap(g->scene,hit,a);
                if(hit.next<0){q->side_exit |= free_side(g->scene,a,a+3);escaped_photon=true;break;}
                ++q->boundaries;tau=p5_max(0.,tau-length*mu);a[16]=hit.next;
                if(free_stalled(q,before,old,hit.surface)){
                    q->failure=FREE_STALL;failed=true;phase=FREE_H;return;
                }
                mid=free_material(g->scene,hit.next);
                m=p8g_material(data,meta+p8g_mid(mid)*136,constants);t=&m.p;p8g_coefficients(E,m,c);mu=0.;
                for(int z=0;z<5;++z){c[z]*=g->scene.rho[mid];mu+=c[z];}
                flight=tau/mu;hit=free_step_boundary(g->scene,a,a+3,flight,g->method);bb=hit.distance;length=p5_min(flight,bb);
            }
            if(escaped_photon){escaped+=E;return;}

            double select=rng_uniform(s),r=select*mu;int process=0;
            while(process<4 && r>=c[process]) {r-=c[process];++process;}

            if(top+3>=P8G_STACK_CAP) {q->failure=FREE_STACK_LIMIT;failed=true;phase=FREE_H;return;}
            if(process==4){double v[3];p5_rotate(a[3],a[4],a[5],g5_rayleigh(m.p.photon,E*1000,s),2*3.141592653589793*rng_uniform(s),v);
                ++top;p5_photon(stack+top,E,a[0],a[1],a[2],v[0],v[1],v[2],int(a[16]),int(a[20]));stack[top].a[17]=a[17];return;
            }
            if(process==0) {
                double p[8];p5_compton(E,a[3],a[4],a[5],t,s,p);
                ++top;p5_photon(stack+top,p[0],a[0],a[1],a[2],p[1],p[2],p[3],int(a[16]),int(a[20]));stack[top].a[17]=a[17];
                ++top;p5_initial(stack+top,p[4],a[0],a[1],a[2],p[5],p[6],p[7],int(a[16]),int(a[20]),t,s);
            } else if(process==1) {
                double T=E;
                {int element,shell;p8g_select_shell(E,m,s,&element,&shell);double binding=E,local_energy=E,emitted[32];long long trace[24];int events=0,used=0;
                    if(element>=0){binding=g5_binding(m,element,shell);used=p8g_relax(element,shell,m,s,true,emitted,&local_energy,trace,&events);}
                    if(used<0){q->failure=FREE_PHYSICS;failed=true;phase=FREE_H;return;}
                    T=E-binding;
                    if(top+used+2>=P8G_STACK_CAP){q->failure=FREE_STACK_LIMIT;failed=true;phase=FREE_H;return;}
                    dep+=local_energy;free_deposit(q,g,a,local_energy);
                    for(int j=0;j<used;++j){++top;p5_photon(stack+top,emitted[4*j],a[0],a[1],a[2],emitted[4*j+1],emitted[4*j+2],emitted[4*j+3],int(a[16]),int(a[20]));stack[top].a[17]=2;
                        #if G5_TEST_LEGACY_ELECTRON
                        for(int k=0;k<int(m.line_counts[element*4]);++k)if(emitted[4*j]==m.lines[(element*4*m.nline+k)*4])stack[top].a[17]=3;
#else
                        if(g5_k_line(m,element,emitted[4*j]))stack[top].a[17]=3;
#endif
                        }
                }
                ++top;p5_initial(stack+top,T,a[0],a[1],a[2],a[3],a[4],a[5],int(a[16]),int(a[20]),t,s);
            } else {
                double p[10];p5_pair(E,a[3],a[4],a[5],t,s,p);rest+=2*M;
                P5State first,second;
                p5_initial(&first,p[0],a[0],a[1],a[2],p[1],p[2],p[3],int(a[16]),1,t,s);first.a[19]=p[4];
                p5_initial(&second,p[5],a[0],a[1],a[2],p[6],p[7],p[8],int(a[16]),1,t,s);second.a[19]=p[9];
                if(first.a[19]==1) {double u=rng_uniform(s);first.a[21]=-log(u);}
                if(second.a[19]==1) {double u=rng_uniform(s);second.a[21]=-log(u);}
                stack[++top]=first;stack[++top]=second;
            }
            return;
        }
cached_ev=-1.;arate=S=rate=total=G1=brate=bsoft=0.;annihilated=suspended=false;phase=FREE_C;
}
P5_FN void free_c(FreeState *q,const double *data,const long long *meta,const double *constants,const FreeInputs *g,int maxsteps){
auto &phase=q->phase;
auto &top=q->top;
auto &steps=q->steps;
auto &failed=q->failed;
auto &annihilated=q->annihilated;
auto &suspended=q->suspended;
auto &M=q->M;
auto &dep=q->dep;
auto &escaped=q->escaped;
auto &rest=q->rest;
auto &positron_escape_rest=q->positron_escape_rest;
auto &cached_ev=q->cached_ev;
auto &arate=q->arate;
auto &S=q->S;
auto &rate=q->rate;
auto &total=q->total;
auto &G1=q->G1;
auto &brate=q->brate;
auto &bsoft=q->bsoft;
auto &stack=q->stack;
auto &state=q->state;
RngState *s=&q->rng;
double *a=state.a;
P8gMaterial m=p8g_material(data,meta,constants);const P5Tables *t=&m.p;

            ++steps;
            if(steps>maxsteps) {q->failure=FREE_STEP_LIMIT;failed=true;phase=FREE_H;return;}
            int region=int(a[16]);
            if(region<0) {escaped+=a[6];if(a[19]==1) {positron_escape_rest+=2*M;}phase=FREE_E;return;}
            if(a[6]<=.01+1e-14 && a[18]!=1) {
                free_deposit(q,g,a,a[6]);
                dep+=a[6];a[6]=0.;phase=FREE_E;return;
            }
            int mid=free_material(g->scene,region);
            m=p8g_material(data,meta+p8g_mid(mid)*136,constants);t=&m.p;
            double ev=p5_max(.01,a[7]);
            if(ev!=cached_ev) {
                double quantities[4];p8g_quantities(ev,m,quantities);brate=quantities[0];bsoft=quantities[2];double hardrate,hardstop;
                p8g_hard(ev,m,&hardrate,&hardstop);S=p8g_collision(ev,m)-hardstop+bsoft;rate=hardrate;
                p8g_table_rates(ev,m,&total,&G1);
                if(a[19]==1)arate=p8g_annihilation_rate(ev,m);cached_ev=ev;
            }
            double Sq=S*g->scene.rho[mid],rateq=rate*g->scene.rho[mid],G1q=G1*g->scene.rho[mid],brateq=brate*g->scene.rho[mid],arateq=arate*g->scene.rho[mid];
            double eb=a[8]/Sq,mb=G1q>0?a[12]/G1q:INFINITY,hb=rateq>0?a[15]/rateq:INFINITY;
            if(a[18]==1) {mb=INFINITY;hb=INFINITY;}
            double rb=brateq>0 && a[18]!=1?a[22]/brateq:INFINITY;
            double ab=INFINITY;
            if(a[19]==1 && a[18]!=1) ab=arateq>0?a[21]/arateq:INFINITY;
            double physical=p5_min(p5_min(p5_min(p5_min(p5_min(eb,mb),hb),rb),a[6]/Sq),ab);
            FreeHit hit=free_step_boundary(g->scene,a,a+3,physical,g->method);
            double bb=hit.distance;
            double step=p5_min(p5_min(p5_min(p5_min(p5_min(eb,mb),hb),bb),rb),a[6]/Sq);
            if(a[19]==1 && a[18]!=1) step=p5_min(step,ab);
            if(!isfinite(step) || step<0) {q->failure=FREE_NONFINITE;failed=true;phase=FREE_H;return;}
            double p0[3]={a[0],a[1],a[2]};a[0]+=step*a[3];a[1]+=step*a[4];a[2]+=step*a[5];
            double loss=step*Sq;a[6]-=loss;dep+=loss;
            if(a[18]!=1) {a[22]=p5_max(0.,a[22]-step*brateq);}
            free_deposit_segment(q,g,p0,a,loss);
            a[8]=p5_max(0.,a[8]-loss);a[12]=p5_max(0.,a[12]-step*G1q);a[15]=p5_max(0.,a[15]-step*rateq);
            if(a[19]==1 && a[18]!=1)a[21]=p5_max(0.,a[21]-step*arateq);
            int event=p8g_event(step,bb,eb,mb,hb,rb,ab);
            if(!free_finite(a)){q->failure=FREE_NONFINITE;failed=true;phase=FREE_H;return;}
            if(event==0) {
                ++q->boundaries;
                double info[5];
                free_transition(g->scene,hit,a,region,m,total,G1,p5_rule(ev),s,info);
                if(hit.next>=0) cached_ev=-1.;
                else q->side_exit |= free_side(g->scene,a,a+3);
            } else {
                a[16]=free_destination(g->scene,a,a+3,a+3,region);
            }
            if (free_stalled(q,p0,region,event==0?hit.surface:-1)) {
                q->failure=FREE_STALL;failed=true;phase=FREE_H;return;
            }
            if(event==0) return;
            if(event==1) {
                if(a[18]==1) {
                    free_deposit(q,g,a,a[6]);
                    dep+=a[6];a[6]=0.;phase=FREE_E;return;
                }
                a[7]=p5_max(.01,a[7]-a[11]);
                if(a[7]<=.01+1e-14) {a[8]=a[9];a[9]=0.;a[10]=0.;a[18]=1.;return;}
                double prev=a[9];a[11]=p5_min(.05*a[7],a[7]-.01);double u=rng_uniform(s);a[10]=u*a[11];
                a[9]=a[11]-a[10];a[8]=prev+a[10];return;
            }
            if(event==2) {
                double mu=p8g_gs_mu_cached(ev,a[14],m,total,G1,s);
                double angle=rng_uniform(s),v[3];p5_rotate(a[3],a[4],a[5],mu,2*3.141592653589793*angle,v);
                for(int z=0;z<3;++z)a[3+z]=v[z];
                double u=rng_uniform(s),knew=p5_rule(ev);a[12]=a[13]+u*knew;a[13]=(1-u)*knew;a[14]=knew;
                return;
            }
            if(event==3) {
                p5_energy_init(&state,s);double u=rng_uniform(s);a[15]=-log(u);if(a[6]<=2*.01)return;
                double W=p5_sample_W(a[6],t,s),dp[3],ds[3],k=(a[6]+2*M)/a[6];
                double mp=sqrt((a[6]-W)/(a[6]-W+2*M)*k),ms=sqrt(W/(W+2*M)*k);
                double angle=rng_uniform(s),phi=2*3.141592653589793*angle;
                p5_rotate(a[3],a[4],a[5],mp,phi,dp);p5_rotate(a[3],a[4],a[5],ms,phi+3.141592653589793,ds);
                a[6]-=W;for(int z=0;z<3;++z)a[3+z]=dp[z];p5_energy_init(&state,s);
                if(top+2>=P8G_STACK_CAP) {q->failure=FREE_STACK_LIMIT;a[6]+=W;failed=true;phase=FREE_H;return;}stack[++top]=state;++top;p5_initial(stack+top,W,a[0],a[1],a[2],ds[0],ds[1],ds[2],int(a[16]),int(a[20]),t,s);

                phase=FREE_E;return;
            }
            if(event==4) {
                p5_energy_init(&state,s);double T=a[6],u=rng_uniform(s);a[22]=-log(u);if(T<=.01)return;
                int excess;double photon_k=p8g_sample_k(T,m,s,&excess);

                if(excess || photon_k>T) {q->failure=FREE_PHYSICS;failed=true;phase=FREE_H;return;}


                double quantities[4];p8g_quantities(T,m,quantities);
                double angle=rng_uniform(s),theta=M/(T+M),v[3];
                p5_rotate(a[3],a[4],a[5],cos(theta),2*3.141592653589793*angle,v);
                if(top+2>=P8G_STACK_CAP) {q->failure=FREE_STACK_LIMIT;failed=true;phase=FREE_H;return;}a[6]-=photon_k;p5_energy_init(&state,s);stack[++top]=state;++top;
                p5_photon(stack+top,photon_k,a[0],a[1],a[2],v[0],v[1],v[2],int(a[16]),int(a[20]));

                suspended=true;phase=FREE_E;return;
            }
            if(a[19]==1 && event==5) {
                double T=a[6];if(T<=.01) {double u=rng_uniform(s);a[21]=-log(u);return;}
                if(top+3>=P8G_STACK_CAP) {q->failure=FREE_STACK_LIMIT;failed=true;phase=FREE_H;return;}
                double g[8];p5_flight_photons(T,a[3],a[4],a[5],t,s,g);++top;
                p5_photon(stack+top,g[0],a[0],a[1],a[2],g[1],g[2],g[3],int(a[16]),int(a[20]));++top;
                p5_photon(stack+top,g[4],a[0],a[1],a[2],g[5],g[6],g[7],int(a[16]),int(a[20]));rest-=2*M;a[6]=0.;annihilated=true;
                phase=FREE_E;return;
            }
            free_deposit(q,g,a,a[6]);
            dep+=a[6];a[6]=0.;phase=FREE_E;return;
}
P5_FN void free_e(FreeState *q){
auto &phase=q->phase;
auto &top=q->top;
auto &failed=q->failed;
auto &annihilated=q->annihilated;
auto &suspended=q->suspended;
auto &M=q->M;
auto &rest=q->rest;
auto &stack=q->stack;
auto &state=q->state;
RngState *s=&q->rng;
double *a=state.a;


        if(!suspended && !annihilated && a[19]==1 && a[6]==0 && a[16]>=0) {
            if(top+3>=P8G_STACK_CAP) {q->failure=FREE_STACK_LIMIT;failed=true;phase=FREE_H;return;}double v[3];p5_annihilation(s,v);rest-=2*M;++top;
            p5_photon(stack+top,M,a[0],a[1],a[2],v[0],v[1],v[2],int(a[16]),int(a[20]));++top;
            p5_photon(stack+top,M,a[0],a[1],a[2],-v[0],-v[1],-v[2],int(a[16]),int(a[20]));

        }

phase=FREE_P;
}

P5_FN void free_run(const double *data, const long long *meta, const double *constants,
                    const FreeInputs *g, uint64_t seed, uint64_t history, int maxsteps,
                    const P5State *injected, FreeScore score, FreeTrace *trace,
                    double *result, long long *counts, double *depth) {
    FreeState q;
    q.score=score;q.trace=trace;
    free_begin(&q,g,constants,seed,history,injected);
    while (q.phase!=FREE_H) {
        if (q.phase==FREE_P) free_p(&q,data,meta,constants,g,maxsteps);
        else if (q.phase==FREE_C) free_c(&q,data,meta,constants,g,maxsteps);
        else free_e(&q);
    }
    double unresolved=0.;
    if(q.failed) {unresolved=q.state.a[6];for(int z=0;z<=q.top;++z)unresolved+=q.stack[z].a[6];}
    if (!isfinite(q.dep) || !isfinite(q.escaped) || !isfinite(unresolved) || !isfinite(q.rest))
        q.failure=FREE_NONFINITE;
    if (result) {
        result[0]=q.source_energy;result[1]=q.dep;result[2]=q.escaped;
        result[3]=unresolved;result[4]=q.rest;result[5]=q.positron_escape_rest;
        result[6]=q.source_energy-q.dep-q.escaped-unresolved-q.rest;
    }
    if (counts) {
        counts[0]=q.rng.calls;counts[1]=trace?trace->used:0;counts[2]=q.failure;
        counts[3]=q.boundaries;counts[4]=q.side_exit;
    }
    if (depth) {
        for (int k=0;k<P8G_COARSE_CAP;++k) depth[k]=q.coarse[k];
        for (int k=0;k<P8G_FINE_CAP;++k) depth[P8G_COARSE_CAP+k]=q.fine[k];
    }
}
#endif
