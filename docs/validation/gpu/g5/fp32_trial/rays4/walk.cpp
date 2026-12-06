#include "g1_cpu.cpp"
#include <cstdio>
// Codex review 6: same boxes as rays3; start at x0 (50 or 0), collide after travelling dc=(64-1e-6)-x0, turn +y.
// Analytic: air (64-1e-6-x0), then +y: air 0.5, water 19, air 45 (water box y[1,20], world y<=65).
int main(){
 double cc[6]={64,10.5,10, 96,15,10},hh[6]={4,9.5,10, 32,15,10};long long mm[2]={1,0};double ww[6]={0,0,10,130,65,60};
 G1Geometry g={cc,hh,mm,2,0,ww,0};
 double starts[2]={50,0};
 for(double x0:starts){
  acc_t ox=x0,oy=0.5,oz=5;double dx=1,dy=0,dz=0;bool turned=false;int last=-9;double len=0;
  float tt=0;acc_t dc=acc_t(64-1e-6)-acc_t(x0);
  printf("x0=%g:",x0);
  for(int st=0;st<200;++st){
   double b[4];g1_ray_o(ox,oy,oz,dx,dy,dz,tt,&g,b);int m=int(b[2]);
#ifdef STEPMODE
   double ds=b[0];bool hit=!turned && dc<=acc_t(ds);acc_t adv=hit?dc:acc_t(b[3]);
#else
   double ds=b[0];bool hit=!turned && dc<=acc_t(tt)+acc_t(ds);float tnew=hit?float(dc):float(b[3]);acc_t adv=0;
#endif
   if(m!=last){if(last!=-9)printf(" %d:%.6f",last,len);last=m;len=0;}
#ifdef STEPMODE
   len+=double(adv);ox+=acc_t(dx)*adv;oy+=acc_t(dy)*adv;oz+=acc_t(dz)*adv;if(!turned)dc-=adv;
   if(hit){dx=0;dy=1;dz=0;turned=true;printf(" |turn");continue;}
#else
   len+=double(tnew-tt);tt=tnew;
   if(hit){ox=ox+acc_t(dx)*acc_t(tt);oy=oy+acc_t(dy)*acc_t(tt);oz=oz+acc_t(dz)*acc_t(tt);tt=0;dx=0;dy=1;dz=0;turned=true;printf(" |turn");continue;}
#endif
   if(b[1])break;}
  printf(" %d:%.6f\n",last,len);}
}
