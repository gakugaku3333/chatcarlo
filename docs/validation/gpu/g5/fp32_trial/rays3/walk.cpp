#include "g1_cpu.cpp"
#include <cstdio>
#ifndef OTYPE
#define OTYPE double
#endif
// Codex review 5: air background, water box x[60,68] y[1,20], later air box x[64,128] y[0,30].
// Collide at x=64-1e-6 (y=0.5) moving +x, then turn to +y (analytic: air 0.5, water 19, air beyond).
// Also a shallow crossing: turn to (1e-4, ~1, 0) instead.
int main(){
 double cc[6]={64,10.5,10, 96,15,10},hh[6]={4,9.5,10, 32,15,10};long long mm[2]={1,0};double ww[6]={0,0,10,130,65,60};
 G1Geometry g={cc,hh,mm,2,0,ww,0};
 double turns[2][3]={{0,1,0},{1e-4,0.999999995,0}};
 for(auto &tn:turns){
  OTYPE ox=50,oy=0.5,oz=5;double dx=1,dy=0,dz=0,t=0;bool turned=false;int last=-9;double len=0;
  for(int st=0;st<100;++st){
#if defined(TRAY)
   double b[4];G1RAY(ox,oy,oz,dx,dy,dz,t,&g,b);int m=int(b[2]);double ds=b[0];
#else
   double x=ox+dx*t,y=oy+dy*t,z=oz+dz*t;int m=g1_material(x,y,z,&g);double b[2];g1_boundary(x,y,z,dx,dy,dz,&g,b);double ds=b[0];
#endif
   bool hit=false;if(!turned && t+ds>=14-1e-6){ds=14-1e-6-t;hit=true;}
   if(m!=last){if(last!=-9)printf(" %d:%.6f",last,len);last=m;len=0;}len+=ds;
   if(hit){OTYPE nx=ox+OTYPE(dx)*(t+ds),ny=oy+OTYPE(dy)*(t+ds),nz=oz+OTYPE(dz)*(t+ds);ox=nx;oy=ny;oz=nz;t=0;dx=tn[0];dy=tn[1];dz=tn[2];turned=true;printf(" |turn");continue;}
#if defined(TRAY)
   t=b[3];
#else
   t+=ds+1e-6;
#endif
   if(b[1])break;}
  printf(" %d:%.6f\n",last,len);}
}
