#include "g1_cpu.cpp"
#include <cstdio>
#include <cmath>
// One case: boxes + a ray; walk boundaries only (no physics), print merged material segments.
struct Case{const char *name;int nb;double c[9],h[9];long long m[3];double r[6];};
int main(){
 double world[6]={0,0,10,65,65,60};
 double s=sqrt(1-1e-4),s3=sqrt(1-1e-6),q=1/sqrt(2.);
 Case cs[]={
  {"graze_0.01",1,{32,0,10},{32,30,10},{1},{63.99,0,5,0.01,s,0}},
  {"graze_0.001",1,{32,0,10},{32,30,10},{1},{63.999,0,5,0.001,s3,0}},
  {"gap_3e-5",2,{-10.0000075,0,10,10.0000075,0,10},{9.99999,10,10,9.99999,10,10},{1,1},{-25,0,5,1,0,0}},
  {"overlap_later_wins",2,{-5,0,10,10,0,10},{15,10,10,10,10,10},{1,0},{-25,0,5,1,0,0}},
  {"corner",1,{0,0,10},{10,10,10},{1},{-20,-20,5,q,q,0}},
  {"source_1e-4",1,{0,0,10},{15,15,10},{1},{1,2,-1e-4,0,0,1}},
  {"along_face",1,{0,0,10},{15,15,10},{1},{-25,15,5,1,0,0}},
  {"oblique_far",1,{40,40,40},{20,20,20},{1},{-60,-50,-45,0.6,0.64,0.48}},
 };
 for(auto &k:cs){double cc[9],hh[9];for(int i=0;i<9;++i){cc[i]=k.c[i];hh[i]=k.h[i];}
  long long mm[3]={k.m[0],k.m[1],k.m[2]};double ww[6];for(int i=0;i<6;++i)ww[i]=world[i];
  G1Geometry g={cc,hh,mm,k.nb,0,ww,0};
  double x=k.r[0],y=k.r[1],z=k.r[2],dx=k.r[3],dy=k.r[4],dz=k.r[5];
  int last=-9;double len=0;printf("%s:",k.name);int skip=-1;(void)skip;
  for(int st=0;st<200;++st){int m=g1_material(x,y,z,&g);
#ifdef SNAP
   double b[5];g1_boundary_snap(x,y,z,dx,dy,dz,&g,skip,b);
#else
   double b[2];g1_boundary(x,y,z,dx,dy,dz,&g,b);
#endif
   if(m!=last){if(last!=-9)printf(" %d:%.5f",last,len);last=m;len=0;}len+=b[0];
   x+=dx*b[0];y+=dy*b[0];z+=dz*b[0];
#ifdef SNAP
   g1_snap(&x,&y,&z,dx,dy,dz,b,&g);skip=int(b[2]);
#else
   x+=dx*NUDGE;y+=dy*NUDGE;z+=dz*NUDGE;
#endif
   if(b[1])break;if(st==199)printf(" STUCK");}
  printf(" %d:%.5f\n",last,len);}
}
