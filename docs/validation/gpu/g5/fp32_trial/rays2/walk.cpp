#include "g1_cpu.cpp"
#include <cstdio>
#include <cmath>
// Boundary-only walk (no physics). tc>0: collide after travelling tc in total, then reverse direction.
struct Case{const char *name;int nb;double c[9],h[9];long long m[3];double r[6];double tc;double world[6];};
int main(){
 double s=sqrt(1-1e-4),s3=sqrt(1-1e-6),q=1/sqrt(2.);
 Case cs[]={
  {"graze_0.01",1,{32,0,10},{32,30,10},{1},{63.99,0,5,0.01,s,0},0,{0,0,10,65,65,60}},
  {"graze_0.001",1,{32,0,10},{32,30,10},{1},{63.999,0,5,0.001,s3,0},0,{0,0,10,65,65,60}},
  {"gap_3e-5",2,{-10.0000075,0,10,10.0000075,0,10},{9.99999,10,10,9.99999,10,10},{1,1},{-25,0,5,1,0,0},0,{0,0,10,65,65,60}},
  {"gap_1e-4",2,{-10.00005,0,10,10.00005,0,10},{10,10,10,10,10,10},{1,1},{-25,0,5,1,0,0},0,{0,0,10,65,65,60}},
  {"overlap_later_wins",2,{-5,0,10,10,0,10},{15,10,10,10,10,10},{1,0},{-25,0,5,1,0,0},0,{0,0,10,65,65,60}},
  {"corner_into",1,{0,0,10},{10,10,10},{1},{-20,-20,5,q,q,0},0,{0,0,10,65,65,60}},
  {"corner_touch",1,{5,5,5},{5,5,5},{1},{-3,4,5,0.6,-0.8,0},0,{5,5,5,55,55,55}},
  {"source_1e-4",1,{0,0,10},{15,15,10},{1},{1,2,-1e-4,0,0,1},0,{0,0,10,65,65,60}},
  {"along_face",1,{0,0,10},{15,15,10},{1},{-25,15,5,1,0,0},0,{0,0,10,65,65,60}},
  {"oblique_far",1,{40,40,40},{20,20,20},{1},{-60,-50,-45,0.6,0.64,0.48},0,{0,0,10,65,65,60}},
  {"collide_1e-6_before_face_reverse",1,{96,0,10},{32,30,10},{1},{63,0,5,1,0,0},0.999999,{0,0,10,125,65,60}},
 };
 for(auto &k:cs){double cc[9],hh[9];for(int i=0;i<9;++i){cc[i]=k.c[i];hh[i]=k.h[i];}
  long long mm[3]={k.m[0],k.m[1],k.m[2]};double ww[6];for(int i=0;i<6;++i)ww[i]=k.world[i];
  G1Geometry g={cc,hh,mm,k.nb,0,ww,0};
  double x=k.r[0],y=k.r[1],z=k.r[2],dx=k.r[3],dy=k.r[4],dz=k.r[5];
  int last=-9;double len=0,total=0;bool collided=k.tc<=0;printf("%-34s",k.name);int skip=-1;(void)skip;
  double ox=x,oy=y,oz=z,tt=0;(void)ox;(void)oy;(void)oz;(void)tt;
  for(int st=0;st<200;++st){
#if defined(TRAY)
   double b[4];g1_ray(ox,oy,oz,dx,dy,dz,tt,&g,b);int m=int(b[2]);
#elif defined(SNAP)
   int m=g1_material(x,y,z,&g);double b[5];g1_boundary_snap(x,y,z,dx,dy,dz,&g,skip,b);
#else
   int m=g1_material(x,y,z,&g);double b[2];g1_boundary(x,y,z,dx,dy,dz,&g,b);
#endif
   double ds=b[0];bool hit=false;if(!collided && total+ds>=k.tc){ds=k.tc-total;hit=true;}
   if(m!=last){if(last!=-9)printf(" %d:%.6f",last,len);last=m;len=0;}len+=ds;total+=ds;
#if defined(TRAY)
   tt=hit?tt+ds:b[3];x=ox+dx*tt;y=oy+dy*tt;z=oz+dz*tt;
#else
   x+=dx*ds;y+=dy*ds;z+=dz*ds;
#endif
   if(hit){collided=true;dx=-dx;dy=-dy;dz=-dz;printf(" |rev");
#if defined(TRAY)
    ox=x;oy=y;oz=z;tt=0;
#elif defined(SNAP)
    skip=-1;
#endif
    continue;}
#if defined(SNAP)
   g1_snap(&x,&y,&z,dx,dy,dz,b,&g);skip=int(b[2]);
#elif !defined(TRAY)
   x+=dx*NUDGE;y+=dy*NUDGE;z+=dz*NUDGE;
#endif
   if(b[1])break;if(st==199)printf(" STUCK");}
  printf(" %d:%.6f\n",last,len);}
}
