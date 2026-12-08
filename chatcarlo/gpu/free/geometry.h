#ifndef CHATCARLO_FREE_GEOMETRY_H
#define CHATCARLO_FREE_GEOMETRY_H

// Rows are packed as doubles by the host. The background follows the objects.
struct FreeSolid {
    double center[3], half[3], kind, axis, material;
};
enum { FREE_BOX, FREE_CYLINDER, FREE_SPHERE };
struct FreeScene {
    FreeSolid world;
    const FreeSolid *objects;
    const double *rho;
    int count, background;
};

P5_FN int free_material(const FreeScene &scene, int object) {
    if (object < 0) return -1;
    return object == scene.count ? scene.background : int(scene.objects[object].material);
}

P5_FN bool free_planar(const FreeSolid &s, int axis) {
    return s.kind == FREE_BOX || (s.kind == FREE_CYLINDER && axis == int(s.axis));
}

P5_FN double free_radius(const FreeSolid &s) {
    return s.half[s.kind == FREE_CYLINDER ? (int(s.axis)+1)%3 : 0];
}

P5_FN double free_radial2(const FreeSolid &s, const double *p) {
    double r2 = 0.;
    for (int k=0; k<3; ++k) if (!free_planar(s,k)) {
        double x = p[k]-s.center[k];
        r2 += x*x;
    }
    return r2;
}

P5_FN bool free_contains(const FreeSolid &s, const double *p) {
    for (int k=0; k<3; ++k) if (free_planar(s,k) &&
        (p[k] < s.center[k]-s.half[k] || p[k] > s.center[k]+s.half[k])) return false;
    return s.kind == FREE_BOX || free_radial2(s,p) <= free_radius(s)*free_radius(s);
}

P5_FN int free_priority(int rank,int count) {
#if FREE_FAULT == 1
    return rank;
#else
    return count-1-rank;
#endif
}

P5_FN int free_locate(const FreeScene &scene, const double *p) {
    if (!free_contains(scene.world,p)) return -1;
    for (int rank=0;rank<scene.count;++rank) {
        int j=free_priority(rank,scene.count);
        if (free_contains(scene.objects[j],p)) return j;
    }
    return scene.count;
}

P5_FN double free_surface_distance(const FreeSolid &s, const double *p) {
    double outside2=0., inside=INFINITY;
    for (int k=0; k<3; ++k) if (free_planar(s,k)) {
        double excess=fabs(p[k]-s.center[k])-s.half[k];
        if (excess>0.) outside2+=excess*excess;
        else inside=p5_min(inside,-excess);
    }
    if (s.kind != FREE_BOX) {
        double excess=sqrt(free_radial2(s,p))-free_radius(s);
        if (excess>0.) outside2+=excess*excess;
        else inside=p5_min(inside,-excess);
    }
    return outside2>0. ? sqrt(outside2) : inside;
}

P5_FN double free_safety(const FreeScene &scene, const double *p) {
    double distance = free_surface_distance(scene.world,p);
    for (int rank=0;rank<scene.count;++rank) {
        int j=free_priority(rank,scene.count);
        const FreeSolid &s = scene.objects[j];
        distance = p5_min(distance,free_surface_distance(s,p));
        if (free_contains(s,p)) break;
    }
#if FREE_FAULT == 2
    distance *= 2.;
#endif
    return distance;
}

struct FreeInterval { double lo, hi; };

P5_FN FreeInterval free_interval(const FreeSolid &s, const double *p, const double *u) {
    FreeInterval t = {-INFINITY,INFINITY};
    for (int k=0; k<3; ++k) if (free_planar(s,k)) {
        double low = s.center[k]-s.half[k], high = s.center[k]+s.half[k];
        if (u[k] == 0.) {
            if (p[k]<low || p[k]>high) return {INFINITY,-INFINITY};
        } else {
            double a = (low-p[k])/u[k], b = (high-p[k])/u[k];
            t.lo = p5_max(t.lo,p5_min(a,b));
            t.hi = p5_min(t.hi,p5_max(a,b));
        }
    }
    if (s.kind == FREE_BOX) return t;
    double A=0., B=0., C=-free_radius(s)*free_radius(s);
    for (int k=0; k<3; ++k) if (!free_planar(s,k)) {
        double x = p[k]-s.center[k];
        A += u[k]*u[k]; B += x*u[k]; C += x*x;
    }
    if (A == 0.) {
        if (C > 0.) return {INFINITY,-INFINITY};
        return t;
    }
    double D = B*B-A*C;
    if (D <= 0.) return {INFINITY,-INFINITY}; // A tangent has no interior interval.
    double q = -B-(B>=0. ? sqrt(D) : -sqrt(D));
    double a = q/A, b = C/q;
    return {p5_max(t.lo,p5_min(a,b)),p5_min(t.hi,p5_max(a,b))};
}

constexpr double free_tie = 1e-12;
struct FreeFaces {
    int planes[3];  // Signed plane normals
    bool curved;
    double normal[3];
};

P5_FN FreeFaces free_faces(const FreeSolid &s, const double *p, const double *incident) {
    FreeFaces faces = {};
    for (int k=0; k<3; ++k) if (free_planar(s,k)) {
        double tol = free_tie*fabs(incident[k]) + 8.*2.220446049250313e-16*
            p5_max(1.,p5_max(fabs(p[k]),fabs(s.center[k])+s.half[k]));
        if (fabs(p[k]-(s.center[k]-s.half[k])) <= tol) faces.planes[k] = -1;
        if (fabs(p[k]-(s.center[k]+s.half[k])) <= tol) faces.planes[k] = 1;
    }
    if (s.kind != FREE_BOX) {
        double r = sqrt(free_radial2(s,p));
        faces.curved = fabs(r-free_radius(s)) <= free_tie+8.*2.220446049250313e-16*r;
        if (faces.curved)
            for (int k=0; k<3; ++k) if (!free_planar(s,k))
                faces.normal[k] = (p[k]-s.center[k])/r;
    }
    return faces;
}

P5_FN bool free_after(const FreeSolid &s, const double *p, const double *u,
                      const FreeFaces &faces, bool was_inside) {
    bool on_tangent = false;
    for (int k=0; k<3; ++k) if (free_planar(s,k)) {
        if (faces.planes[k]) {
            double dot = u[k]*faces.planes[k];
            if (dot > 0.) return false;
            if (dot == 0.) on_tangent = true;
        } else if (p[k] < s.center[k]-s.half[k] || p[k] > s.center[k]+s.half[k]) return false;
    }
    if (s.kind != FREE_BOX) {
        if (faces.curved) {
            double dot=0., transverse=0.;
            for (int k=0; k<3; ++k) if (!free_planar(s,k)) {
                dot += u[k]*faces.normal[k]; transverse += u[k]*u[k];
            }
            if (dot > 0. || (dot == 0. && transverse > 0.)) return false;
            if (transverse == 0.) on_tangent = true;
        } else if (free_radial2(s,p) > free_radius(s)*free_radius(s)) return false;
    }
    return !on_tangent || was_inside;
}

P5_FN int free_destination(const FreeScene &scene, const double *p, const double *u,
                            const double *incident, int old) {
    if (!free_after(scene.world,p,u,free_faces(scene.world,p,incident),true)) return -1;
    for (int rank=0;rank<scene.count;++rank) {
        int j=free_priority(rank,scene.count);
        const FreeSolid &s = scene.objects[j];
        if (free_after(s,p,u,free_faces(s,p,incident),j==old)) return j;
    }
    return scene.count;
}

struct FreeHit {
    double distance;
    int next, surface;
    // The point and incident direction index the simultaneous face set.
    // Enumerating by solid avoids a fixed-capacity list of overlapping faces.
    double point[3], incident[3];
};

P5_FN FreeHit free_boundary(const FreeScene &scene, const double *p, const double *u) {
    FreeInterval world = free_interval(scene.world,p,u);
    FreeHit hit = {p5_max(0.,world.hi),-1,2*scene.count};
    for (int k=0;k<3;++k) hit.incident[k]=u[k];
    if (hit.distance == 0.) {
        for (int k=0;k<3;++k) hit.point[k]=p[k];
        return hit;
    }
    int initial = free_destination(scene,p,u,u,free_locate(scene,p));
    int material = free_material(scene,initial);
    for (int rank=0;rank<scene.count;++rank) {
        int j=free_priority(rank,scene.count);
        FreeInterval t = free_interval(scene.objects[j],p,u);
        if (t.hi-t.lo <= free_tie) continue;
        double endpoints[2] = {t.lo,t.hi};
        for (int k=0; k<2; ++k) {
            double x = endpoints[k];
            if (x <= free_tie || x >= hit.distance-free_tie) continue;
            double at[3] = {p[0]+x*u[0],p[1]+x*u[1],p[2]+x*u[2]};
            int next = free_destination(scene,at,u,u,initial);
            if (free_material(scene,next) != material) {hit.distance=x;hit.next=next;hit.surface=2*j+k;}
        }
    }
    for (int k=0;k<3;++k) hit.point[k]=p[k]+hit.distance*u[k];
    return hit;
}

P5_FN FreeHit free_step_boundary(const FreeScene &scene, const double *p, const double *u,
                                 double physical, int method) {
    if (method == 2 && physical + 1e-9 + physical*1e-12 < free_safety(scene,p))
        return {INFINITY,-1,-1};
    return free_boundary(scene,p,u);
}

P5_FN void free_snap_solid(const FreeSolid &s, double *p, const FreeFaces &faces) {
    if (faces.curved) {
        double r = free_radius(s);
        for (int k=0; k<3; ++k) if (!free_planar(s,k)) p[k] = s.center[k]+r*faces.normal[k];
    }
    for (int k=0; k<3; ++k) if (faces.planes[k])
        p[k] = s.center[k]+faces.planes[k]*s.half[k];
}

P5_FN FreeFaces free_hit_faces(const FreeSolid &s, const FreeHit &hit) {
    return free_faces(s,hit.point,hit.incident);
}

P5_FN int free_hit_destination(const FreeScene &scene, const FreeHit &hit, const double *u, int old) {
    if (!free_after(scene.world,hit.point,u,free_hit_faces(scene.world,hit),true)) return -1;
    for (int rank=0;rank<scene.count;++rank) {
        int j=free_priority(rank,scene.count);
        const FreeSolid &s=scene.objects[j];
        if (free_after(s,hit.point,u,free_hit_faces(s,hit),j==old)) return j;
    }
    return scene.count;
}

P5_FN void free_snap(const FreeScene &scene, const FreeHit &hit, double *p) {
    const FreeSolid &s=hit.next<0 ? scene.world : scene.objects[hit.surface/2];
    free_snap_solid(s,p,free_hit_faces(s,hit));
}

#endif
