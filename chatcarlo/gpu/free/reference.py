"""Independent NumPy interval/midpoint oracle for B0 geometry."""
import numpy as np

from . import material_id


def contains(solid, points):
    local = points-np.asarray(solid.center)
    half = np.asarray(solid.half)
    if solid.kind == 'box':
        return np.all(np.abs(local) <= half, axis=-1)
    if solid.kind == 'sphere':
        return np.linalg.norm(local, axis=-1) <= half[0]
    transverse = [j for j in range(3) if j != solid.axis]
    return ((np.abs(local[..., solid.axis]) <= half[solid.axis]) &
            (np.linalg.norm(local[..., transverse], axis=-1) <= half[transverse[0]]))


def locate(scene, points):
    points = np.asarray(points)
    material = np.full(points.shape[:-1], scene.background, dtype=int)
    object_id = np.full_like(material, scene.count)
    for j, solid in enumerate(scene.objects):
        inside = contains(solid, points)
        object_id[inside], material[inside] = j, material_id(solid.material)
    outside = ~contains(scene.world, points)
    object_id[outside] = material[outside] = -1
    return object_id, material


def interval(solid, points, directions):
    local = points-np.asarray(solid.center)
    lower, upper = np.full(len(points), -np.inf), np.full(len(points), np.inf)
    for j in range(3):
        if solid.kind != 'box' and (solid.kind != 'cylinder' or j != solid.axis):
            continue
        x, u, half = local[:, j], directions[:, j], solid.half[j]
        with np.errstate(divide='ignore', invalid='ignore'):
            a, b = (-half-x)/u, (half-x)/u
        parallel = u == 0.
        outside = np.abs(x) > half
        lower = np.maximum(lower, np.where(parallel, np.where(outside, np.inf, -np.inf), np.minimum(a, b)))
        upper = np.minimum(upper, np.where(parallel, np.where(outside, -np.inf, np.inf), np.maximum(a, b)))
    if solid.kind != 'box':
        axes = [j for j in range(3) if solid.kind == 'sphere' or j != solid.axis]
        x, u, r = local[:, axes], directions[:, axes], solid.half[axes[0]]
        u2 = (u*u).sum(axis=1)
        with np.errstate(divide='ignore', invalid='ignore'):
            middle = -(x*u).sum(axis=1)/u2
            closest = x+middle[:, None]*u
            residual = r*r-(closest*closest).sum(axis=1)
            spread = np.sqrt(residual/u2)
        parallel = u2 == 0.
        outside = (x*x).sum(axis=1) > r*r
        miss = residual <= 0.
        lower = np.maximum(lower, np.where(parallel, np.where(outside, np.inf, -np.inf),
                                          np.where(miss, np.inf, middle-spread)))
        upper = np.minimum(upper, np.where(parallel, np.where(outside, -np.inf, np.inf),
                                          np.where(miss, -np.inf, middle+spread)))
    return np.stack((lower, upper), axis=1)


def boundary(scene, points, directions):
    points, directions = np.asarray(points), np.asarray(directions)
    end = interval(scene.world, points, directions)[:, 1]
    edges = [end]
    for solid in scene.objects:
        bounds = interval(solid, points, directions)
        valid = (bounds[:, 0]<bounds[:, 1])[:, None] & (bounds>0.) & (bounds<end[:, None])
        edges.extend(np.where(valid, bounds, end[:, None]).T)
    edges = np.sort(np.stack(edges, axis=1), axis=1)
    # Keep the first endpoint in each simultaneous group. Query the midpoint
    # of the following open interval, or the outside world at the final wall.
    right = np.broadcast_to(end[:, None], edges.shape).copy()
    for j in range(edges.shape[1]-2, -1, -1):
        right[:, j] = np.where(edges[:, j+1]-edges[:, j]>1e-12, edges[:, j+1], right[:, j+1])
    interior = right > edges
    mid = (edges+right)*.5
    _, after = locate(scene, points[:, None, :]+mid[:, :, None]*directions[:, None, :])
    after[~interior] = -1
    _, initial = locate(scene, points)
    index = np.argmax(after != initial[:, None], axis=1)
    row = np.arange(len(points))
    return edges[row, index], after[row, index]
