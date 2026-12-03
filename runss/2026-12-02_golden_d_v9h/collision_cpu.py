"""Sweep-and-prune broad phase; retain the reference NumPy narrow phase and pair order."""
import numpy as np
from numba import njit
from inspect_obj import cuts


@njit(cache=True)
def overlapping(lo, hi, faces, order, axis):
    y,z = (axis+1)%3,(axis+2)%3
    pairs = [(-1,-1)]
    for i in range(len(order)):
        a = order[i]
        for j in range(i+1,len(order)):
            b = order[j]
            if lo[b,axis]>hi[a,axis]:
                break
            if lo[a,y]>hi[b,y] or lo[b,y]>hi[a,y] or lo[a,z]>hi[b,z] or lo[b,z]>hi[a,z]:
                continue
            shared = False
            for u in faces[a]:
                for v in faces[b]:
                    if u==v:
                        shared = True
            if not shared:
                pairs.append((min(a,b),max(a,b)))
    return pairs[1:]


def intersections(vertices, faces):
    triangles = vertices[faces]
    lo, hi = triangles.min(1), triangles.max(1)
    axis = int(np.argmax(np.ptp(lo,axis=0)/np.maximum((hi-lo).mean(0),1e-8)))
    pairs = np.asarray(overlapping(lo,hi,faces,np.argsort(lo[:,axis]),axis),dtype=np.int64).reshape(-1,2)
    left,right = pairs.T
    a,b = triangles[left],triangles[right]
    hits = pairs[cuts(a,b)|cuts(b,a)]
    return hits[np.lexsort((hits[:,1],hits[:,0]))]
