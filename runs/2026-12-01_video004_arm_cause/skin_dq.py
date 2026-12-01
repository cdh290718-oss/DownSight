"""Compare linear blend with dual-quaternion skinning under the exact same joint rotations."""
import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from diagnose import Context,save,shoulder_metrics,render_states
from geometry_terms import as_t
from egosmplx_pipeline.io import write
from sample import RESULTS


def multiply(a,b):
    x,s = a[...,:3],a[...,3:]
    y,t = b[...,:3],b[...,3:]
    return np.concatenate((s*y+t*x+np.cross(x,y),s*t-(x*y).sum(-1,keepdims=True)),axis=-1)


def dual_skin(vertices,world,translations,weights):
    q = Rotation.from_matrix(world).as_quat()
    trans_q = np.column_stack((translations,np.zeros(len(translations))))
    dual = .5*multiply(trans_q,q)
    # Opposite quaternion signs encode the same transformation. Align the
    # influencing rotations against the strongest bone for each vertex.
    direction = np.where(q[weights.argmax(1)]@q.T<0.,-1.,1.)
    mixing = weights*direction
    real = mixing@q
    norm = np.linalg.norm(real,axis=1,keepdims=True)
    assert (norm>1e-8).all()
    real /= norm
    blended_dual = (mixing@dual)/norm
    blended_dual -= real*(blended_dual*real).sum(-1,keepdims=True)
    conjugate = real * [-1.,-1.,-1.,1.]
    tr = 2*multiply(blended_dual,conjugate)[:,:3]
    return Rotation.from_quat(real).apply(vertices)+tr


def main():
    cv2.setNumThreads(1)
    ctx = Context()
    standard,joints,local,world = ctx.state
    model = ctx.mesh
    posed = model.template+((local[1:]-model.eye).reshape(-1)@model.correctives).reshape(-1,3)
    world_mat = world.numpy()
    translations = (joints-(world@model.rest[:,:,None]).squeeze(-1)).numpy()
    weights = model.weights.numpy()
    p = posed.numpy()
    np.testing.assert_allclose(weights.sum(1),1.,atol=3e-6)
    dominant = weights.argmax(1)
    onehot = np.eye(len(world))[dominant]
    actual = dual_skin(p,world_mat,translations,onehot)
    reference = (world_mat[dominant]@p[...,None])[:,:,0]+translations[dominant]
    error = float(abs(actual-reference).max())
    assert error<1e-12
    verts = dual_skin(p,world_mat,translations,weights)
    state = as_t(verts),joints,local,world
    visual = {'Same pose | standard LBS':(standard.numpy(),joints.numpy()),
              'Same pose | DQ blending':(verts,joints.numpy())}
    result = shoulder_metrics(ctx,state)
    baseline = shoulder_metrics(ctx,ctx.state)
    image = save('same_rotations_lbs_vs_dq',render_states(ctx,visual,False))
    write(RESULTS/'evidence/skin_dq.json',dict(standard=baseline,dq=result,single_bone_max_error_m=error,
           max_mesh_shift_mm=float(np.linalg.norm(verts-standard.numpy(),axis=1).max()*1000),
           identical_joint_matrices_and_centers=True,asset=image,exit_status=0))
    print('Compared LBS and DQ at the original joint rotations',flush=True)


if __name__=='__main__':
    main()
