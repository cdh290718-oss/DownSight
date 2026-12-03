"""Verify the restored processing against the archived five-second standing run."""
from pathlib import Path

import numpy as np

from rerender import RUN, ROOT, floor_tracks, stabilize_torso, standing_track
from rerender import torso, floor, src, model_rot, rotvec, read, write


def main():
    torso.old.arm_job.early.torch.set_num_threads(1)
    with np.load(torso.old.OUT/'smoothed_pose.npz') as z:
        pose, roots, t, betas = [z[k] for k in ('pose','global0','pts','betas')]
    model,_ = src.v3.ref.common.setup_model()
    layer = model.layer['neutral'].eval()
    rest = (layer.J_regressor@layer.v_template).numpy()
    parents = layer.parents.numpy()
    patches = np.asarray(read(floor.PATCHES)['neutral_sole_vertex_patches'])
    bases, origins, axes = floor_tracks(layer,pose,roots,torso.heading(t),betas,patches,floor.floor_frame)
    stage = stabilize_torso(pose,model_rot(roots),bases,axes,rest,parents)
    body, root, _, index = standing_track(layer,stage,roots,bases,origins,rest,parents,betas,patches)
    study = ROOT/'runs/2026-12-02_video003_standing_gesture'
    reference = read(study/'evidence/motion.json')['reference_index']
    with np.load(torso.OUT/'pose.npz') as chest, np.load(ROOT/'outputs/video003_standing_gesture/standing_pose.npz') as old:
        errors = dict(chest_pose_max_rad=float(abs(stage-chest['pose']).max()),
                      standing_rotation_max_rad=float(abs(body[:,:22]-old['pose'][:,:22]).max()),
                      root_max_rad=float(abs(rotvec(root)-old['global0']).max()))
    assert max(errors.values())<1e-5 and index==reference
    write(RUN/'evidence/reference.json',dict(**errors,frames=len(t),reference_frame=index,
                                            archived_reference_frame=reference,exit_status=0))


if __name__=='__main__':
    main()
