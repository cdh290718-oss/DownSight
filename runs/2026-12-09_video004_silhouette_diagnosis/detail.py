"""Trace representative excessive wrist rotations through the delivered stages."""
import cv2
import numpy as np

from audit import OUT, SIDES, floor, presentation_track, ref, source, src, torso, wrist_width


def wrist_panel(vertices, faces, joints, side, title):
    wrist = joints[20+side]
    along = torso.unit(joints[18+side]-wrist)
    across = torso.unit(np.cross(along, np.eye(3)[np.argmin(abs(along))]))
    basis = np.stack([across, along, np.cross(across, along)]).T
    return draw_in_view(vertices, faces, wrist, basis, title), basis


def draw_in_view(vertices, faces, center, basis, title):
    v = (vertices-center)@basis
    screen = 1350*v[:, :2]*np.array([1,-1])+[190,139]
    n = np.cross(v[faces[:,1]]-v[faces[:,0]], v[faces[:,2]]-v[faces[:,0]])
    n /= np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-12)
    base = np.clip(159+72*(n@np.array([-.28,.57,.77])),94,226).astype(int)
    image = np.full((300,380,3),246,np.uint8)
    depth = v[faces,2].mean(axis=1)
    for f in np.argsort(depth):
        cv2.fillConvexPoly(image,np.rint(16*screen[faces[f]]).astype(np.int32),(int(base[f]),)*3,
                           lineType=cv2.LINE_AA,shift=4)
    y = round(139-1350*.010)
    cv2.line(image,(12,y),(368,y),(140,125,92),1,cv2.LINE_AA)
    cv2.putText(image,'Section 10 mm towards elbow',(14,280),cv2.FONT_HERSHEY_SIMPLEX,.47,(60,60,60),1,cv2.LINE_AA)
    image[:32] = 33
    cv2.putText(image,title,(12,22),cv2.FONT_HERSHEY_SIMPLEX,.53,(246,246,246),1,cv2.LINE_AA)
    return image


def main():
    cv2.setNumThreads(1)
    torso.old.arm_job.early.torch.set_num_threads(1)
    rows = source.read(source.WORK/'all/evidence/frames.json')
    data = source.read(OUT/'measurements.json')
    poses, roots, headings, betas, _ = source.load_track(rows)
    model, _ = src.v3.ref.common.setup_model()
    layer = model.layer['neutral'].eval()
    faces = np.asarray(model.face, np.int32)
    rest = (layer.J_regressor@layer.v_template).numpy()
    parents = layer.parents.numpy()
    patches = np.asarray(source.read(floor.PATCHES)['neutral_sole_vertex_patches'])
    t = np.asarray([r['pts_s'] for r in rows])
    smooth, smooth_root, stable, standing, standing_roots, final, final_roots, *_ = presentation_track(
        layer, poses, roots, headings, betas, t, patches, rest, parents)
    details, panels = {}, []
    weights = layer.lbs_weights.numpy()
    forearm = [faces[weights[faces][:, :, [18+i, 20+i]].sum(axis=2).mean(axis=1) >= .65] for i in range(2)]
    for side, name in enumerate(SIDES):
        key = data['wrist'][name]['extreme']['frame']
        i = next(i for i,r in enumerate(rows) if r['pair']==key)
        stages = dict(v9h=poses[i], filter_45ms=smooth[i], torso_reach=stable[i],
                      standing=standing[i], filter_60ms=final[i])
        details[name] = dict(frame=key, seconds=float(t[i]), angle_deg={
            label:float(np.rad2deg(np.linalg.norm(pose[19+side]))) for label,pose in stages.items()})
        pack = dict(global0=ref.rotvec(final_roots[i]),betas=betas)
        v,j = src.mesh(layer, final[i], pack)
        controlled = final[i].copy()
        controlled[19:21] = 0.
        control_v,control_j = src.mesh(layer, controlled, pack)
        width = wrist_width(v,j,forearm)[side]
        width0 = wrist_width(control_v,control_j,forearm)[side]
        assert abs(width-data['wrist'][name]['extreme']['width_final_mm'][side]) < .001
        assert abs(width0-data['wrist'][name]['extreme']['width_zero_wrist_mm'][side]) < .001
        arm = [18+side,20+side]+list(range(25+15*side,40+15*side))
        arm_faces = faces[weights[faces][:,:,arm].sum(axis=2).mean(axis=1)>=.66]
        panel,basis = wrist_panel(v,arm_faces,j,side,f'{t[i]:.2f}s  {name}  Delivered  {width:.1f} mm')
        control = draw_in_view(control_v,arm_faces,control_j[20+side],basis,f'Both wrist rotations zeroed  {width0:.1f} mm')
        panels.append(np.hstack([panel,control]))
    series = source.read(OUT/'frames.json')['wrists']
    for i,side in enumerate(SIDES):
        thin = [r for r in series if r['width_final_mm'][i]/r['width_zero_wrist_mm'][i]<.75]
        details[side].update(thin_frames=len(thin), thin_with_wilor=sum(side in r['matched'] for r in thin),
          thin_above_100_degrees=sum(r['angle_final_deg'][i]>100 for r in thin),
          thin_after_smoothing_only=sum(r['width_raw_mm'][i]/r['width_zero_wrist_mm'][i]>=.75 for r in thin))
    assert cv2.imwrite(str(OUT/'wrist_comparison.jpg'),np.vstack(panels))
    source.write(OUT/'wrist_stages.json',details)
    print(details,flush=True)


if __name__ == '__main__':
    main()
