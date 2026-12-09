"""Reconstruct the Video 004 stages and measure torso contours and wrist sections."""
from pathlib import Path
import sys

import cv2
import numpy as np

RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[1]
sys.path.insert(0, str(RUN.parent/'2026-12-08_video004_v9h_smoother'))
import presentation as source

ref = source.ref
torso, floor, src = ref.torso, ref.floor, ref.src
OUT = ROOT/'outputs/video004_silhouette_diagnosis_20261209'
SAMPLES = (0, 280, 480, 595, 710, 960, 1190, 1399)
SIDES = ('left', 'right')
DIRECTIONS = np.column_stack((np.cos(np.deg2rad(np.arange(180))),
                              np.sin(np.deg2rad(np.arange(180)))))


def close_to_floor(verts, patches, target):
    shift = np.zeros(3)
    shift[[0, 2]] = target - verts[patches].mean(axis=(0, 1, 2))[[0, 2]]
    shift[1] = -verts[:, 1].min()
    return verts + shift


def prominence(verts, joints, rotations, regions):
    return [float(np.percentile((verts[regions[name]]-joints[j]) @ rotations[j, :, 2], 95)*1000)
            for name, j in (('chest', 9), ('abdomen', 3))]


def wrist_width(verts, joints, forearm_faces):
    widths = []
    for i, faces in enumerate(forearm_faces):
        center = joints[20+i]
        axis = torso.unit(joints[18+i]-center)
        origin = center + .010*axis
        triangles = verts[faces]
        distances = (triangles-origin) @ axis
        sample = []
        for a, b in ((0, 1), (1, 2), (2, 0)):
            keep = (distances[:, a] < 0) != (distances[:, b] < 0)
            d = distances[keep]
            v = triangles[keep]
            weight = d[:, a] / (d[:, a]-d[:, b])
            points = v[:, a] + weight[:, None]*(v[:, b]-v[:, a])
            sample.append(points[np.linalg.norm(points-origin, axis=1)<.055])
        points = np.concatenate(sample)
        assert len(points) >= 3
        first = torso.unit(np.cross(axis, np.eye(3)[np.argmin(abs(axis))]))
        plane = (points-origin) @ np.stack([first, np.cross(axis, first)]).T
        widths.append(float(np.ptp(plane@DIRECTIONS.T, axis=0).min()*1000))
    return widths


def presentation_track(layer, poses, roots, headings, betas, t, patches, rest, parents):
    means = layer.pose_mean.numpy().reshape(-1, 3)[25:]
    smooth, smooth_root, view, *_ = torso.old.smooth_poses(
        poses, roots, headings, parents, means, torso.old.time_weights(t))
    bases, origins, axes = ref.floor_tracks(layer, smooth, smooth_root, view, betas, patches, floor.floor_frame)
    stable = ref.stabilize_torso(smooth, ref.model_rot(smooth_root), bases, axes, rest, parents)
    standing, standing_roots, target, representative = ref.standing_track(
        layer, stable, smooth_root, bases, origins, rest, parents, betas, patches)
    final, final_roots = ref.post_filter(standing, standing_roots, standing_roots, parents, means, t, .060)
    return smooth, smooth_root, stable, standing, standing_roots, final, final_roots, target, bases, origins, representative


def main():
    torso.old.arm_job.early.torch.set_num_threads(1)
    cv2.setNumThreads(1)
    floor.SCALE = 225
    rows = source.read(source.WORK/'all/evidence/frames.json')
    poses, roots, headings, betas, statuses = source.load_track(rows)
    assert len(rows) == 1400 and not np.any(betas)
    model, _ = src.v3.ref.common.setup_model()
    layer = model.layer['neutral'].eval()
    male = model.layer['male'].eval()
    faces = np.asarray(model.face, np.int32)
    assert np.array_equal(faces, male.faces)
    neutral_template = layer.v_template.numpy()
    male_template = male.v_template.numpy()
    parents = layer.parents.numpy()
    rest = (layer.J_regressor@layer.v_template).numpy()
    male_rest = (male.J_regressor@male.v_template).numpy()
    regions = torso.chest_abdomen(neutral_template, rest)
    ident = np.repeat(np.eye(3)[None], 22, axis=0)
    patches = np.asarray(source.read(floor.PATCHES)['neutral_sole_vertex_patches'])
    weights = layer.lbs_weights.numpy()
    forearm = [faces[weights[faces][:, :, [18+i, 20+i]].sum(axis=2).mean(axis=1) >= .65] for i in range(2)]
    rest_depth = dict(neutral=prominence(neutral_template, rest, ident, regions),
                      male=prominence(male_template, male_rest, ident, regions))
    print('Reference template prominence', rest_depth, flush=True)

    t = np.asarray([r['pts_s'] for r in rows])
    stages = presentation_track(layer, poses, roots, headings, betas, t, patches, rest, parents)
    smooth, smooth_root, stable, standing, standing_roots, final, final_roots, target, bases, origins, representative = stages
    assert rows[representative]['pair'] == source.read(source.WORK/'rendered.json')['standing_reference']
    print('Reconstructed both temporal stages', flush=True)

    depth_raw = []
    depth_final = []
    wrists = []
    selected_panels = []
    sample_checks = {}
    raw_roots, final_vec = ref.rotvec(roots), ref.rotvec(final_roots)
    for i, row in enumerate(rows):
        key = row['pair']
        raw_pose = poses[i].copy()
        raw_pose[21] = 0
        raw_pack = dict(global0=raw_roots[i], betas=betas)
        final_pack = dict(global0=final_vec[i], betas=betas)
        raw_v, raw_j = src.mesh(layer, raw_pose, raw_pack)
        final_v, final_j = src.mesh(layer, final[i], final_pack)
        raw_world = torso.fk(ref.model_rot(raw_pose[:21]), roots[i], rest, parents)[0]
        final_world = torso.fk(ref.model_rot(final[i, :21]), final_roots[i], rest, parents)[0]
        depth_raw.append(prominence(raw_v, raw_j, raw_world, regions))
        depth_final.append(prominence(final_v, final_j, final_world, regions))
        isolated = final[i].copy()
        isolated[19:21] = 0.
        zero_v, zero_j = src.mesh(layer, isolated, final_pack)
        assert np.max(abs(final_j[:22]-zero_j[:22])) < 1e-6
        receipt = source.read(source.WORK/f'b{i//20*20:04d}'/'poses'/(key+'.json'))
        wrists.append(dict(frame=key, seconds=float(t[i]), status=statuses[i], matched=receipt['matched_hands'],
            angle_raw_deg=np.rad2deg(np.linalg.norm(raw_pose[19:21], axis=1)).tolist(),
            angle_final_deg=np.rad2deg(np.linalg.norm(final[i, 19:21], axis=1)).tolist(),
            width_raw_mm=wrist_width(raw_v, raw_j, forearm),
            width_final_mm=wrist_width(final_v, final_j, forearm),
            width_zero_wrist_mm=wrist_width(zero_v, zero_j, forearm)))
        if i in SAMPLES:
            displayed = close_to_floor(final_v, patches, target)
            production = torso.render_panel(displayed, faces, patches, 'Standing gesture')
            okay, jpg = cv2.imencode('.jpg', production, [cv2.IMWRITE_JPEG_QUALITY, 94])
            assert okay and jpg.tobytes() == (source.WORK/'frames'/(key+'.jpg')).read_bytes()
            male_v, male_j = src.mesh(male, final[i], final_pack)
            male_rot = torso.fk(ref.model_rot(final[i, :21]), final_roots[i], male_rest, parents)[0]
            sample_checks[key] = dict(exact_archived_render=True,
                raw=depth_raw[-1], final=depth_final[-1],
                male_same_pose=prominence(male_v, male_j, male_rot, regions))
            raw_display = close_to_floor((raw_v-origins[i])@bases[i], patches, target)
            names = (f'{t[i]:.2f}s  v9h pose', 'Delivered neutral', 'Male template, same pose')
            positions = (raw_display, displayed, close_to_floor(male_v, patches, target))
            panels = [torso.render_panel(v, faces, patches, name)[:, floor.W:]
                      for v,name in zip(positions,names)]
            selected_panels.append(np.hstack(panels))
        if (i+1)%200 == 0:
            print('Measured', i+1, flush=True)
    sections = np.asarray([[r[k] for k in ('angle_raw_deg','angle_final_deg','width_raw_mm',
                                         'width_final_mm','width_zero_wrist_mm')] for r in wrists])
    summary = {}
    for i, side in enumerate(SIDES):
        angles, width, control = sections[:, 1, i], sections[:, 3, i], sections[:, 4, i]
        ratio = width/control
        summary[side] = dict(median_width_mm=float(np.median(width)),
            min_width_mm=float(width.min()), p05_width_mm=float(np.percentile(width,5)),
            control_median_width_mm=float(np.median(control)),
            lost_over_quarter=sum(ratio < .75).item(), lost_over_half=sum(ratio < .5).item(),
            raw_lost_over_quarter=sum(sections[:, 2, i]/control < .75).item(),
            angle_to_squeeze_corr=float(np.corrcoef(angles,1-ratio)[0, 1]),
            extreme=wrists[int(np.argmin(ratio))])
    summary['any_wrist_lost_over_quarter'] = int(np.any(sections[:, 3]/sections[:, 4]<.75,axis=1).sum())
    depth = dict(neutral_template=rest_depth['neutral'], male_template=rest_depth['male'],
                 raw_median=np.median(depth_raw,axis=0).tolist(), final_median=np.median(depth_final,axis=0).tolist(),
                 median_paired_delta=np.median(np.asarray(depth_final)-depth_raw,axis=0).tolist(),
                 raw_span=np.ptp(np.percentile(depth_raw,[5,95],axis=0),axis=0).tolist(),
                 final_span=np.ptp(np.percentile(depth_final,[5,95],axis=0),axis=0).tolist())
    source.write(OUT/'measurements.json', dict(frame_count=len(rows), beta=betas.tolist(),
        torso_depth_mm=depth, sample_torso_depth_mm=sample_checks, wrist=summary, exit_status=0))
    source.write(OUT/'frames.json', dict(raw_torso_mm=depth_raw, final_torso_mm=depth_final, wrists=wrists))
    for i, panel in enumerate(selected_panels):
        assert cv2.imwrite(str(OUT/f'side_comparison_f{SAMPLES[i]:04d}.jpg'), panel)
    print('Finished diagnostics', flush=True)


if __name__ == '__main__':
    main()
