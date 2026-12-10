"""Compare the two complete 90-frame body fits before hand and shoulder selection."""
import argparse
import os
from pathlib import Path
import sys

import cv2
import numpy as np
import torch

from egosmplx_pipeline import bootstrap, golden_d_views as display
from egosmplx_pipeline.io import read, sha, write
from fit_clip import load
from shape import ROOT, SOURCE


def score(out):
    sys.path.insert(0, str(out))
    from score_window import JOINTS, references

    window = read(out/'window.json')
    names = read(SOURCE/'comparison.json')['joint_names']
    ids = [JOINTS[name] for name in names]
    reference, valid, _, _, _ = references(ROOT, out/window['session'], window['pairs'], ids)
    assert valid.all()
    target = reference[0]
    config = read(ROOT/'outputs/initialization_ablation_20261109/model_paths.json')
    os.environ['EGOSMPLX_CONFIG'] = config['egosmplx_config']
    model, _ = bootstrap.setup(config['egosmplx_repo'])
    geometry = load('robo_shape_body_kinematics',
                    ROOT/'runs/2026-11-18_rw_frozen200_golden_d/geometry.py')
    kinematics = geometry.BodyKinematics(model.layer['neutral'].eval())
    beta = np.array(read(out/'fitted_shape.json')['betas'], dtype=np.float32)
    result, stills = {}, []
    frame = 216
    key = f"robo{frame:04d}"
    for label, folder, shape in [('fixed_zero_beta', SOURCE, np.zeros_like(beta)),
                                 ('shared_fitted_beta', out, beta)]:
        predicted = []
        frame_keys = []
        for shard in range(read(out/'evidence/inputs.json')['shards']):
            body = folder/'body'/str(shard)
            receipt = read(body/'selection.json')
            archive = body/'selected.npz'
            assert receipt['selected_sha256'] == sha(archive) and receipt['exit_status'] == 0
            frame_keys.extend(row['pair'] for row in receipt['rows'])
            with np.load(archive, allow_pickle=False) as saved:
                pose = torch.from_numpy(saved['body_pose'].reshape(-1, 21, 3))
                root, delta, translation = [torch.from_numpy(saved[k].reshape(len(pose), 3))
                                            for k in ('global0','delta','translation')]
                for item in receipt['rows']:
                    if item['pair'] == key:
                        i = item['index']
                        params = dict(global0=root[i].numpy(), betas=shape)
                        body = np.vstack([pose[i].numpy(), delta[i].numpy(), translation[i].numpy(),
                                          np.zeros((30, 3), np.float32)])
                        stills.append((label, body, params))
            joints, _ = kinematics(pose, torch.from_numpy(shape).expand(len(pose), 10),
                                   root, delta, translation)
            predicted.extend(joints[:, ids].numpy())
        assert frame_keys == [row['pair'] for row in window['pairs']]
        delta = np.array(predicted)-target
        result[label] = dict(mpjpe_mm=float(np.linalg.norm(delta, axis=2).mean()*1000),
                             mean_depth_error_mm=float(delta[:,:,2].mean()*1000))
    audit = load('robo_shape_body_stage_renderer',
                 ROOT/'runs/2026-12-09_robomocap_silhouette_diagnosis/audit_robo.py')
    guide_path = ROOT/'outputs/robomocap_official_pose_standard_shape_20261209/verification.json'
    view = read(guide_path)['floor']
    basis, origin = np.array(view['basis']), np.array(view['origin_in_view_m'])
    scale = view['scale_px_per_m']
    with np.load(out/window['session']/'cameras/poses.npz', allow_pickle=False) as data:
        camera = data['T_world_left_eye'][frame]
    images = []
    for label, pose, pack in stills:
        vertices, _ = audit.src.mesh(model.layer['neutral'].eval(), pose, pack)
        fixed = (vertices@camera[:3, :3].T + camera[:3, 3])@basis-origin
        faces = np.asarray(model.face, np.int32)
        bar = np.full((34, display.W * 2, 3), 42, np.uint8)
        title = 'Zero beta' if label == 'fixed_zero_beta' else 'Fitted shared beta'
        for x, angle in [(15, 'Front'), (display.W+15, 'Side')]:
            cv2.putText(bar, f'{title} / {angle}', (x, 23), cv2.FONT_HERSHEY_SIMPLEX,
                        .55, (246,) * 3, 1, cv2.LINE_AA)
        panels = np.hstack([display.panel(fixed@direction, faces, scale)
                            for direction in (np.eye(3), display.SIDE)])
        images.append(np.vstack([bar, panels]))
    assert len(images) == 2
    filename = out/'robo0216_body_zero_vs_fitted_shape.jpg'
    assert cv2.imwrite(str(filename), np.vstack(images), [cv2.IMWRITE_JPEG_QUALITY, 94])
    result['preview'] = dict(frame=frame, path=str(filename.relative_to(ROOT)), sha256=sha(filename))
    write(out/'body_stage_check.json', result)
    print('Paired body stage:', result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    score(args.out.resolve())
