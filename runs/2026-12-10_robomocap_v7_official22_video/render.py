"""Render the verified v7 body-only stage of the RoboMoCap 22-point run."""
import importlib.util
from pathlib import Path

import cv2
import numpy as np
import smplx
import torch

from egosmplx_pipeline import golden_d_views as display
from egosmplx_pipeline.io import read, sha, write


RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[1]
SOURCE = ROOT / 'outputs/robomocap_v10h_official22_full_20261209'
OUT = ROOT / 'outputs/robomocap_v7_official22_20261210'
METHOD = 'golden-d-2d-v7'
VIDEO = 'robomocap_v7_official22_raw'


def body_track(keys, projection):
    rows, chosen, inputs = {}, {}, []
    for i, input_hash in enumerate(projection['body_input_sha256']):
        path = SOURCE / 'body' / str(i)
        item_path = path.parent / f'input_{i}.json'
        assert sha(item_path) == input_hash
        items = read(item_path)['items']
        assert all([p['name'] for p in item['points']] == projection['joint_names'] for item in items)
        preparation = path / 'prepared.json'
        assert [r['pair'] for r in read(preparation)['items']] == [r['pair'] for r in items]
        assert all(sorted(p['native_index'] for p in r['points']) == list(range(22))
                   for r in read(preparation)['items'])
        receipt = read(path / 'selection.json')
        archive = path / 'selected.npz'
        assert receipt['method_id'] == METHOD and receipt['exit_status'] == 0
        assert sha(archive) == receipt['selected_sha256']
        assert {r['pair'] for r in receipt['rows']} == {r['pair'] for r in items}
        with np.load(archive, allow_pickle=False) as data:
            for row in receipt['rows']:
                key, index = row['pair'], row['index']
                assert row['status'] == 'ok' and key not in rows
                rows[key] = tuple(data[k][index] for k in ('body_pose', 'global0', 'delta', 'translation', 'betas'))
                chosen[key] = dict(pair=key, body_checkpoint=row['checkpoint'], selection=row['choice'])
        inputs.append(dict(shard=i, input_sha256=input_hash, prepared_sha256=sha(preparation),
                           selected_sha256=sha(archive), receipt_sha256=sha(path / 'selection.json')))
    assert set(rows) == set(keys)
    body, root, delta, translation, betas = (np.stack(fields) for fields in zip(*(rows[key] for key in keys)))
    assert not betas.any()
    return body, root, delta, translation, betas, [chosen[key] for key in keys], inputs


def mesh(layer, body, root, delta, translation, betas):
    def tensor(a):
        return torch.as_tensor(a, dtype=torch.float32).reshape(len(body), -1)

    with torch.no_grad():
        j = torch.zeros((len(body), 3))
        h = torch.zeros((len(body), 45))
        rendered = layer(global_orient=tensor(root), body_pose=tensor(body), betas=tensor(betas),
                         left_hand_pose=h, right_hand_pose=h, jaw_pose=j, leye_pose=j, reye_pose=j,
                         expression=torch.zeros((len(body), 10)))
    vertices = rendered.vertices.numpy()
    pelvis = rendered.joints.numpy()[:, :1]
    correction = np.stack([cv2.Rodrigues(r.astype(float))[0] for r in delta])
    return (vertices - pelvis) @ correction.transpose(0, 2, 1) + pelvis + translation[:, None, :]


def main():
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    OUT.mkdir(exist_ok=True)
    render_source = read(SOURCE / 'render_verification.json')
    source_video = ROOT / render_source['video']['path']
    assert sha(source_video) == render_source['video']['sha256']
    rows = read(SOURCE / 'window.json')['pairs']
    keys = [row['pair'] for row in rows]
    ids = [row['left_frame'] for row in rows]
    assert ids == [row['frame'] for row in render_source['frames']] == list(range(149, 239))
    projection = read(SOURCE / 'projection_summary.json')
    assert ids == projection['frame_ids'] and sorted(projection['joint_order_smplx']) == list(range(22))
    camera_path = SOURCE / read(SOURCE / 'window.json')['session'] / 'cameras/poses.npz'
    assert sha(camera_path) == projection['camera_pose_sha256']
    with np.load(camera_path, allow_pickle=False) as ini:
        cameras = ini['T_world_left_eye'][ids].astype(float)
    archive = body_track(keys, projection)
    model_path = ROOT.parent / 'EgoSMPLX/common/utils/human_model_files/smplx/SMPLX_NEUTRAL.npz'
    layer = smplx.SMPLX(str(model_path), gender='neutral', num_betas=10,
                        use_pca=False, flat_hand_mean=False).eval()
    faces = np.asarray(layer.faces, np.int32)
    posed = mesh(layer, *archive[:5])
    world = posed @ cameras[:, :3, :3].transpose(0, 2, 1) + cameras[:, None, :3, 3]
    basis, origin = (np.asarray(render_source[k]) for k in ('basis', 'origin'))
    scale = render_source['display_scale_px_per_m']
    vertices = world @ basis - origin
    target = OUT / 'frames'
    target.mkdir(exist_ok=True)
    images = []
    for key, verts in zip(keys, vertices):
        panels = []
        for name, direction in (('Front', np.eye(3)), ('Side', display.SIDE)):
            bar = np.full((34, display.W, 3), 42, np.uint8)
            cv2.putText(bar, f'v7 | Official 22 points | {name}', (15, 23),
                        cv2.FONT_HERSHEY_SIMPLEX, .55, (246,) * 3, 1, cv2.LINE_AA)
            panels.append(np.vstack((bar, display.panel(verts @ direction, faces, scale))))
        path = target / f'{key}.jpg'
        assert cv2.imwrite(str(path), np.hstack(panels), [cv2.IMWRITE_JPEG_QUALITY, 94])
        images.append(path)
    loader = importlib.util.spec_from_file_location('v7_official22_encoder',
        ROOT / 'runs/2026-12-02_video003_v8h_temporal/encode.py')
    encoder = importlib.util.module_from_spec(loader)
    loader.loader.exec_module(encoder)
    encoder.OUT = OUT
    bins = Path(read(ROOT / 'outputs/initialization_ablation_20261109/model_paths.json')['body_python']).parent
    probe = encoder.probe(bins, source_video)
    assert probe['streams'][0] == render_source['video']['stream']
    ticks = np.array([row['pts'] for row in probe['frames']])
    clocks = np.array([row['t_s'] for row in rows])
    np.testing.assert_array_equal(ticks, np.rint((clocks - clocks[0]) * 60000).astype(np.int64))
    video = encoder.encode(bins, VIDEO, images, ticks, probe['streams'][0]['duration_ts'])
    assert video['frames'] == len(rows) and video['stream'] == probe['streams'][0]
    write(OUT / 'verification.json', dict(method=METHOD, frame_ids=ids, timing_ticks=ticks.tolist(),
          video=video, source_video=render_source['video'], body_checkpoints=archive[5],
          body_shards=archive[6], observation_names=projection['joint_names'], neutral_sha256=sha(model_path),
          camera_sha256=sha(camera_path), basis=basis.tolist(), origin=origin.tolist(), scale_px_per_m=scale,
          neutral_beta_count=archive[4].shape[1], neutral_beta=list(map(float, archive[4][0])),
          stages=['v7_body_fit_archive', 'smplx_forward', 'fixed_front_side_render', 'encode_verify'],
          exit_status=0))
    print('v7 22-point body-only video verified against all source timestamps.', flush=True)


if __name__ == '__main__':
    main()
