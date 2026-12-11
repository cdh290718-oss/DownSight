"""Fit the fixed learned SMPL-X shape to detected stereo points and render DV7."""
import argparse
from copy import copy
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
import smplx
import torch

from detect import ROOT, RUN, SOURCE, load
from egosmplx_pipeline import bootstrap, golden_d_views as display
from egosmplx_pipeline.io import read, sha, write


OUTS = ROOT / 'outputs'
BASE = OUTS / 'robomocap_v7_official22_20261210'
FEATURES = OUTS / 'robomocap_official_pose_shape16_video_20261211'
SHAPE_ARCHIVE = OUTS / 'robomocap_dv7_shape20k_20261211'
BACKEND_MODEL = ROOT.parent / 'EgoSMPLX/common/utils/human_model_files/smplx/SMPLX_NEUTRAL.npz'
TITLE = '拟合体型加上拟合姿态'
SIDES = ('left', 'right')
SHARD_SIZE = 10
MIN_HEAT = .20
CORE = {17: 'R_Shoulder', 19: 'R_Elbow', 21: 'R_Wrist',
        16: 'L_Shoulder', 18: 'L_Elbow', 20: 'L_Wrist',
        2: 'R_Hip', 5: 'R_Knee', 8: 'R_Ankle', 1: 'L_Hip', 4: 'L_Knee', 7: 'L_Ankle'}
V7_PATH = RUN.parent / '2026-11-29_golden_d_v7/method.py'
SHAPE_CHECKSUM = '1d7b6a6ad94c2f9e5da4a3cd747ddd0afbb3f453f92a3916d0d9f543b03e6eee'


def shape(out, pairs):
    receipt = read(SHAPE_ARCHIVE / 'shape_receipt.json')
    checkpoint = SHAPE_ARCHIVE / 'best_shape_head.pt'
    tokens = FEATURES / 'tokens.npz'
    assert sha(checkpoint) == receipt['shape_head_sha256'] == SHAPE_CHECKSUM
    assert sha(tokens) == receipt['feature_sha256']
    evidence = read(FEATURES / 'image_verification.json')
    assert [r['left_frame'] for r in evidence['inputs']] == [r['left_frame'] for r in pairs]
    # The legacy DV7 environment predates weights_only. Load only the pinned local head.
    state = torch.load(checkpoint, map_location='cpu')
    assert state['epoch'] == 2 and state['template'] == 'neutral' and state['beta_dim'] == 16
    with np.load(tokens, allow_pickle=False) as data:
        assert data['dataset'].item() == 'RoboMoCap' and len(set(data['participant'])) == 1
        features = torch.from_numpy(data['features'])
    assert features.shape == (2 * len(pairs), 1280)
    head = torch.nn.Linear(1280, 16).eval()
    head.load_state_dict(state['shape_head'], strict=True)
    with torch.no_grad():
        beta = np.median(head(features).numpy(), axis=0)
    assert np.isfinite(beta).all() and np.any(beta)
    archived = SHAPE_ARCHIVE / 'shape.json'
    assert sha(archived) == receipt['shape_sha256']
    reference = read(archived)
    np.testing.assert_allclose(beta, reference['beta'], rtol=0, atol=1e-6)
    model_hash = sha(BACKEND_MODEL)
    assert model_hash == reference['model_sha256']
    write(out / 'shape.json', dict(variant='finetuned20k', template='neutral', scale=1.,
                                  beta=beta.tolist(), model_sha256=model_hash))
    return dict(shape_file_sha256=sha(out / 'shape.json'), shape_head_sha256=sha(checkpoint),
                feature_sha256=sha(tokens), camera_images=len(features), epoch=2,
                dimension=len(beta), beta=beta.tolist(), model_sha256=model_hash)


def install_shape(out):
    # Bake the learned shape into the template used by the fixed neutral solver.
    shape_params = read(out / 'shape.json')
    assert shape_params['template'] == 'neutral' and shape_params['scale'] == 1.
    assert sha(BACKEND_MODEL) == shape_params['model_sha256']
    default_setup = bootstrap.setup

    def setup(repo):
        model, camera = default_setup(repo)
        neutral = model.layer['neutral']
        beta = torch.as_tensor(shape_params['beta'], dtype=neutral.v_template.dtype)
        assert beta.shape == (16,) and neutral.v_template.device.type == 'cpu'
        with np.load(BACKEND_MODEL, allow_pickle=False) as raw:
            basis = torch.as_tensor(raw['shapedirs'][:, :, :len(beta)], dtype=beta.dtype)
        torch.testing.assert_close(basis[:, :, :neutral.shapedirs.shape[2]], neutral.shapedirs)
        template = neutral.v_template + torch.einsum('vck,k->vc', basis, beta)
        baked = copy(neutral)
        baked._buffers = dict(neutral._buffers, v_template=template)
        shaped = copy(model)
        shaped.layer = dict(model.layer, neutral=baked)
        shaped.J_regressor = baked.J_regressor.detach().numpy()
        return shaped, camera

    bootstrap.setup = setup


def load_body(out):
    install_shape(out)
    method = load('dv7_fitted_shape', V7_PATH)
    original = method.prepare_row

    def prepare_row(item, cameras, rest):
        core = [point for point in item['points'] if 'native_index' not in point]
        extra = [point for point in item['points'] if 'native_index' in point]
        row, reason = original(dict(item, points=core), cameras, rest)
        row['points'].extend(dict(p, group='body', index=None, accepted=False) for p in extra)
        assert {p['native_index'] for p in row['points']} == set(range(22)) - {15}
        return row, reason

    method.prepare_row = prepare_row
    return method


def exclude_official(event, args):
    if event == 'open' and args and isinstance(args[0], str) and Path(args[0]).name == 'smplx.npz':
        raise PermissionError('Official poses are excluded from this fit')


def prepare(out):
    pairs = read(SOURCE / 'window.json')['pairs']
    base = read(BASE / 'verification.json')
    assert [r['left_frame'] for r in pairs] == base['frame_ids']
    assert sha(ROOT / base['video']['path']) == base['video']['sha256']
    detection = read(out / 'detections.json')
    assert len(detection['observations']) == len(pairs)
    receipt = shape(out, pairs)
    method = load_body(out)
    model, camera_type = method.prev.ref.common.setup_model()
    layer = model.layer['neutral']
    baked = layer.v_template
    rest = (layer.J_regressor @ baked).detach().numpy()
    explicit = smplx.SMPLX(str(BACKEND_MODEL), gender='neutral', num_betas=16,
                           use_pca=False, flat_hand_mean=False)
    check = explicit.v_template + explicit.shapedirs @ torch.tensor(receipt['beta'], dtype=torch.float32)
    torch.testing.assert_close(baked, check)
    camera_paths = [SOURCE / f'camera_{side}.json' for side in SIDES]
    cameras = [camera_type(p) for p in camera_paths]
    points_used, closest, failures, rows, image_hashes = [], [], {}, [], {}
    archived = read(SOURCE / 'evidence/inputs.json')['cases']
    for pair in pairs:
        key = pair['pair']
        files = [SOURCE / 'images' / f'{key}_{side}.png' for side in SIDES]
        detections = [detection['observations'][key][side] for side in SIDES]
        image_hashes[key] = [d['image_sha256'] for d in detections]
        assert image_hashes[key] == archived[key]['images'] == [sha(f) for f in files]
        positions = np.asarray([d['xy'] for d in detections])
        scores = np.asarray([d['score'] for d in detections])
        valid = np.asarray([d['in_frame'] for d in detections]) & (scores >= MIN_HEAT)
        points = []
        for i, entry in enumerate(detection['mapping']):
            j = entry['smplx_id']
            point = dict(name=CORE.get(j, entry['name']), xy=positions[:, i].tolist(), valid=valid[:, i].tolist())
            if j not in CORE:
                point['native_index'] = j
            points.append(point)
        item = dict(pair=key, images=list(map(str, files)), left_to_right=pair['left_to_right'], points=points)
        try:
            _, recovery = method.prepare_row(item, cameras, rest)
        except ValueError as error:
            failures[key] = str(error)
        else:
            if recovery is not None:
                closest.append(dict(pair=key, reason=recovery))
        rows.append(item)
        points_used.append(valid)
    valid = np.stack(points_used)
    stats = {item['name']: valid[:, :, i].sum(axis=0).tolist() for i, item in enumerate(detection['mapping'])}
    result = dict(shape=receipt, frames=base['frame_ids'], observation_counts_per_eye=stats,
                  seed_failures=failures, root_seed_fallback=closest, detection_sha256=sha(out / 'detections.json'),
                  threshold=MIN_HEAT, camera_sha256=list(map(sha, camera_paths)), images_sha256=image_hashes)
    write(out / 'inputs.json', result)
    if failures:
        raise RuntimeError(f'DV7 preflight rejected {len(failures)} pairs. See inputs.json')
    blocks = [rows[i:i+SHARD_SIZE] for i in range(0, len(rows), SHARD_SIZE)]
    for i, block in enumerate(blocks):
        write(out / 'body' / f'input_{i}.json', dict(cameras=list(map(str, camera_paths)), items=block))
    print(f'Preflight accepted {len(rows)}/{len(pairs)} pairs across {len(blocks)} shards.', flush=True)


def fit(out, shard):
    method = load_body(out)
    method.render_selected = lambda *args: None
    sys.addaudithook(method.exclude_references)
    sys.addaudithook(exclude_official)
    return method.run(out / 'body' / f'input_{shard}.json', out / 'body' / str(shard))


def body_track(out, keys):
    rows, shards = {}, []
    for i in range((len(keys) + SHARD_SIZE - 1) // SHARD_SIZE):
        folder = out / 'body' / str(i)
        inputs = folder.parent / f'input_{i}.json'
        data = read(folder / 'selection.json')
        archive = folder / 'selected.npz'
        assert data['method_id'] == 'golden-d-2d-v7' and data['exit_status'] == 0
        assert sha(archive) == data['selected_sha256']
        assert sha(inputs) == read(folder / 'inputs.json')['source_sha256']
        items = read(folder / 'prepared.json')['items']
        assert [r['pair'] for r in items] == [r['pair'] for r in data['rows']]
        with np.load(archive, allow_pickle=False) as values:
            assert not values['betas'].any()
            for row in data['rows']:
                key = row['pair']
                assert row['status'] == 'ok' and key not in rows
                rows[key] = [values[name][row['index']] for name in ('body_pose', 'global0', 'delta', 'translation')]
        shards.append(dict(shard=i, records=len(items), archive_sha256=sha(archive),
                           input_sha256=sha(inputs), selected_sha256=sha(folder / 'selection.json'),
                           step_budget=read(folder / 'fit_complete.json')['steps']))
    assert set(rows) == set(keys)
    return [np.stack(v) for v in zip(*(rows[key] for key in keys))], shards


def title_bar(title):
    from PIL import Image, ImageDraw, ImageFont

    font = ImageFont.truetype('/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf', 19)
    bar = Image.new('RGB', (display.W, 34), (42,) * 3)
    ImageDraw.Draw(bar).text((14, 7), title, fill=(246,) * 3, font=font)
    return np.asarray(bar)


def render(out):
    base = read(BASE / 'verification.json')
    prepared = read(out / 'inputs.json')
    assert prepared['detection_sha256'] == sha(out / 'detections.json')
    assert sha(out / 'shape.json') == prepared['shape']['shape_file_sha256']
    feature_images = read(FEATURES / 'image_verification.json')
    assert feature_images['camera_sha256'] == prepared['camera_sha256']
    for frame in feature_images['inputs']:
        key = f"robo{frame['left_frame']:04d}"
        assert frame['images_sha256'] == prepared['images_sha256'][key]
    window = read(SOURCE / 'window.json')
    pairs = window['pairs']
    frame_ids = [r['left_frame'] for r in pairs]
    assert frame_ids == base['frame_ids'] == prepared['frames']
    keys = [r['pair'] for r in pairs]
    params, shards = body_track(out, keys)

    model_id = sha(BACKEND_MODEL)
    assert model_id == base['neutral_sha256'] == prepared['shape']['model_sha256']
    model = smplx.SMPLX(str(BACKEND_MODEL), gender='neutral', num_betas=16, use_pca=False,
                       flat_hand_mean=False).eval()
    old_renderer = load('dv7_baseline_render', RUN.parent / '2026-12-10_robomocap_v7_official22_video/render.py')
    beta = np.asarray(read(out / 'shape.json')['beta'], dtype=np.float32)
    mesh = old_renderer.mesh(model, *params, np.broadcast_to(beta, (len(keys), len(beta))).copy())
    camera_path = SOURCE / window['session'] / 'cameras/poses.npz'
    assert sha(camera_path) == base['camera_sha256']
    with np.load(camera_path, allow_pickle=False) as archive:
        cameras = archive['T_world_left_eye'][frame_ids].astype(float)
    basis, origin = [np.asarray(base[k]) for k in ('basis', 'origin')]
    verts = (mesh @ cameras[:, :3, :3].transpose(0, 2, 1) + cameras[:, None, :3, 3]) @ basis - origin
    dirs = (np.eye(3), display.SIDE)
    center = np.array([display.CX, display.CY])
    margins = np.array([display.W, display.H]) - center - 4
    bounds = [display.project(verts @ view, 1.) - center for view in dirs]
    factor = max(np.maximum(b / margins, -b / (center - 4.)).max() for b in bounds)
    scale = min(base['scale_px_per_m'], 1. / factor)
    frame_dir = out / 'rendered'
    frame_dir.mkdir(exist_ok=True)
    bars = [title_bar(f'{TITLE}（{side}）') for side in ('正面', '侧面')]
    paths = []
    for key, frame in zip(keys, verts):
        tiles = [np.vstack((bar, display.panel(frame @ view, model.faces, scale))) for bar, view in zip(bars, dirs)]
        file = frame_dir / f'{key}.jpg'
        assert cv2.imwrite(str(file), np.hstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 94])
        paths.append(file)
    encoder = load('dv7_fitted_shape_encoder', RUN.parent / '2026-12-02_video003_v8h_temporal/encode.py')
    encoder.OUT = out
    binaries = Path(read(OUTS / 'initialization_ablation_20261109/model_paths.json')['body_python']).parent
    original = encoder.probe(binaries, ROOT / base['video']['path'])
    ticks = np.asarray(base['timing_ticks'])
    np.testing.assert_array_equal(ticks, [f['pts'] for f in original['frames']])
    assert original['streams'][0] == base['video']['stream']
    video = encoder.encode(binaries, TITLE, paths, ticks, original['streams'][0]['duration_ts'])
    assert video['frames'] == len(keys) and video['pts_identical'] and video['decode_exit_status'] == 0

    detection = read(out / 'detections.json')
    head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    dirty = bool(subprocess.check_output(['git', 'status', '--porcelain'], cwd=ROOT, text=True))
    write(out / 'verification.json', dict(session=window['session'], input={k: v for k, v in prepared.items()
              if k != 'images_sha256'}, image_receipt_count=len(prepared['images_sha256']) * 2,
              source_video=base['video'], video=video, scale_px_per_m=scale, frame_ids=frame_ids,
              detector={k: detection[k] for k in ('model', 'flip_test', 'baseline_sha256', 'adapter_sha256')},
              shape_feature_image_identities_match=True,
              shape_participant_training_split=feature_images['participant_training_split'],
              head_from_stereo_shoulders=True, body_fit_shards=shards, camera_pose_sha256=sha(camera_path),
              reused_original_view_basis=True, execution_head=head, execution_worktree_dirty=dirty, exit_status=0))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('prepare', 'fit', 'render'))
    parser.add_argument('out', type=Path)
    parser.add_argument('--shard', type=int)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    out = args.out.resolve()
    if args.stage == 'fit':
        sys.exit(fit(out, args.shard))
    if args.stage == 'prepare':
        sys.addaudithook(exclude_official)
        prepare(out)
    else:
        render(out)
