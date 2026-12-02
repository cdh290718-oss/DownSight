"""Render archived candidates in a shared frame estimated from both soles."""
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[1]
ARCHIVE = ROOT / 'runss'
OUTPUTS = ROOT / 'outputs'
PATCHES = ROOT / 'runs/2026-11-19_rw_flat_feet/evidence/inputs.json'
KEYS = ('v003_new03', 'v004_new01', 'v004_new02')
ROWS = ('Previous', 'Wrist rank')
W, H, SCALE = 430, 548, 275
CX, CY = W / 2, H - 46
PITCH = np.deg2rad(7)
SIDE = np.array([[0., 0., 1.], [0., 1., 0.], [-1., 0., 0.]])


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def unit(vector):
    return vector / np.linalg.norm(vector)


def inputs(key):
    clip = key[1:4]
    previous, current = [
        read(ARCHIVE / f'2026-12-02_arm_{name}/evidence/video{clip}.json')['cases'][key]
        for name in ('no_fold_gate', 'wrist_rank')]
    assert previous['hinge']['after']['index'] == current['previous']
    source_dir = OUTPUTS / f'video{clip}_new_arms'
    name = key + '_final.obj'
    locations = [OUTPUTS / stage / clip / name for stage in ('arm_no_fold_gate', 'arm_fold_tolerance')]
    locations.append(source_dir / 'export' / name)
    old = next(p for p in locations if p.exists() and digest(p) == previous['hinge']['obj_sha256'])
    new = OUTPUTS / 'arm_wrist_rank' / clip / name
    assert digest(new) == current['obj_sha256']
    meshes = []
    for path in (old, new):
        lines = path.read_text().splitlines()
        vertices = np.array([s.split()[1:] for s in lines if s.startswith('v ')], float)
        topology = np.array([s.split()[1:] for s in lines if s.startswith('f ')], int) - 1
        if meshes:
            assert np.array_equal(topology, faces)
        faces = topology
        meshes.append(vertices)
    fit = source_dir / 'fit/0'
    rows = read(fit / 'selected.json')
    index = next(r['offset'] + 2 for r in rows if r['pair'] == key)
    param_hash = digest(fit / 'selected.npz')
    record = ARCHIVE / f'2026-12-02_video{clip}_new_arms/evidence/wrists.json'
    assert param_hash == read(record)['fits']['selected_sha256']
    with np.load(fit / 'selected.npz') as params:
        root = (cv2.Rodrigues(params['delta'][index].reshape(3))[0] @
                cv2.Rodrigues(params['global0'][index].reshape(3))[0])
    sources = {row: dict(path=str(p.relative_to(ROOT)), sha256=digest(p))
               for row, p in zip(ROWS, (old, new))}
    return meshes, faces, root, dict(meshes=sources, selected_sha256=param_hash, fit_index=index)


def floor_frame(meshes, patches, root):
    marks = meshes[0][patches].mean(axis=2).reshape(6, 3)
    center = marks.mean(axis=0)
    _, _, axes = np.linalg.svd(marks - center)
    up = axes[-1] * np.sign(axes[-1] @ (meshes[0].mean(axis=0) - center))
    right = unit(root[:, 0] - up * (root[:, 0] @ up))
    basis = np.column_stack((right, up, np.cross(right, up)))
    assert np.allclose(basis.T @ basis, np.eye(3)) and np.isclose(np.linalg.det(basis), 1)
    lowest = min((v @ up).min() for v in meshes)
    origin = center + up * (lowest - center @ up)
    return [(v - origin) @ basis for v in meshes], basis, origin


def project(v):
    return np.stack((CX + SCALE * v[..., 0],
                     CY - SCALE * (v[..., 1] * np.cos(PITCH) - v[..., 2] * np.sin(PITCH))), axis=-1)


def panel(v, faces, patches):
    # Orthographic camera looks slightly down so the floor has visible depth.
    iy, ix = np.indices((H, W))
    x, z = (ix - CX) / SCALE, (iy - CY) / (SCALE * np.sin(PITCH))
    falloff = np.exp(-((x / 1.3)**2 + (z / 1.25)**2))
    grid_distance = lambda t: abs((t + .125) % .25 - .125)
    grid = np.maximum(np.exp(-(grid_distance(x) * SCALE / .80)**2),
                      np.exp(-(grid_distance(z) * SCALE * np.sin(PITCH) / .65)**2))
    value = 248 - falloff * (15 + grid * 15)
    for marks in v[patches].mean(axis=2):
        sole = marks[:, [0, 2]]
        forward = unit(sole[1:].mean(axis=0) - sole[0])
        dx, dz = x - sole.mean(axis=0)[0], z - sole.mean(axis=0)[1]
        along = forward[0] * dx + forward[1] * dz
        across = forward[1] * dx - forward[0] * dz
        value -= 58 * np.exp(-((along / .13)**2 + (across / .045)**2))
    image = np.repeat(value.astype(np.uint8)[:, :, None], 3, axis=2)
    tri = v[faces]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    light = unit(np.array([-.35, .72, .70]))
    shades = 137 + 90 * np.maximum(n @ light, 0)
    xy = project(v)
    assert np.all((xy > 2) & (xy < [W - 2, H - 2]))
    polygons = np.rint(xy[faces] * 16).astype(np.int32)
    depth = v[:, 1] * np.sin(PITCH) + v[:, 2] * np.cos(PITCH)
    for i in np.argsort(depth[faces].mean(axis=1), kind='stable'):
        g = int(shades[i])
        cv2.fillConvexPoly(image, polygons[i], (g, g, g), shift=4)
    return image


def save(path, image):
    assert cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, 94])
    assert cv2.imread(str(path)).shape == image.shape
    return digest(path)


def main():
    patches = np.asarray(read(PATCHES)['neutral_sole_vertex_patches'])
    assets = RUN / 'assets'
    assets.mkdir(exist_ok=True)
    evidence = dict(patches_sha256=digest(PATCHES), view_pitch_deg=7,
                    px_per_m=SCALE, cases={})
    overview = []
    for key in KEYS:
        meshes, faces, root, info = inputs(key)
        aligned, basis, origin = floor_frame(meshes, patches, root)
        info.update(basis_columns=basis.tolist(), origin_cam3_m=origin.tolist(),
                    up_change_from_original_deg=float(np.rad2deg(np.arccos(np.clip(basis[:, 1] @ root[:, 1], -1, 1)))),
                    checks={})
        rows = []
        for label, original, v in zip(ROWS, meshes, aligned):
            error = np.abs(v @ basis.T + origin - original).max()
            clearance = v[:, 1].min()
            assert error < 1e-12 and -1e-12 <= clearance < .01
            info['checks'][label] = dict(roundtrip_max_m=float(error), lowest_mm=float(clearance * 1000),
                                         sole_patch_height_mm=(1000 * v[patches].mean(axis=2)[:, :, 1]).tolist())
            panels = []
            for name, vertices in [('Front', v), ('Side', v @ SIDE)]:
                view = panel(vertices, faces, patches)
                bar = np.full((34, W, 3), 42, np.uint8)
                cv2.putText(bar, label + '  /  ' + name, (15, 23), cv2.FONT_HERSHEY_SIMPLEX,
                            .55, (246, 246, 246), 1, cv2.LINE_AA)
                panels.append(np.vstack((bar, view)))
            rows.append(np.hstack(panels))
        info['image_sha256'] = save(assets / (key + '.jpg'), np.vstack(rows))
        evidence['cases'][key] = info
        title = np.full((44, W, 3), 248, np.uint8)
        cv2.putText(title, key, (16, 30), cv2.FONT_HERSHEY_SIMPLEX, .72, (40, 40, 40), 1, cv2.LINE_AA)
        overview.append(np.vstack((title, rows[1][:, W:])))
    evidence['side_overview_sha256'] = save(assets / 'side_overview.jpg', np.hstack(overview))
    (RUN / 'evidence/render.json').write_text(json.dumps(evidence, indent=2) + '\n')


if __name__ == '__main__':
    main()
