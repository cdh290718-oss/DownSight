"""Floor-aligned front and side presentation for Golden D SMPL-X meshes."""

import cv2
import numpy as np


# Neutral SMPL-X topology, heel and two forefoot patches on each foot.
SOLE_PATCHES = np.array([
    [[8922, 8916, 8915, 8910], [5816, 5831, 5782, 5817], [5791, 5805, 5793, 5808]],
    [[8710, 8704, 8703, 8698], [8485, 8499, 8487, 8502], [8510, 8525, 8476, 8511]],
])
W, H, SCALE = 430, 548, 275
CX, CY = W / 2, H - 46
PITCH = np.deg2rad(7)
SIDE = np.array([[0., 0., 1.], [0., 1., 0.], [-1., 0., 0.]])


def unit(vector):
    return vector / np.linalg.norm(vector)


def floor_frame(meshes, root):
    patches = SOLE_PATCHES
    marks = meshes[0][patches].mean(axis=2).reshape(6, 3)
    center = marks.mean(axis=0)
    _, singular_values, axes = np.linalg.svd(marks - center)
    up = axes[-1]
    toward_body = up @ (meshes[0].mean(axis=0) - center)
    if singular_values[1] < 1e-8 or abs(toward_body) < 1e-8:
        up = root[:, 1]
    elif toward_body < 0:
        up = -up
    right = root[:, 0] - up * (root[:, 0] @ up)
    if np.linalg.norm(right) < 1e-8:
        right = np.cross(up, root[:, 2])
    right = unit(right)
    basis = np.column_stack((right, up, np.cross(right, up)))
    assert np.allclose(basis.T @ basis, np.eye(3)) and np.isclose(np.linalg.det(basis), 1)
    lowest = min((v @ up).min() for v in meshes)
    origin = center + up * (lowest - center @ up)
    return [(v - origin) @ basis for v in meshes], basis, origin


def project(v, scale):
    return np.stack((CX + scale * v[..., 0],
                     CY - scale * (v[..., 1] * np.cos(PITCH) - v[..., 2] * np.sin(PITCH))), axis=-1)


def panel(v, faces, scale):
    # Orthographic camera looks slightly down so the floor has visible depth.
    iy, ix = np.indices((H, W))
    x, z = (ix - CX) / scale, (iy - CY) / (scale * np.sin(PITCH))
    falloff = np.exp(-((x / 1.3)**2 + (z / 1.25)**2))
    x_grid = abs((x + .125) % .25 - .125)
    z_grid = abs((z + .125) % .25 - .125)
    grid = np.maximum(np.exp(-(x_grid * scale / .80)**2),
                      np.exp(-(z_grid * scale * np.sin(PITCH) / .65)**2))
    value = 248 - falloff * (15 + grid * 15)
    for marks in v[SOLE_PATCHES].mean(axis=2):
        sole = marks[:, [0, 2]]
        forward = sole[1:].mean(axis=0) - sole[0]
        length = np.linalg.norm(forward)
        forward = forward / length if length > 1e-8 else np.array([0., 1.])
        foot_x, foot_z = sole.mean(axis=0)
        dx, dz = x - foot_x, z - foot_z
        along = forward[0] * dx + forward[1] * dz
        across = forward[1] * dx - forward[0] * dz
        value -= 58 * np.exp(-((along / .13)**2 + (across / .045)**2))
    image = np.repeat(value.astype(np.uint8)[:, :, None], 3, axis=2)
    tri = v[faces]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    light = unit(np.array([-.35, .72, .70]))
    shades = 137 + 90 * np.maximum(n @ light, 0)
    xy = project(v, scale)
    assert np.all((xy > 2) & (xy < [W - 2, H - 2]))
    polygons = np.rint(xy[faces] * 16).astype(np.int32)
    depth = v[:, 1] * np.sin(PITCH) + v[:, 2] * np.cos(PITCH)
    for i in np.argsort(depth[faces].mean(axis=1), kind='stable'):
        g = int(shades[i])
        cv2.fillConvexPoly(image, polygons[i], (g, g, g), shift=4)
    return image


def render_floor_views(meshes, faces, root):
    """Render camera-space meshes in one shared, floor-aligned comparison.

    The first mesh sets the reference plane. Only the presentation transform
    is applied here, and all rows share the same scale and floor.
    """
    aligned, _, _ = floor_frame(list(meshes.values()), root)
    views = [(v, v @ SIDE) for v in aligned]
    pixels = project(np.vstack([v for pair in views for v in pair]), 1.)
    offset = pixels - [CX, CY]
    required = np.maximum(offset / [W - CX - 3, H - CY - 3],
                          -offset / [CX - 3, CY - 3]).max()
    scale = 1 / max(required, 1 / SCALE)
    rows = []
    for label, pair in zip(meshes, views):
        panels = []
        for name, vertices in zip(('Front', 'Side'), pair):
            image = panel(vertices, faces, scale)
            bar = np.full((34, W, 3), 42, np.uint8)
            cv2.putText(bar, label + '  /  ' + name, (15, 23), cv2.FONT_HERSHEY_SIMPLEX,
                        .55, (246, 246, 246), 1, cv2.LINE_AA)
            panels.append(np.vstack((bar, image)))
        rows.append(np.hstack(panels))
    return np.vstack(rows)


def write_floor_views(path, meshes, faces, root):
    image = render_floor_views(meshes, faces, root)
    if not cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, 94]):
        raise OSError(f'Could not write {path}')
