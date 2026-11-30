"""Isolate and audit the shoulder change on two archived Video 004 pairs."""

from importlib.util import module_from_spec, spec_from_file_location
from itertools import product
from pathlib import Path
from time import monotonic
import sys

import cv2
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
import torch

RUN = Path(__file__).resolve().parent
PREVIOUS = RUN.parent / '2026-11-30_video004_wholebody_collision'
OUT = RUN.parents[1] / 'outputs/video004_shoulder_fold_audit_20261130'
spec = spec_from_file_location('wholebody', PREVIOUS / 'run.py')
whole = module_from_spec(spec)
spec.loader.exec_module(whole)

old, src, gate, proj, prior = whole.old, whole.src, whole.gate, whole.proj, whole.prior
read, write, sha, mat, rv = whole.read, whole.write, whole.sha, whole.mat, whole.rv
ARMS = np.array([[12, 15, 17], [13, 16, 18]])
FRACTIONS = np.linspace(0., 1., 9)


class ShoulderEdges:
    def __init__(self, faces, patch, neutral, reference):
        self.faces = faces[patch]
        edges = np.concatenate([self.faces[:, [i, (i + 1) % 3]] for i in range(3)])
        unique, inv, counts = np.unique(np.sort(edges, axis=1), axis=0,
                                        return_inverse=True, return_counts=True)
        self.edges = unique[counts == 2]
        rows = np.tile(np.arange(len(self.faces)), 3)
        self.adjacent = rows[np.argsort(inv, kind='stable')][np.repeat(counts == 2, counts)].reshape(-1, 2)
        self.nominal, _ = self.geometry(neutral)
        _, self.before_angles = self.geometry(reference)

    def geometry(self, vertices):
        segments = vertices[self.edges]
        lengths = np.linalg.norm(segments[:, 1] - segments[:, 0], axis=1)
        tri = vertices[self.faces]
        normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        normals /= np.linalg.norm(normals, axis=1)[:, None].clip(min=1e-12)
        a, b = normals[self.adjacent].transpose(1, 0, 2)
        angle = np.rad2deg(np.arccos((a * b).sum(axis=1).clip(-1, 1)))
        return lengths, angle

    def measure(self, vertices):
        lengths, angles = self.geometry(vertices)
        ratio = lengths / self.nominal
        return dict(edges=len(lengths), fold_p95_deg=float(np.quantile(angles, .95)),
                    new_sharp_edges=int(np.count_nonzero((angles > 45.) & (angles - self.before_angles > 25.))),
                    compression_p95=float(1. - np.quantile(ratio, .05)),
                    stretch_p95=float(np.quantile(ratio, .95) - 1.))


def run(key):
    start = monotonic()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    cases, fits = gate.inputs()
    case = cases[key]
    body, pack, views = case['body'], case['pack'], case['views']
    inputs = read(gate.RUN / 'evidence/inputs.json')
    samples = read(gate.RUN / 'evidence/hands.json')['samples'][key]
    baseline_record = read(gate.RUN / 'evidence/results.json')['cases'][key]
    previous = read(PREVIOUS / 'evidence/cases' / f'{key}.json')
    assert previous['body_fits'] == fits and all(samples[s]['status'] == 'WiLoR' for s in src.SIDES)

    model, Camera = src.v3.ref.common.setup_model()
    layer = model.layer['neutral'].eval()
    proj.RUN, src.OUT = RUN, gate.OUT
    faces = np.asarray(model.face, np.int32)
    parts = proj.groups(layer, faces)
    rest = (layer.J_regressor @ layer.v_template).numpy().astype(float)
    template = layer.v_template.numpy().astype(float)
    parents = layer.parents.numpy()
    neutral = np.zeros((53, 3), np.float32)
    neutral[23:] = -layer.pose_mean.numpy().reshape(-1, 3)[25:]
    _, hand_rest = src.mesh(layer, neutral, dict(betas=np.zeros(10), global0=np.zeros(3)))
    _, world = prior.fk(body, pack, rest, parents)
    native, _ = src.attach(body, layer, -neutral[23:], hand_rest, views,
                           gate.receipts_for_attachment(key, samples), key, world)
    _, hand_world = prior.fk(native, pack, rest, parents)
    targets = {i: hand_world[20 + i] for i in range(2)}
    paths = gate.cameras()
    assert [sha(p) for p in paths] == inputs['cameras']
    fit = whole.balance.Balance(case, rest, parents, [Camera(p) for p in paths],
                                native, targets, tuple(targets))
    arm_solver = old.Search(fit, body, native, template, rest, faces, parts, layer)
    a, b = np.concatenate([faces[:, [i, (i + 1) % 3]] for i in range(3)]).T
    graph = coo_matrix((np.ones(len(a)), (a, b)), shape=(len(template),) * 2).tocsr()
    _, labels = connected_components(graph, directed=False)
    check = whole.Check(faces, parts, arm_solver.shoulder_union, labels[faces[:, 0]] != np.bincount(labels).argmax())
    base_obj = gate.OUT / 'export' / baseline_record['obj']['name']
    final_obj = whole.OUT / 'export' / previous['obj']['name']
    assert sha(base_obj) == baseline_record['obj']['sha256'] == previous['input_obj_sha256']
    assert sha(final_obj) == previous['obj']['sha256']
    base_vertices, topology = src.load_obj(base_obj)
    final_vertices, final_topology = src.load_obj(final_obj)
    assert np.array_equal(topology, faces) and np.array_equal(final_topology, faces)
    with np.load(whole.OUT / f'{key}_pose.npz') as archive:
        final = archive['joint']
        assert all(np.array_equal(archive[k], v) for k, v in pack.items())
    assert not previous['stages']['hand']['accepted'] and not previous['stages']['hand_move']['accepted']
    neutral_vertices, _ = src.mesh(layer, neutral, dict(pack, global0=np.zeros(3)))
    patches = [arm_solver.shoulder_union &
               (np.linalg.norm(template - rest[16 + i], axis=1) < old.RADIUS_M)[faces].all(1)
               for i in range(2)]
    edges = [ShoulderEdges(faces, patch, neutral_vertices, base_vertices) for patch in patches]

    def measure(pose):
        vertices, joints = src.mesh(layer, pose, pack)
        _, w = prior.fk(pose, pack, rest, parents)
        wrist = {s: prior.angle(w[20 + i] @ targets[i].T) for i, s in enumerate(src.SIDES)}
        assert max(wrist.values()) < .001
        return dict(collision=check.measure(vertices), position=whole.metric_positions(fit, joints),
                    shape={s: part.measure(vertices) for s, part in zip(src.SIDES, edges)},
                    wrist_error_deg=wrist), vertices

    baseline, v0 = measure(native)
    newest, v1 = measure(final)
    assert np.max(np.abs(base_vertices - v0)) < 1e-8
    assert np.max(np.abs(final_vertices - v1)) < 1e-8
    assert newest['collision']['counts'] == previous['final']['collision']['counts']
    shoulder_only_pose = native.copy()
    shoulder_only_pose[ARMS] = final[ARMS]
    shoulder_only_pose[19:21] = final[19:21]
    shoulder_only, _ = measure(shoulder_only_pose)
    assert shoulder_only['collision']['counts'] == previous['after_shoulder']['collision']['counts']
    indices = ARMS.ravel()
    start_rot = mat(native[indices])
    delta = rv(np.swapaxes(start_rot, -2, -1) @ mat(final[indices])).reshape(2, 3, 3)

    def passes(row):
        for s in src.SIDES:
            a, b = baseline['shape'][s], row['shape'][s]
            if b['new_sharp_edges'] or b['fold_p95_deg'] > a['fold_p95_deg'] + 2:
                return False
            if any(b[k] > a[k] + .03 for k in ('compression_p95', 'stretch_p95')):
                return False
        return (row['collision']['counts']['shoulder'] <= baseline['collision']['counts']['shoulder']
                and row['collision']['counts']['head_other'] <= baseline['collision']['counts']['head_other']
                and all(row['position'][k] <= baseline['position'][k] + v for k, v in whole.SLACK.items()))

    variants = []
    for left, right in product(FRACTIONS, repeat=2):
        pose = final.copy()
        scaled = (delta * np.array([left, right])[:, None, None]).reshape(-1, 3)
        pose[indices] = rv(start_rot @ mat(scaled))
        whole.attach_wrist(fit, pose)
        row, vertices = measure(pose)
        variants.append((dict(row, fraction=[float(left), float(right)], passes=passes(row)), vertices))

    def rank(item):
        row = item[0]
        counts = row['collision']['counts']
        depth = row['collision']['depth_mm']['shoulder']
        return (.125 * counts['shoulder'] + .13 * depth +
                row['position']['rmse_px'] + .45 * row['position']['wrist_rmse_px'])

    selected, mesh = min([(baseline, v0), *(item for item in variants if item[0]['passes'])], key=rank)
    obj = OUT / 'export' / f'{key}_conservative_shoulders_cam3_m.obj'
    mesh = whole.mesh_file(obj, mesh, faces)
    assert check.measure(mesh)['counts'] == selected['collision']['counts']
    render = whole.render(key, inputs, fit, (v0, v1, mesh),
                          ('Previous D v3 shoulders', 'Whole-body fit', 'Conservative shoulders'),
                          faces, parts, world)
    result = dict(frame=key, before=baseline, shoulder_only=shoulder_only, whole_body=newest,
                  selection=selected, trials=[item[0] for item in variants],
                  original_to_whole_body_rotation_deg=np.rad2deg(np.linalg.norm(delta, axis=-1)).tolist(),
                  inputs=dict(before_obj_sha256=sha(base_obj), final_obj_sha256=sha(final_obj),
                              cameras=inputs['cameras'], images=inputs['cases'][key]['images']),
                  obj=dict(name=obj.name, sha256=sha(obj)), seconds=monotonic() - start, exit_status=0,
                  **render)
    write(RUN / 'evidence' / f'{key}.json', result)
    print(key, 'selected', selected.get('fraction'), selected['collision']['counts'], flush=True)


if __name__ == '__main__':
    key = sys.argv[1]
    assert key in ('v004_01', 'v004_02')
    run(key)
