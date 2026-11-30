"""Estimate the signed shoulder–hip twist distribution from official RW training people."""
import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np
from scipy.spatial import cKDTree
import torch
from torch.nn.functional import normalize

RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[1]
OUT = ROOT / 'outputs/v7_rw_torso_prior_20261130'
EVIDENCE = RUN / 'evidence'
JOINTS = ('L_Shoulder', 'R_Shoulder', 'L_Hip', 'R_Hip', 'L_Elbow', 'R_Elbow', 'L_Knee', 'R_Knee')
NATIVE = (16, 17, 1, 2, 18, 19, 4, 5)
BANK_FRAMES = 32
NEIGHBOURS = 128
MIN_SIGMA_DEG = 12.


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    payload = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)
    with path.open('x') as f:
        f.write(payload + '\n')


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def axes(points):
    ls, rs, lh, rh = points[..., :4, :].unbind(-2)
    up = normalize(ls + rs - lh - rh, dim=-1)
    hip = lh - rh
    shoulder = ls - rs
    hip_x = normalize(hip - (hip * up).sum(-1, keepdim=True) * up, dim=-1)
    shoulder_x = normalize(shoulder - (shoulder * up).sum(-1, keepdim=True) * up, dim=-1)
    forward = torch.cross(hip_x, up, dim=-1)
    return up, hip_x, shoulder_x, forward


def twist(points):
    up, hip, shoulder, _ = axes(points)
    sine = (torch.cross(hip, shoulder, dim=-1) * up).sum(-1)
    cosine = (hip * shoulder).sum(-1)
    return torch.atan2(sine, cosine)


def describe(points):
    up, side, shoulder, forward = axes(points)
    directions = points[..., 4:, :] - points[..., :4, :]
    valid = ((directions.norm(dim=-1) > 1e-5).all(-1)
             & (side.norm(dim=-1) > .99) & (shoulder.norm(dim=-1) > .99)
             & (up.norm(dim=-1) > .99))
    if not valid.all():
        raise ValueError('Degenerate shoulder/hip/limb geometry')
    basis = torch.stack((side, up, forward), dim=-1)
    coordinates = normalize(directions, dim=-1) @ basis
    return coordinates.flatten(-2).numpy(), twist(points).numpy()


def wrap(angle):
    return np.arctan2(np.sin(angle), np.cos(angle))


class Prior:
    def __init__(self, bank):
        self.scale = bank['scale']
        self.labels = bank['labels']
        self.features = bank['features']
        self.balance = bank['balance']
        self.tree = cKDTree(self.features / self.scale)
        self.global_center = float(np.angle(np.average(np.exp(1j * self.labels), weights=self.balance)))

    def predict(self, features):
        distances, ids = self.tree.query(features / self.scale, k=NEIGHBOURS, workers=1)
        # Set the local bandwidth from the neighbourhood, then use person-balanced frame weights.
        bandwidth = distances[:, -1:].clip(.25)
        weights = np.exp(-2 * (distances / bandwidth)**2) * self.balance[ids]
        weights /= weights.sum(1, keepdims=True)
        observed = self.labels[ids]
        center = np.angle((weights * np.exp(1j * observed)).sum(1))
        sigma = np.sqrt((weights * wrap(observed - center[:, None])**2).sum(1))
        return center, sigma.clip(np.deg2rad(MIN_SIGMA_DEG)), distances[:, -1]


def metrics(labels, center):
    errors = np.rad2deg(abs(wrap(labels - center)))
    valid_sign = abs(labels) >= np.deg2rad(10)
    predicted = np.broadcast_to(center, labels.shape)
    return dict(mae_deg=float(errors.mean()), p90_abs_deg=float(np.percentile(errors, 90)),
                sign_correct=int((np.sign(labels[valid_sign]) == np.sign(predicted[valid_sign])).sum()),
                sign_total=int(valid_sign.sum()))


def main():
    torch.set_num_threads(1)
    folder = ROOT.parent / 'EgoSMPLX/data/UnrealEgo_RW_Train'
    prepared = folder / 'prepared'
    samples, metadata = prepared / 'samples.npz', prepared / 'metadata.json'
    split_file = folder / 'official_splits/UnrealEgoData_rw.zip'
    provenance = read(RUN.parent / '2026-11-23_rw_joint_ranges/evidence/survey.json')
    digests = dict(samples=sha(samples), metadata=sha(metadata), splits=sha(split_file))
    assert digests['samples'] == provenance['sources']['Train']['samples_sha256']
    assert digests['metadata'] == provenance['sources']['Train']['meta_sha256']
    assert digests['splits'] == read(RUN.parent / '2026-11-23_rw_joint_ranges/evidence/prior.json')['split_sha256']
    with zipfile.ZipFile(split_file) as z:
        splits = {k: set(z.read(f'UnrealEgoData_rw/{k}.txt').decode().splitlines())
                  for k in ('train', 'validation', 'test')}
    people = {k: {seq.split('/')[2] for seq in ids} for k, ids in splits.items()}
    assert sum(map(len, people.values())) == len(set.union(*people.values()))
    names = read(metadata)['fit_joint_names']
    with np.load(samples) as z:
        seq, frame, eye = (z[k] for k in ('source_sequence', 'frame_index', 'camera_side'))
        points = z['keypoints3d_fit'][:, [names.index(name) for name in JOINTS]]
    assert set(seq) == splits['train'] | splits['validation']
    views = [np.flatnonzero(eye == side) for side in ('left', 'right')]
    views = [ids[np.lexsort((frame[ids], seq[ids]))] for ids in views]
    left, right = views
    assert np.array_equal(seq[left], seq[right]) and np.array_equal(frame[left], frame[right])
    assert len(set(zip(seq[left], frame[left]))) == len(left)
    features, labels = describe(torch.from_numpy(points[left]).double())
    right_features, right_labels = describe(torch.from_numpy(points[right]).double())
    stereo_max_deg = float(np.rad2deg(abs(wrap(labels - right_labels)).max()))
    stereo_feature_max = float(abs(features - right_features).max())
    assert stereo_max_deg < .05 and stereo_feature_max < .001
    sequences = seq[left]
    subset = {k: np.flatnonzero(np.isin(sequences, list(ids))) for k, ids in splits.items() if k != 'test'}
    assert all(len(ids) == provenance['partitions'][k]['frames'] for k, ids in subset.items())
    start = np.flatnonzero(np.r_[True, sequences[1:] != sequences[:-1], True])
    sampled = []
    for begin, end in zip(start[:-1], start[1:]):
        if sequences[begin] in splits['train']:
            sampled.extend(np.linspace(begin, end - 1, min(end - begin, BANK_FRAMES), dtype=int))
    subjects = np.array([sequences[i].split('/')[2] for i in sampled])
    _, inverse, counts = np.unique(subjects, return_inverse=True, return_counts=True)
    bank = dict(features=features[sampled], labels=labels[sampled], balance=1 / counts[inverse],
                scale=features[subset['train']].std(0).clip(.10))
    path = OUT / 'neighbours.npz'
    with path.open('xb') as f:
        np.savez_compressed(f, **bank)
    model = Prior(bank)
    held_out = subset['validation']
    center, sigma, radius = model.predict(features[held_out])
    val_labels = labels[held_out]
    record = dict(inputs_sha256=digests, bank_sha256=sha(path), sequence_cap=BANK_FRAMES,
                  neighbours=NEIGHBOURS, min_sigma_deg=MIN_SIGMA_DEG,
                  train_sequences=len(splits['train']), train_subjects=sorted(people['train']),
                  validation_subjects=sorted(people['validation']), test_subjects=sorted(people['test']),
                  training_pairs=len(subset['train']), validation_pairs=len(held_out), bank_pairs=len(sampled),
                  stereo_max_twist_difference_deg=stereo_max_deg, stereo_max_feature_difference=stereo_feature_max,
                  global_center_deg=float(np.rad2deg(model.global_center)),
                  training_twist_quantiles_deg=np.percentile(np.rad2deg(labels[subset['train']]), [5, 50, 95]).tolist(),
                  validation=dict(zero=metrics(val_labels, 0.), global_center=metrics(val_labels, model.global_center),
                                  conditional=metrics(val_labels, center), median_sigma_deg=float(np.rad2deg(np.median(sigma))),
                                  radius_quantiles=np.percentile(radius, [50, 90, 99]).tolist()),
                  command='bash runs/2026-11-30_v7_rw_torso_prior/run.sh prior', exit_status=0)
    write(EVIDENCE / 'training.json', record)
    print(record)


if __name__ == '__main__':
    main()
