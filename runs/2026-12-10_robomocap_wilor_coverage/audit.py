"""Audit archived WiLoR coverage and wrist changes in the RoboMoCap window."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[1]
OUT = ROOT / 'outputs'
ORIGINAL = OUT / 'robomocap_10h_3s_20261208'
OFFICIAL_22 = OUT / 'robomocap_v10h_official22_full_20261209'
DIAGNOSIS = OUT / 'robomocap_silhouette_diagnosis_20261209/frames.json'
SIDES = ('left', 'right')


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def coverage(directory):
    path = directory / 'evidence/hands.json'
    hand_log = read(path)
    assert hand_log['exit_status'] == 0
    samples, observations = hand_log['samples'], hand_log['observations']
    rows = [read(row) for row in sorted((directory / 'rows').glob('robo*.json'))]
    cases = [row['key'] for row in rows]
    assert len(cases) == 90 and set(cases) == set(samples) == set(observations)
    records = []
    boxes = Counter()
    states = Counter()
    used_files = set()
    for row in rows:
        key = row['key']
        records.append(dict(key=key, status=row['status'], hands={}))
        for side, sample in samples[key].items():
            if sample['status'] != 'WiLoR':
                continue
            file = directory / 'hands' / f"{key}_{sample['eye']}_{side}.npz"
            assert digest(file) == sample['sha256']
            used_files.add(file)
            records[-1]['hands'][side] = dict(
                eye=sample['eye'], view=sample['input_view'], score=sample['box']['confidence'],
                detector_side=sample['box']['detector_side'],
                side_corrected=sample['side_corrected'], output_sha256=sample['sha256'])
        assert set(row['matched']) == set(records[-1]['hands'])
        found = [q['status'] for eye in observations[key].values() for view in eye.values()
                 for q in view['detections']]
        boxes.update(found)
        states[len(row['matched'])] += 1
        records[-1]['detections'] = dict(Counter(found))
    assert used_files == set((directory / 'hands').glob('*.npz'))
    summary = dict(archive=directory.name, hands_log_sha256=digest(path),
                   mapped_frames=len(cases), total_model_outputs=len(used_files),
                   hands=[sum(side in r['hands'] for r in records) for side in SIDES],
                   frames_by_hand_count=dict(states), boxes=dict(boxes),
                   frames_with_no_boxes=sum(not r['detections'] for r in records),
                   status_on_matched=dict(Counter(r['status'] for r in records if r['hands'])))
    return summary, records


def verify_angles(records):
    pose_path = ORIGINAL / 'smoothing_20261209/verified_poses.npz'
    with np.load(pose_path, allow_pickle=False) as data:
        poses, frames = data['pose'], data['frames']
        assert [f'robo{i:04d}' for i in frames] == [r['key'] for r in records]
    diagnosed = read(DIAGNOSIS)
    assert frames.tolist() == [r['frame'] for r in diagnosed]
    matched = np.array([[s in r['hands'] for s in SIDES] for r in records])
    wrist = poses[:, 19:21]
    fingers = poses[:, 23:].reshape(-1, 2, 15, 3)
    assert np.array_equal(np.any(wrist != 0, axis=-1), matched)
    assert np.array_equal(np.any(fingers != 0, axis=(2, 3)), matched)
    deg = np.rad2deg(np.linalg.norm(wrist, axis=-1))
    assert np.allclose(deg, [r['wrist_deg']['v10h'] for r in diagnosed])
    section = np.array([[r['wrist_min_mm'][k] for k in ('before_hand', 'raw', 'final', 'diagnostic_wrist_zero')]
                        for r in diagnosed])
    thin = section[:, :3] < .75 * section[:, 3:]
    assert not thin[:, 0].any() and (thin[:, 1] <= matched).all()
    local = Rotation.from_rotvec(wrist.reshape(-1, 3)).as_matrix().reshape(-1, 2, 3, 3)
    delta = local[:-1].transpose(0, 1, 3, 2) @ local[1:]
    jump = np.rad2deg(Rotation.from_matrix(delta.reshape(-1, 3, 3)).magnitude()).reshape(-1, 2)
    change = matched[:-1] != matched[1:]
    for record, angles, low in zip(records, deg, thin):
        record.update(raw_wrist_deg=angles.tolist(), wrist_narrowed_25_percent=low.tolist())
    return dict(verified_pose_sha256=digest(pose_path), source_geometry_sha256=digest(DIAGNOSIS),
                sides=list(SIDES), wrist_and_finger_poses_written_only_on_matches=True,
                frames_narrowed_more_than_25_percent=thin.any(axis=2).sum(axis=0).tolist(),
                matched_wrists_above_100_deg=((deg > 100) & matched).sum(axis=0).tolist(),
                adjacent_match_switches=change.sum(axis=0).tolist(),
                match_switch_wrist_rotation_median_deg=[float(np.median(jump[change[:, i], i])) for i in range(2)],
                example=next(r for r in diagnosed if r['frame'] == 162))


def main():
    own, own_records = coverage(ORIGINAL)
    official22, official22_records = coverage(OFFICIAL_22)
    check = verify_angles(own_records)
    evidence = dict(command=f'python -B {Path(__file__).relative_to(ROOT)}', exit_status=0,
                    own_inference=own, official_22_projection_input=official22,
                    wrist_analysis=check, own_frames=own_records, official_22_frames=official22_records)
    (RUN / 'evidence/coverage.json').write_text(json.dumps(evidence, indent=2) + '\n')
    print(json.dumps({k: v for k, v in evidence.items() if not k.endswith('_frames')}, indent=2))


if __name__ == '__main__':
    main()
