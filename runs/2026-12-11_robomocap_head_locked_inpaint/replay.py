"""Replay selective Flow Matching while locking the original head motion."""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

from egosmplx_pipeline.io import read, sha, write


RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[1]
PREVIOUS = ROOT / 'outputs/robomocap_flow_frame_inpaint_continuity_20261211'
OUT = ROOT / 'outputs/robomocap_head_locked_inpaint_20261211'


def load_inpaint():
    path = RUN.parent / '2026-12-11_robomocap_flow_frame_inpaint/inpaint.py'
    spec = spec_from_file_location('robomocap_frame_inpaint', path)
    mod = module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def head_chain(parents):
    parent, result = 15, []
    while parent > 0:
        result.append(parent)
        parent = int(parents[parent])
    return [0, *reversed(result)]


def preserve_head(interpolate, chain):
    """Keep the locals and the root translation that determine the head."""
    def build(pose, pelvis, time, gaps):
        blended, _, active = interpolate(pose, pelvis, time, gaps)
        blended[:, chain] = pose[:, chain]
        active[:, chain] = False
        active[:, -1] = False
        return blended, pelvis.copy(), active
    return build


def head_pose(local, translation, chain, rest):
    point = rest[0] + translation
    facing = local[:, 0].copy()
    for parent, child in zip(chain, chain[1:]):
        point = point + (facing @ (rest[child] - rest[parent]))
        facing = facing @ local[:, child]
    return facing, point


def distances(rotations, points, original_rot, original_points):
    diff = original_rot.transpose(0, 2, 1) @ rotations
    degrees = np.rad2deg(Rotation.from_matrix(diff).magnitude())
    mm = np.linalg.norm(points - original_points, axis=1) * 1000
    return dict(angle_deg=degrees.tolist(), center_mm=mm.tolist(),
                max_angle_deg=float(degrees.max()), max_center_mm=float(mm.max()))


def main():
    inpaint = load_inpaint()
    weights = ROOT.parent / 'EgoSMPLX/common/utils/human_model_files/smplx/SMPLX_NEUTRAL.npz'
    with np.load(weights, allow_pickle=False) as saved:
        parents = saved['kintree_table'][0, :22].astype(int)
        rest = (saved['J_regressor'] @ saved['v_template'])[:22]
    chain = head_chain(parents)
    assert chain == [0, 3, 6, 9, 12, 15]

    # The shared renderer labels the corresponding parameters as full body.
    # This run uses the same gaps with the head's parent chain locked.
    if '--verify-only' not in sys.argv:
        inpaint.OUT = OUT
        inpaint.interpolate = preserve_head(inpaint.interpolate, chain)
        inpaint.main()

    before = read(PREVIOUS / 'verification.json')
    after = read(OUT / 'verification.json')
    assert after['frames'] == before['frames']
    assert [r['frames'] for r in after['intervals']] == [r['frames'] for r in before['intervals']]
    for row in after['intervals']:
        if row['channels'] == 'fullbody':
            row['channels'] = 'limbs_and_collars'
    old_path = PREVIOUS / 'inpainted_poses.npz'
    new_path = OUT / 'inpainted_poses.npz'
    assert sha(old_path) == before['twists_sha256'] and sha(new_path) == after['twists_sha256']
    with np.load(old_path, allow_pickle=False) as old, np.load(new_path, allow_pickle=False) as data:
        frame_ids = data['frames']
        assert np.array_equal(old['frames'], frame_ids)
        assert not data['replace'][:, chain].any() and not data['replace'][:, -1].any()
        origin_r = data['original_rotations']
        origin_t = data['original_translation']
        reference_r, reference_t = head_pose(origin_r, origin_t, chain, rest)
        measurements = {}
        for name, source in (('previous_flow', old), ('head_locked_flow', data)):
            rotations, translation = source['flow_rotations'], source['flow_translation']
            head_r, head_t = head_pose(rotations, translation, chain, rest)
            measurements[name] = distances(head_r, head_t, reference_r, reference_t)
        assert np.array_equal(data['flow_rotations'][:, chain], origin_r[:, chain])
        assert np.array_equal(data['flow_translation'], origin_t)
        assert measurements['head_locked_flow']['max_center_mm'] < .00001
        assert measurements['head_locked_flow']['max_angle_deg'] < .00001
        changed = data['replace'].any(1)
    proof = dict(exit_status=0, model_sha256=sha(weights), frames=frame_ids.tolist(), locked_chain=chain,
                 preserved_pelvis_translation=True, measured=measurements,
                 previous_result_sha256=sha(PREVIOUS / 'verification.json'),
                 previous_scores=before['scores'], repaired_frames=frame_ids[changed].tolist())
    write(OUT / 'verification.json', after)
    write(OUT / 'head.json', proof)
    for k, item in measurements.items():
        print(k, item['max_angle_deg'], item['max_center_mm'], flush=True)


if __name__ == '__main__':
    main()
