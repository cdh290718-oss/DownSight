"""Select the exact wrist-ranked v8h input and run the optimized v9h CPU search."""
import sys

import cv2
import numpy as np

from paths_local import OUT, ROOT, SIDES, read, sha, write
import arm_job


def solve():
    sys.argv[1] = '004'
    sys.path.insert(0, str(ROOT/'runss/2026-12-02_arm_wrist_rank'))
    import rank
    sys.path.insert(0, str(ROOT/'runss/2026-12-02_golden_d_v9h'))
    import fast_cpu as v9h

    early = arm_job.early
    early.torch.set_num_threads(1)
    cv2.setNumThreads(1)
    selector = rank.old.selector
    selector.folds_pass = rank.old.skip_fold_count_veto
    # Use the v9h broad-phase implementation with the unchanged strict triangle test.
    selector.ShoulderSurface = v9h.Surface
    selector.full_counts = v9h.whole_counts
    src = early.src
    src.OUT = OUT
    model, Camera = src.v3.ref.common.setup_model()
    layer = model.layer['neutral'].eval()
    faces = np.asarray(model.face, dtype=np.int32)
    parts = rank.proj.groups(layer, faces)
    parents = layer.parents.numpy()
    rest = (layer.J_regressor@layer.v_template).numpy().astype(float)
    means = layer.pose_mean.numpy().reshape(-1, 3)[25:]
    neutral = np.zeros((53, 3), dtype=np.float32)
    neutral[23:] = -means
    _, rest_hands = src.mesh(layer, neutral, dict(betas=np.zeros(10), global0=np.zeros(3)))
    cameras = [Camera(path) for path in early.gate.cameras()]
    _, cfg, _ = arm_job.baseline()
    cases, inputs = arm_job.inputs()
    with np.load(OUT/'checkpoints.npz') as data:
        checkpoints = dict(data)
    samples = read(OUT/'evidence/hands.json')['samples']
    dest = OUT/'poses'
    for index, (key, case) in enumerate(cases.items()):
        receipt_path = dest/(key+'.json')
        if receipt_path.exists():
            continue
        trials_path = OUT/(key+'_forearm.json')
        if not trials_path.exists():
            selector.select(index, OUT)
        archive = read(trials_path)
        pack, original = case['pack'], case['body']
        sides = [side for side in SIDES if samples[key][side]['status'] == 'WiLoR']
        receipts = early.gate.receipts_for_attachment(key, samples[key])

        def mesh(pose):
            return src.mesh(layer, pose, pack)

        def attach(body):
            world = rank.ref.prior.fk(body, pack, rest, parents)[1]
            return src.attach(body, layer, means, rest_hands, case['views'], receipts, key, world)[0]

        ranks = []
        for n, trial in enumerate(archive['trials']):
            if trial['passes']:
                wrists = [trial['hand']['sides'][side]['wrist_local_deg'] for side in sides]
                ranks.append((float(np.mean(wrists)) if wrists else 0., rank.old.score(trial), n))

        incoming = attach(original)
        choice = None
        for _, _, n in sorted(ranks):
            trial = archive['trials'][n]
            mode, start, step = trial['start'].split('_')
            group = early.MODES.index(mode)*len(early.SEEDS)+int(start)
            body = original.copy()
            body[:23] = checkpoints[step][group*len(cases)+index]
            for j, side in enumerate(SIDES):
                elbow = selector.elbow_model.Elbow(rest, j)
                angles = elbow.decompose(rank.mat(body[17+j]))
                twist = trial['target_twist']
                angles[2] = archive['base']['elbow'][side]['twist_deg'] if twist == 'original' else twist
                body[17+j] = selector.rv(elbow.compose(angles))
            pose = attach(body)
            counts = v9h.whole_counts(mesh(pose)[0], faces, parts)
            if all(v <= archive['whole_mesh_base'][k] for k, v in counts.items()):
                choice, incoming = n, pose
                break
        assert choice is not None or archive['selected'] is None
        pose, receipt = v9h.select(choice, incoming, case=case, matched_hands=sides,
                                  model=model, camera_type=Camera, cameras=cameras,
                                  cfg=cfg, mesh=mesh, attach=attach)
        assert pose.shape == (53, 3) and np.isfinite(pose).all()
        if choice is not None:
            assert np.array_equal(pose, incoming)
        pose_path = dest/(key+'.npy')
        np.save(pose_path, pose)
        receipt.update(frame=key, method='golden-d-2d-v9h', v8h_choice=choice, matched_hands=sides,
                       v9h_sha256=sha(pose_path), body_input_sha256=inputs['selected_sha256'],
                       v8h_trials_sha256=sha(trials_path), global0=pack['global0'].reshape(3).tolist(),
                       betas=pack['betas'].tolist(), heading=(rank.mat(original[21])@rank.mat(pack['global0'])).tolist())
        temporary = receipt_path.with_suffix('.json.tmp')
        write(temporary, receipt)
        temporary.replace(receipt_path)
        print(key, receipt['status'], flush=True)
