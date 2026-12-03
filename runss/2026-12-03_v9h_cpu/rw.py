"""Compute a fresh v9h selection on archived UnrealEgo-RW100 inputs."""
import sys
import os
import argparse
import json
from pathlib import Path
from time import monotonic
import numpy as np
from egosmplx_pipeline.io import read, sha
ROOT = Path(__file__).resolve().parents[2]
OLD = ROOT/'runs'
OUT = ROOT/'outputs/v9h_v9_dv3_rw100_20261203'
BODY = ROOT/'outputs/golden_d_v7_rw100'
RUN = Path(__file__).resolve().parent
SIDES = ('left','right')
def arm_modules():
    os.environ['DOWNSIGHT_ARM_CLIP'] = '004'
    sys.path[:0] = [str(OLD / '2026-12-01_video34_early_arm_gallery')]
    import early_init as early
    return early


def cases_for(shard):
    folder = BODY / str(shard)
    bundle = read(BODY / f'input_{shard}.json')
    prepared = read(folder / 'prepared.json')['items']
    receipt = read(folder / 'selection.json')
    assert sha(folder / 'selected.npz') == receipt['selected_sha256']
    assert receipt['exit_status'] == 0
    assert read(folder / 'fit_complete.json')['steps'] == 20000
    assert [r['pair'] for r in bundle['items']] == [r['pair'] for r in prepared] == [r['pair'] for r in receipt['rows']]
    cases = {}
    with np.load(folder / 'selected.npz') as params:
        for row, result in zip(prepared, receipt['rows']):
            assert result['status'] == 'ok'
            index = result['index']
            pack = {k: params[k][index] for k in ('betas', 'global0')}
            assert not pack['betas'].any()
            pose = np.vstack([params[k][index].reshape(-1, 3) for k in ('body_pose', 'delta', 'translation')]
                             + [np.zeros((30, 3), params['body_pose'].dtype)])
            views = [np.asarray(row['inputs']['views'][s]['camera']['left_to_view']) for s in SIDES]
            cases[row['pair']] = dict(row=row, body=pose, pack=pack, views=views)
    return cases, bundle, folder


def bind(shard):
    early = arm_modules()
    cases, bundle, folder = cases_for(shard)
    dest = OUT / str(shard)
    cameras = lambda: list(map(Path, bundle['cameras']))
    rows = [c['row'] for c in cases.values()]
    cfg = read(folder / 'protocol.json')
    baseline = lambda: (rows, cfg, dict(poses=sha(folder/'selected.npz'), prepared=sha(folder/'prepared.json')))
    early.CLIP, early.SHARD, early.OUT, early.load_baseline = '004', 0, dest, baseline
    early.gate.OUT = early.gate.RUN = dest
    early.gate.cameras = cameras
    early.gate.inputs = lambda: (cases, {})
    early.src.OUT = OUT
    return early, cases, folder, dest, cfg, cameras



def main(args):
    early,cases,folder,dest,cfg,camera_files = bind(args.shard)
    sys.path.insert(0,str(RUN.parent/'2026-12-02_golden_d_v9h'))
    import torch
    import v9h
    import fast_cpu
    from fit_arms import elbow_model, prior, mat, rv, proj
    torch.set_num_threads(1)
    src = early.src
    src.OUT = OUT
    samples = read(OUT/'evidence/hands.json')['samples']
    model,Camera = src.v3.ref.common.setup_model()
    layer = model.layer['neutral'].eval()
    rest = (layer.J_regressor@layer.v_template).numpy().astype(float)
    faces = np.asarray(model.face,np.int32)
    parts = proj.groups(layer,faces)
    means = layer.pose_mean.numpy().reshape(-1,3)[25:]
    neutral = np.zeros((53,3),np.float32)
    neutral[23:] = -means
    _,rh = src.mesh(layer,neutral,dict(betas=np.zeros(10),global0=np.zeros(3)))
    cameras = [Camera(p) for p in camera_files()]
    checkpoints = dict(np.load(dest/'checkpoints.npz'))
    truth = read(src.v3.prev.ref.SOURCE/'reference.json')
    obs = src.v3.prev.ref.common.OBS
    indices = np.asarray(src.v3.prev.ref.common.NATIVE_IDS)[obs]
    for key,case in cases.items():
        if args.keys and key not in args.keys: continue
        target_file = args.output/(key+'.json')
        if target_file.exists(): continue
        start = monotonic()
        pack,original = case['pack'],case['body']
        mesh = lambda pose:src.mesh(layer,pose,pack)
        sample = samples[key]
        sides = [s for s in SIDES if sample[s]['status']=='WiLoR']
        receipts = early.gate.receipts_for_attachment(key,sample)
        def attach(pose):
            if not sides: return pose
            world = prior.fk(pose,pack,rest,layer.parents.numpy())[1]
            return src.attach(pose,layer,means,rh,case['views'],receipts,key,world)[0]
        path = dest/'v9h'/(key+'_forearm.json')
        if not path.exists():
            path = dest/'v9h_pre_shoulder'/(key+'_forearm.json')
        archive = read(path)
        ranks = []
        for index,t in enumerate(archive['trials']):
            if t['passes']:
                wrist = [t['hand']['sides'][s]['wrist_local_deg'] for s in sides]
                a,b = t['body'],t['hand']
                tie = a['sharp']+b['sharp']+.3*((a['plane'] or 0)+(b['plane'] or 0))
                ranks.append((float(np.mean(wrist)) if wrist else 0.,tie,index))
        selected = None
        incoming = attach(original)
        for _,_,index in sorted(ranks):
            t = archive['trials'][index]
            mode,seed,step = t['start'].split('_')
            group = early.MODES.index(mode)*len(early.SEEDS)+int(seed)
            pose = original.copy()
            pose[:23] = checkpoints[step][len(cases)*group+list(cases).index(key)]
            for i,s in enumerate(SIDES):
                elbow = elbow_model.Elbow(rest,i)
                angles = elbow.decompose(mat(pose[17+i]))
                twist = t['target_twist']
                angles[2] = archive['base']['elbow'][s]['twist_deg'] if twist=='original' else twist
                pose[17+i] = rv(elbow.compose(angles))
            posed = attach(pose)
            counts = fast_cpu.whole_counts(mesh(posed)[0],faces,parts)
            if all(v<=archive['whole_mesh_base'][k] for k,v in counts.items()):
                selected,incoming = index,posed
                break

        pre_time = monotonic()-start
        fn = v9h.select if args.reference else fast_cpu.select
        final,receipt = fn(selected,incoming,case=case,matched_hands=sides,model=model,camera_type=Camera,
                          cameras=cameras,cfg=cfg,mesh=mesh,attach=attach)
        joints = mesh(final)[1][indices]
        target = np.asarray(truth[key]['gt'])[obs]
        before = read(OUT/'rows'/('v9h_'+key+'.json'))
        err = 1000*np.linalg.norm(joints-target,axis=1)
        pa = 1000*np.linalg.norm(src.v3.prev.align(joints,target)-target,axis=1)
        delta = float(max(abs(err-before['joint_errors_mm']).max(),abs(pa-before['joint_pa_mm']).max()))
        row = dict(key=key,original_seconds=before['seconds'],seconds=monotonic()-start,parent_seconds=pre_time,
                   choice=selected,status=receipt['status'],previous_status=before['status'],
                   joint_error_delta_mm=delta,pa_mm=float(pa.mean()),nonpa_mm=float(err.mean()),
                   matched=sides,pose_sha256=__import__('hashlib').sha256(final.tobytes()).hexdigest(),
                   audit=receipt.get('audit'),pairs=receipt.get('combinations_checked'),
                   coarse_seconds=receipt.get('coarse_seconds'),joint_seconds=receipt.get('joint_seconds'))
        assert selected==before['choice'] and row['status']==before['status'] and delta<.001, row
        target_file.write_text(json.dumps(row,indent=2)+'\n')
        print(key,receipt['status'],round(row['seconds'],3),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('shard',type=int)
    parser.add_argument('output',type=Path)
    parser.add_argument('keys',nargs='*')
    parser.add_argument('--reference',action='store_true')
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    main(args)
