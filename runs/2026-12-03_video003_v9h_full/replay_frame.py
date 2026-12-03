"""Replay one frame from the Video 003 v8h batch archive into a fresh directory."""
import argparse
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

from egosmplx_pipeline.golden_d_views import write_floor_views

ROOT = Path(__file__).resolve().parents[2]
RUN = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument('frame',type=int,choices=range(792),metavar='FRAME')
frame = parser.parse_args().frame
key = f'v003_f{frame:04}'
os.environ['V8H_BATCH'] = f'b{frame//20*20:04}' if frame < 290 else f'b{290+(frame-290)//20*20:04}'
sys.path[:0] = [str(ROOT/('runs/2026-12-02_video003_v8h_5s' if frame < 290 else 'runs/2026-12-03_video003_v9h_full')),str(ROOT/'runss/2026-12-02_video004_new_arms')]
from paths_local import OUT, SIDES, read, sha, write
import arm_job
from fit_arms import elbow_model, prior, mat, rv, proj
sys.path.insert(0, str(ROOT/'runss/2026-12-02_golden_d_v9h'))
import fast_cpu as v9h


def main():
    src = arm_job.early.src
    arm_job.early.CLIP = '003'
    arm_job.early.torch.set_num_threads(1)
    src.OUT = OUT
    cases,_ = arm_job.inputs()
    _,cfg,_ = arm_job.baseline()
    case = cases[key]
    model,Camera = src.v3.ref.common.setup_model()
    layer = model.layer['neutral'].eval()
    rest = (layer.J_regressor@layer.v_template).numpy().astype(float)
    pack,original = case['pack'],case['body']
    mesh = lambda pose:src.mesh(layer,pose,pack)
    meta = read(OUT/'panels'/(key+'.json'))
    archive = read(OUT/(key+'_forearm.json'))
    samples = read(OUT/'evidence/hands.json')['samples'][key]
    sides = [s for s in SIDES if samples[s]['status']=='WiLoR']
    assert sides==meta['matched_hands']
    receipts = arm_job.early.gate.receipts_for_attachment(key,samples)
    means = layer.pose_mean.numpy().reshape(-1,3)[25:]
    neutral = np.zeros((53,3),np.float32)
    neutral[23:] = -means
    _,rh = src.mesh(layer,neutral,dict(betas=np.zeros(10),global0=np.zeros(3)))
    def attach(pose):
        world = prior.fk(pose,pack,rest,layer.parents.numpy())[1]
        return src.attach(pose,layer,means,rh,case['views'],receipts,key,world)[0]
    # Recreate the same v8h winner from eligible candidates and the archived checkpoints.
    ranks = []
    for index,t in enumerate(archive['trials']):
        if t['passes']:
            wrist = [t['hand']['sides'][s]['wrist_local_deg'] for s in sides]
            a,b = t['body'],t['hand']
            tie = a['sharp']+b['sharp']+.3*((a['plane'] or 0)+(b['plane'] or 0))
            ranks.append((float(np.mean(wrist)) if wrist else 0.,tie,index))
    selected = None
    incoming = attach(original)
    faces = np.asarray(model.face,np.int32)
    parts = proj.groups(layer,faces)
    with np.load(OUT/'checkpoints.npz') as checkpoints:
        for _,_,index in sorted(ranks):
            t = archive['trials'][index]
            mode,start,step = t['start'].split('_')
            group = arm_job.early.MODES.index(mode)*len(arm_job.early.SEEDS)+int(start)
            pose = original.copy()
            pose[:23] = checkpoints[step][len(cases)*group+list(cases).index(key)]
            for i,s in enumerate(SIDES):
                elbow = elbow_model.Elbow(rest,i)
                angles = elbow.decompose(mat(pose[17+i]))
                twist = t['target_twist']
                angles[2] = archive['base']['elbow'][s]['twist_deg'] if twist=='original' else twist
                pose[17+i] = rv(elbow.compose(angles))
            posed = attach(pose)
            counts = v9h.whole_counts(mesh(posed)[0],faces,parts)
            if all(v<=archive['whole_mesh_base'][k] for k,v in counts.items()):
                selected,incoming = index,posed
                break
    assert selected==meta['choice']
    cameras = [Camera(path) for path in arm_job.early.gate.cameras()]
    output,receipt = v9h.select(selected,incoming,case=case,matched_hands=sides,model=model,
                                camera_type=Camera,cameras=cameras,cfg=cfg,mesh=mesh,attach=attach)
    dest = Path(tempfile.mkdtemp(prefix=key+'_',dir=ROOT/'outputs/video003_v9h_full/v9h'))
    np.save(dest/'v8h.npy',incoming)
    np.save(dest/'v9h.npy',output)
    receipt.update(method='golden-d-2d-v9h',frame=key,v8h_choice=selected,matched_hands=sides,
                   v8h_sha256=sha(dest/'v8h.npy'),v9h_sha256=sha(dest/'v9h.npy'),
                   body_input_sha256=sha(OUT/'fit/0/selected.npz'),v8h_trials_sha256=sha(OUT/(key+'_forearm.json')))
    if selected is not None:
        assert receipt['v8h_sha256']==receipt['v9h_sha256']
    meshes = {'v8h': mesh(incoming)[0], 'v9h': mesh(output)[0]}
    root = mat(original[21]) @ mat(pack['global0'])
    write_floor_views(dest/'floor_views.jpg', meshes, faces, root)
    write(dest/'receipt.json',receipt)
    print((dest/'receipt.json').relative_to(ROOT), flush=True)


if __name__=='__main__':
    main()
