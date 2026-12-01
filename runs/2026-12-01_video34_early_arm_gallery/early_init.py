"""Fit all single frames independently from the archived root and neutral body."""
import os
from pathlib import Path
import sys
import numpy as np
import torch

RUN = Path(__file__).resolve().parent
CLIP = os.environ['DOWNSIGHT_ARM_CLIP']
SHARD = ('003','004').index(CLIP)
OUT = RUN.parents[1]/'outputs/video34_early_arm_gallery'/CLIP
sys.path.insert(0, str(RUN.parent/'2026-12-01_video004_shoulder_hinge'))
from fit_arms import body_reference, gate, src, Hinge, read, sha, write
from geometry import rotation

SEEDS = [(0,0),(65,-65),(-65,65)]
MODES = ('control','hinge')
STEPS = 1800
CHECKPOINTS = (600,1200,1800)


def load_baseline():
    source = gate.OUT/'fit'/str(SHARD)
    receipt = read(gate.RUN/'evidence/inputs.json')
    indexed = read(source/'selected.json')
    diagnostic = read(source/'diagnostic_20000.json')
    rows = read(source/'prepared.json')['items']
    keys = [f'v{CLIP}_{i:02d}' for i in range(1,11)]
    assert keys==[r['pair'] for r in rows]==[r['pair'] for r in indexed]==[r[0] for r in diagnostic['ids']]
    assert all(diagnostic['selected_feasible']) and all('failed' not in r for r in indexed)
    hashes = dict(baseline=sha(source/'selected.npz'),prepared=sha(source/'prepared.json'),
                  protocol=sha(source/'protocol.json'),cameras=[sha(p) for p in gate.cameras()],
                  baseline_selection=sha(source/'selected.json'))
    archived = read(gate.RUN/'evidence/wrists.json')
    assert hashes['baseline']==archived['fits'][SHARD]['selected_sha256']
    assert hashes['prepared']==receipt['shards'][str(SHARD)] and hashes['protocol']==receipt['protocol_sha256']
    assert hashes['cameras']==receipt['cameras']
    return rows,read(source/'protocol.json'),hashes


def main():
    torch.set_num_threads(1)
    rows,cfg,hashes = load_baseline()
    model, camera = src.v3.ref.common.setup_model()
    body_reference.prev.base.fit.camera_files = gate.cameras
    groups = [(mode,seed) for mode in MODES for seed in SEEDS]
    p = body_reference.TorsoOnly(rows*len(groups), cfg, model, camera)
    rest = p.fk.rest.numpy().astype(float)
    hinges = [Hinge(rest, row['points'], p.cameras, t.numpy()) for row,t in zip(rows,p.transforms)]
    count = len(rows)
    tensor = lambda x: torch.as_tensor(np.asarray(x),dtype=torch.float32)
    normal = tensor([h.normal.numpy() for h in hinges]*len(groups))
    confidence = tensor([h.confidence.numpy() for h in hinges]*len(groups))
    sign = hinges[0].sign.float()
    basis = hinges[0].basis.float()
    axes = basis[:,:,2]*sign[:,:1]
    enabled = tensor([float(mode=='hinge') for mode,seed in groups]).repeat_interleave(count)
    ids = p.body_ids.tolist()
    init_path = gate.OUT/'fit'/str(SHARD)/'initialization.json'
    init = read(init_path)
    assert np.allclose(p.tr[:count].detach(), init['initial_parameters'][2],atol=1e-6)
    assert np.allclose(p.global0[:count],init['global0'],atol=1e-6)
    with torch.no_grad():
        for group,(_,seed) in enumerate(groups):
            for start,s,e,angle in zip((15,16),(16,17),(18,19),seed):
                axis = rest[e]-rest[s]
                rotvec = np.deg2rad(angle)*axis/np.linalg.norm(axis)
                sl = slice(group*count,(group+1)*count)
                p.bodyvar[sl,ids.index(start)] = tensor(rotvec)
                p.bodyvar[sl,ids.index(e-1)] = tensor(-rotvec)
    optimizer = torch.optim.Adam([{'params':[p.bodyvar]}, {'params':[p.delta]}, {'params':[p.tr]}])
    snapshots = {}
    for step in range(STEPS+1):
        optimizer.zero_grad(set_to_none=True)
        xyz,head,beta = p.forward()
        objective,valid,_ = p.objective((xyz,head,beta))
        body = p.parameters()[0]
        local = rotation(body)
        torso = rotation(p.delta)@rotation(p.global0)@local[:,2]@local[:,5]@local[:,8]
        upper = torso[:,None]@local[:,[12,13]]@local[:,[15,16]]
        hinge_axis = (upper@axes[...,None]).squeeze(-1)
        cos = (hinge_axis*normal).sum(-1).clamp(-1,1)
        elbow = basis.transpose(-1,-2)@local[:,[17,18]]@basis
        flex = torch.atan2(elbow[:,:,1,0],elbow[:,:,0,0])
        side = torch.atan2(-elbow[:,:,2,0],torch.linalg.vector_norm(elbow[:,:,:2,0],dim=-1))
        limits = ((-flex-np.deg2rad(15)).relu().square()+(side.abs()-np.deg2rad(20)).relu().square())
        prior = (confidence*(1-cos)+limits).sum(-1)
        loss = objective + .018*enabled*prior
        if step in CHECKPOINTS:
            assert valid.all()
            snapshots[str(step)] = torch.cat((body,p.delta[:,None],p.tr[:,None]),1).detach().numpy().copy()
        if step==STEPS:
            break
        loss.sum().backward()
        for group,lr in zip(optimizer.param_groups,(.016,.009,.0025)):
            group['lr']=lr*(1 if step<800 else .35 if step<1450 else .12)
        optimizer.step()
        with torch.no_grad():
            p.bodyvar.mul_((p.caps[None]/p.bodyvar.norm(dim=-1).clamp_min(1e-8)).clamp_max(1)[...,None])
    out = OUT/'checkpoints.npz'
    np.savez(out,**snapshots)
    write(OUT/'fit.json',dict(sources=hashes,initialization_sha256=sha(init_path),seeds=SEEDS,
          modes=MODES,steps=STEPS,checkpoints=CHECKPOINTS,parameters_sha256=sha(out),exit_status=0))
    print('Fit finished', flush=True)


if __name__=='__main__':
    main()
