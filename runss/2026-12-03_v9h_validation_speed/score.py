"""Recompute the RW validation CPU stage from archived upstream inputs."""
import argparse
import hashlib
import importlib.util
import inspect
import sys
from pathlib import Path
from time import monotonic
from weakref import WeakKeyDictionary

import cv2
import numpy as np
import torch
from egosmplx_pipeline.io import read, sha, write

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT/'runss'
SOURCE = ROOT/'outputs/v9h_cpu_validation200_20261203'
TRUTH = ROOT/'outputs/stereo_wrist_candidates_20261123/validation_truth.json'
REF = ROOT/'runs/2026-11-23_fullbody_joint_candidates/evidence/validation_results.json'
FAST = RUN/'2026-12-02_golden_d_v9h'
SIDES = ('left','right')


def load(name, path):
    spec = importlib.util.spec_from_file_location(name,path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def handle_unobserved_pixel_groups():
    from fit_arms import Problem
    pixels = Problem.pixels

    def observed(problem,joints):
        scores = pixels(problem,joints)
        for name, mask in problem.masks.items():
            key = name+'_px'
            if not bool(mask.any()):
                # Both reference and candidate have no observations for this group.
                # Give their unused guard the same neutral finite value.
                scores[key] = 0.0
            else:
                assert np.isfinite(scores[key]), (name, scores[key])
        return scores

    Problem.pixels = observed


def cache_smplx_conversion(geometry):
    # ArmMesh converts identical fixed model arrays from float32 to float64
    # on every candidate. Cache those conversions without changing arithmetic.
    mesh_class = geometry.cone.Mesh
    source = inspect.getsource(mesh_class.__init__)
    import textwrap
    source = textwrap.dedent(source)
    first = source.index('    self.rest =')
    last = source.index('    self.parents =')
    converters = """
    return_tuple = static_geometry(layer)
    self.rest, self.template, self.weights, self.correctives = return_tuple
"""
    assert source[first:last].count('as_t(') == 4
    original = mesh_class.__init__.__globals__
    entries = WeakKeyDictionary()

    def static_geometry(layer):
        if layer not in entries:
            as_t = original['as_t']
            entries[layer] = (
                as_t((layer.J_regressor@layer.v_template).detach().numpy()),
                as_t(layer.v_template.detach().numpy()),
                as_t(layer.lbs_weights.detach().numpy()),
                as_t(layer.posedirs.detach().numpy()))
        return entries[layer]

    env = dict(original, static_geometry=static_geometry)
    exec(compile(source[:first]+converters.lstrip('\n')+source[last:],
                 str(geometry.cone.__file__), 'exec'), env)
    mesh_class.__init__ = env['__init__']



def score(output_root,shard,part,implementation):
    rw = load('rw_validation',RUN/'2026-12-03_v9h_cpu/rw.py')
    rw.OUT, rw.BODY = SOURCE, SOURCE/'body'
    early,cases,_,dest,cfg,camera_files = rw.bind(shard)
    handle_unobserved_pixel_groups()
    sys.path.insert(0,str(FAST))
    from collision_cpu import intersections
    geometry = sys.modules['geometry_terms']
    geometry.strict_intersections = sys.modules['fit_arms'].strict_intersections = intersections
    cache_smplx_conversion(geometry)
    fast_cpu = load('validated_selector',implementation)
    from fit_arms import elbow_model, prior, mat, rv, proj
    selector = load('rw200_forearm',ROOT/'runss/2026-12-02_arm_fold_tolerance/selector.py')
    # Use the exact RW100 forearm gate. The fold gate was disabled in that run.
    selector.folds_pass = lambda candidate, reference: True
    checkpoint = dict(np.load(dest/'checkpoints.npz'))
    evaluations = read(dest/'evaluation.json')
    names = list(cases)
    for i,key in enumerate(names):
        metrics = evaluations['cases'][key]['metrics']
        for label in list(metrics):
            if label == 'original':
                continue
            mode, seed, step = label.split('_')
            group = early.MODES.index(mode)*len(early.SEEDS)+int(seed)
            if not checkpoint['valid_'+step][i+len(names)*group]:
                del metrics[label]
    hands = read(SOURCE/'evidence/hands.json')
    assert hands['exit_status'] == 0 and len(hands['samples']) == 200
    ordinary_read = selector.read

    def read_bound(path):
        if path == dest/'evaluation.json':
            return evaluations
        if path == dest/'evidence/hands.json':
            return hands
        return ordinary_read(path)

    selector.read = read_bound
    # Attachment in this imported module reads NPZs under early.src.OUT.
    plain_attach = early.src.attach

    def attach_from_run(*a, **kw):
        early.src.OUT = SOURCE
        return plain_attach(*a, **kw)

    early.src.attach = attach_from_run
    folder = output_root/str(shard)/'v9h'
    folder.mkdir(parents=True,exist_ok=True)
    output = output_root/'rows'
    output.mkdir(exist_ok=True)
    assert sha(TRUTH) == read(REF)['truth_sha256']
    keys = names[part::2]
    for key in keys:
        if (folder/(key+'_forearm.json')).exists() or (output/(key+'.json')).exists():
            raise FileExistsError('Benchmark requires fresh output: '+key)
        start = monotonic()
        selector.select(names.index(key),folder)
        print('Forearm',key,round(monotonic()-start,2),flush=True)
    # Forearm generation binds the source to the shard. Restore the hand archive.
    src = early.src
    src.OUT = SOURCE
    samples = read(SOURCE/'evidence/hands.json')['samples']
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
    truth = read(TRUTH)
    obs = src.v3.prev.ref.common.OBS
    indices = np.asarray(src.v3.prev.ref.common.NATIVE_IDS)[obs]
    for key,case in cases.items():
        if key not in keys: continue
        target_file = output/(key+'.json')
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
        path = folder/(key+'_forearm.json')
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
        fn = fast_cpu.select
        final,receipt = fn(selected,incoming,case=case,matched_hands=sides,model=model,camera_type=Camera,
                          cameras=cameras,cfg=cfg,mesh=mesh,attach=attach)
        joints = mesh(final)[1][indices]
        target = np.asarray(truth[key]['gt'])[obs]
        err = 1000*np.linalg.norm(joints-target,axis=1)
        pa = 1000*np.linalg.norm(src.v3.prev.align(joints,target)-target,axis=1)
        row = dict(key=key,seconds=monotonic()-start,parent_seconds=pre_time,
                   choice=selected,status=receipt['status'],pa_mm=float(pa.mean()),
                   nonpa_mm=float(err.mean()),joint_errors_mm=err.tolist(),
                   joint_pa_mm=pa.tolist(),matched=sides,
                   pose_sha256=hashlib.sha256(final.tobytes()).hexdigest(),
                   pairs=receipt.get('combinations_checked'),
                   witnessed_rejections=receipt.get('witnessed_rejections'),
                   coarse_seconds=receipt.get('coarse_seconds'),joint_seconds=receipt.get('joint_seconds'))
        write(target_file,row)
        print(key,row['status'],round(row['seconds'],2),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('shard',type=int)
    parser.add_argument('part',type=int,choices=(0,1))
    parser.add_argument('--implementation',type=Path,default=Path(__file__).with_name('trial_selector.py'))
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    score(args.output,args.shard,args.part,args.implementation)
