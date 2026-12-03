"""Compare the same prefix of a frozen v8h fallback with both CPU selectors."""
import argparse
import hashlib
import json
import sys
from time import monotonic, process_time
from pathlib import Path

import numpy as np
import torch
import score


class EndOfPrefix(Exception):
    pass


def measure(key, limit):
    rw = score.load('probe_fixture',score.RUN/'2026-12-03_v9h_cpu/rw.py')
    rw.OUT, rw.BODY = score.SOURCE, score.SOURCE/'body'
    early,cases,_,_,cfg,camera_files = rw.bind((int(key[3:])-1)%16)
    score.handle_unobserved_pixel_groups()
    sys.path.insert(0,str(score.FAST))
    from fit_arms import prior
    from collision_cpu import intersections
    geometry = sys.modules['geometry_terms']
    geometry.strict_intersections = sys.modules['fit_arms'].strict_intersections = intersections
    score.cache_smplx_conversion(geometry)
    expected = score.read(score.SOURCE/'rows'/(key+'.json'))
    assert expected['choice'] is None
    model,Camera = early.src.v3.ref.common.setup_model()
    layer = model.layer['neutral'].eval()
    rest = (layer.J_regressor@layer.v_template).numpy().astype(float)
    means = layer.pose_mean.numpy().reshape(-1,3)[25:]
    neutral = np.zeros((53,3),np.float32)
    neutral[23:] = -means
    src = early.src
    _,rh = src.mesh(layer,neutral,dict(betas=np.zeros(10),global0=np.zeros(3)))
    case = cases[key]
    pack = case['pack']
    cameras = [Camera(path) for path in camera_files()]
    sample = score.read(score.SOURCE/'evidence/hands.json')['samples'][key]
    sides = [s for s in score.SIDES if sample[s]['status']=='WiLoR']
    receipts = early.gate.receipts_for_attachment(key,sample)
    def original_attach(pose):
        world = prior.fk(pose,pack,rest,layer.parents.numpy())[1]
        return src.attach(pose,layer,means,rh,case['views'],receipts,key,world)[0] if sides else pose

    incoming = original_attach(case['body'])
    results = {}
    for label,path in [('baseline',score.FAST/'fast_cpu.py'),('trial',Path(__file__).with_name('trial_selector.py'))]:
        selector = score.load('prefix_'+label,path)
        count = 0
        def tick():
            nonlocal count, cpu_start, wall_start
            if count==0:
                cpu_start,wall_start = process_time(),monotonic()
            if count==limit:
                raise EndOfPrefix
            count += 1

        def mesh(pose):
            if key=='val007' and sys._getframe(1).f_code.co_name=='meshes_pass':
                tick()
            return src.mesh(layer,pose,pack)

        def attach(pose):
            if key=='val142' and sys._getframe(1).f_code is selector.select.__code__:
                tick()
            return original_attach(pose)

        cpu_start = wall_start = None
        try:
            selector.select(None,incoming,case=case,matched_hands=sides,model=model,
                            camera_type=Camera,cameras=cameras,cfg=cfg,mesh=mesh,attach=attach)
        except EndOfPrefix:
            results[label] = dict(process_cpu_s=process_time()-cpu_start,wall_s=monotonic()-wall_start,
                                  count=count,selector_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        else:
            raise ValueError('Selection ended before the requested prefix')
    return results


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('key',choices=('val007','val142'))
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    results = measure(args.key,256)
    with args.output.open('x') as stream:
        json.dump(results,stream,indent=2)
        stream.write('\n')
