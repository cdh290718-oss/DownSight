"""Rebuild the two ten-pair D v3 fits from archived 2D observations and stereo shoulders."""
from pathlib import Path
import importlib.util
import shutil
import sys

import cv2
import numpy as np
import torch

RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[1]
PRIOR = RUN.parent/'2026-11-29_video003_midshoulder_native_wilor'
SAMPLE = RUN.parent/'2026-11-27_video34_uniform_v5'
OUT = ROOT/'outputs/video34_dv3_wrist_gated_20261129'
spec = importlib.util.spec_from_file_location('midshoulder_body',PRIOR/'fit.py')
prior = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prior)
CAMS, SIDES, read, sha, v3, write = prior.cameras, prior.SIDES, prior.read, prior.sha, prior.v3, prior.write


def prepare():
    manifest=read(ROOT/'configs/golden_d.2d-v3.json')
    assert all(sha(ROOT / f['path']) == f['sha256'] for f in manifest['locked_files'])
    frame_file=SAMPLE/'evidence/frames.json'
    frames=read(frame_file)
    strict_frame_file=PRIOR.parent/'2026-11-27_video003_strict_v5/evidence/frames.json'
    assert [f for f in frames if f['clip']==3] == read(strict_frame_file)
    source=prior.ARCHIVE/'fit/0'
    archived=read(SAMPLE/'evidence/inputs.json')
    assert sha(source/'prepared.json') == archived['shards']['0']
    protocol=source/'protocol.json'
    assert sha(protocol)==archived['protocol']==read(v3.base.RUN/'evidence/inputs.json')['protocol_sha256']
    calib=read(prior.REFERENCE/'evidence/calibration.json')
    assert [sha(p) for p in CAMS()]==calib['converted']
    det=prior.ARCHIVE/'predictions.json'
    detection=read(prior.DETECTION_SOURCE)
    assert sha(det)==detection['predictions_sha256']
    detections=read(det)
    mapping=v3.prev.mapping()
    orig={r['pair']:r for r in read(source/'prepared.json')['items']}
    model, Camera=v3.ref.common.setup_model()
    cams=[Camera(p) for p in CAMS()]
    layer=model.layer['neutral']
    rest=(layer.J_regressor@layer.v_template).detach().numpy()
    offset=rest[15]-rest[[16,17]].mean(0)
    arr=np.asarray(calib['T'])
    receipts={}
    shards={}
    for shard,clip in enumerate((3,4)):
        batch=[]
        subset=[f for f in frames if f['clip']==clip]
        assert [r['pair'] for r in subset]==[f'v{clip:03}_{i:02d}' for i in range(1,11)]
        for f in subset:
            key=f['pair']
            row={k:orig[key][k] for k in ('pair','condition','points','inputs')}
            assert np.allclose(row['inputs']['views']['left']['camera']['left_to_view'],np.eye(4))
            assert np.allclose(row['inputs']['views']['right']['camera']['left_to_view'],arr)
            for i,eye in enumerate(SIDES):
                name=f'{key}_{eye}.png'
                image=prior.ARCHIVE/'images'/name
                decoded=detections[name]
                assert sha(image)==f['views'][eye]['frame']==decoded['image_sha256']
                xy=np.asarray(decoded['xy'])[mapping]
                assert np.allclose(xy,[p['xy'][i] for p in row['points']],rtol=0,atol=1e-6)
                assert (((xy>=0)&(xy<[1280,720])).all(1)==[p['valid'][i] for p in row['points']]).all()
                link=OUT/'images'/name
                if not link.exists():
                    link.symlink_to(image)
                assert sha(link)==decoded['image_sha256']
            seed,reason=v3.base.trial.body_seed(row,cams)
            if reason:
                seed=v3.base.shoulder_hip_recovery(row,cams,rest)
            points={p['name']:p for p in row['points']}
            shoulders=[prior.triangulate(points[n],cams,arr) for n in ('L_Shoulder','R_Shoulder')]
            center=np.mean([xyz for xyz,_ in shoulders],axis=0)
            row.update(initial_body_rotation=seed.tolist(),head_position=(center+seed@offset).tolist())
            batch.append(row)
            receipts[key]=dict(relative_s=f['relative_s'],sync_delta_ms=f['delta_ms'],seed_fallback=reason,
                shoulders=[d for _,d in shoulders],midpoint_m=center.tolist(),head_m=row['head_position'],
                images=[f['views'][e]['frame'] for e in SIDES])
        folder=v3.shard(shard)
        write(folder/'prepared.json',dict(items=batch))
        shutil.copyfile(protocol,folder/'protocol.json')
        shards[str(shard)]=sha(folder/'prepared.json')
    write(RUN/'evidence/inputs.json',dict(shards=shards, cases=receipts, method=manifest['method_id'],
        cameras=calib['converted'], protocol_sha256=sha(protocol), frames_sha256=sha(frame_file),
        body_detection_sha256=sha(det),body_detection_weights_sha256=detection['weights_sha256'],
        template_offset_m=offset.tolist(),exit_status=0))


if __name__=='__main__':
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    v3.RUN,v3.OUT,v3.FIT=RUN,OUT,OUT/'fit'
    v3.ref.camera_files=CAMS
    job=sys.argv[1]
    if job=='prepare':
        prepare()
    else:
        i=int(sys.argv[2])
        data=read(RUN/'evidence/inputs.json')
        assert sha(v3.shard(i)/'prepared.json')==data['shards'][str(i)]
        assert sha(v3.shard(i)/'protocol.json')==data['protocol_sha256']
        sys.addaudithook(v3.base.fit.forbid_gt)
        {'fit':v3.fit,'select':v3.candidates}[job](i)
