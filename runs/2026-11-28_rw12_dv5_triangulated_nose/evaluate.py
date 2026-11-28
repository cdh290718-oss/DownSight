"""Score 12 matched pairs and render the exported meshes."""
from pathlib import Path
import sys
import zipfile

import cv2
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from nose_body import OUT, ROOT, RUN, NOSE_VERTEX, NoseProblem, camera_paths, read, sha, v3, write

sys.path.insert(0,str(RUN.parent/'2026-11-20_rw20000_floor12'))
from render_gallery import g, render_views
from render import load_obj

BASE=ROOT/'outputs/floor24_foot_lock_20261125/poses'
SIDES=('left','right')


def main():
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    prepared=read(OUT/'prepared.json')['items']
    fits={}
    for row in prepared:
        key=row['pair']
        pack=OUT/'poses'/f'{key}_dv5.npz'
        receipt=read(pack.with_suffix('.json'))
        assert sha(pack)==receipt['sha256']
        fits[key]=(pack,receipt)
    reference=ROOT/'outputs/rw_frozen200_golden_d_20261118/reference.json'
    audit=read(RUN.parent/'2026-11-18_rw_frozen200_golden_d/evidence/preparation.json')
    assert sha(reference)==audit['reference_local_sha256']
    truth=read(reference)
    archive=RUN.parent/'2026-11-25_floor24_foot_lock/evidence'
    golden=read(archive/'results.json')['rows']
    gallery={r['pair']:r for r in read(RUN.parent/'2026-11-23_fixed_floor24/evidence/gallery.json')['rows']}
    model,camera=v3.ref.common.setup_model()
    layer=model.layer['neutral'].eval()
    faces=np.asarray(model.face)
    cams=[camera(f) for f in camera_paths()]
    adapters=[read(f)['input_adapter'] for f in camera_paths()]
    cfg=read(OUT/'protocol.json')
    keys=v3.ref.common.OBS
    native=np.asarray(v3.ref.common.NATIVE_IDS)[keys]
    export=OUT/'obj'
    export.mkdir(exist_ok=True)
    cases=[]
    images=[]
    for row in prepared:
        key=row['pair']
        path,receipt=fits[key]
        with np.load(path) as f:
            pose,root,betas=[f[k] for k in ('locked','global0','betas')]
        base=BASE/(key+'.npz')
        assert sha(base)==golden[key]['locked_sha256']
        with np.load(base) as f:
            base_pose,base_root=f['locked'],f['global0']
        target=np.asarray(truth[key]['gt'])[keys]
        tfs=[np.array(row['inputs']['views'][side]['camera']['left_to_view']) for side in SIDES]
        ann=[p for p in row['points'] if p['native_index'] in native]
        assert len(ann)==12 and len(native)==12
        methods={}
        for name,state,orient in [('known_head',base_pose,base_root),('tri_nose',pose,root)]:
            params=dict(body_pose=state[:21],global_orient=orient,betas=betas,transl=state[22],
                        left_hand_pose=state[23:38],right_hand_pose=state[38:])
            v,j,*_=g.geometry(layer,params,state[21],False,None)
            distances=np.linalg.norm(j[native]-target,axis=1)*1000
            pa=np.linalg.norm(g.align(j[native],target)-target,axis=1)*1000
            px={}
            for side,tf,c,ad,eye in zip(SIDES,tfs,cams,adapters,range(2)):
                uv=c.world2camera(j@tf[:3,:3].T+tf[:3,3])
                px[side]={p['name']:float(np.linalg.norm(uv[p['native_index']]-p['xy'][eye])/ad['scale'])
                          for p in ann if p['valid'][eye]}
            nose=np.asarray(row['nose_position'])
            metrics=dict(joint_error_mm=distances.tolist(),pa_joint_error_mm=pa.tolist(),pixels=px,
                         nose_error_mm=float(np.linalg.norm(v[NOSE_VERTEX]-nose)*1000))
            methods[name]=metrics
            if name=='known_head':
                old=golden[key]['metrics']['locked']
                assert abs(old['pa_mm']-pa.mean())<.001 and abs(old['nonpa_mm']-distances.mean())<.001
                continue
            problem=NoseProblem([row],cfg,model,camera)
            with torch.no_grad():
                xyz,rh=problem.fk(*[problem.t(x[None]) for x in [state[:21],betas,orient,state[21],state[22]]])
                proxy=problem.nose_point(xyz,rh).numpy()[0]
            metrics['proxy_mesh_gap_mm']=float(np.linalg.norm(proxy-v[NOSE_VERTEX])*1000)
            obj=export/(key+'.obj')
            if not obj.exists():
                with obj.open('x') as f:
                    f.write('# SMPL-X in left camera coordinates, metres\n')
                    np.savetxt(f,v,fmt='v %.9f %.9f %.9f')
                    np.savetxt(f,faces+1,fmt='f %d %d %d')
            vertices,topology=load_obj(obj)
            assert np.array_equal(topology,faces) and np.max(abs(vertices-v))<1e-8
            views=render_views(vertices,topology,np.asarray(gallery[key]['ground']['up']),
                               np.asarray(gallery[key]['front_forward_left_cv']))
            render=np.hstack(list(views))
            cv2.putText(render,key,(12,25),cv2.FONT_HERSHEY_SIMPLEX,.65,(36,36,36),1,cv2.LINE_AA)
            image=RUN/'assets'/f'{key}.jpg'
            assert cv2.imwrite(str(image),render)
            images.append(cv2.resize(render,None,fx=.4,fy=.4,interpolation=cv2.INTER_AREA))
        cases.append(dict(pair=key,methods=methods,selection=receipt,obj_sha256=sha(obj),image_sha256=sha(image)))
    assert cv2.imwrite(str(RUN/'assets/overview.jpg'),np.vstack([np.hstack(images[i:i+3]) for i in range(0,12,3)]))
    summary={}
    for method in ('known_head','tri_nose'):
        fits=[r['methods'][method] for r in cases]
        mm=np.array([r['joint_error_mm'] for r in fits])
        aligned=np.array([r['pa_joint_error_mm'] for r in fits])
        pixels=np.array([v for r in fits for eye in r['pixels'].values() for v in eye.values()])
        summary[method]=dict(n3d=mm.size,n2d=pixels.size,rmse_mm=float(np.sqrt(np.mean(mm**2))),
                             mpjpe_mm=float(mm.mean()),pa_mpjpe_mm=float(aligned.mean()),
                             rmse_px=float(np.sqrt(np.mean(pixels**2))))
    z=OUT/'rw12_dv5_nose_obj.zip'
    if not z.exists():
        with zipfile.ZipFile(z,'x',zipfile.ZIP_DEFLATED) as a:
            for row in cases:
                name=row['pair']+'.obj'
                a.write(export/name,'obj/'+name)
                a.write(RUN/'assets'/f"{row['pair']}.jpg",'render/'+row['pair']+'.jpg')
    with zipfile.ZipFile(z) as archive:
        assert archive.testzip() is None and len(archive.namelist())==24
        for row in cases:
            key=row['pair']
            assert archive.read(f'obj/{key}.obj')==(export/f'{key}.obj').read_bytes()
            assert archive.read(f'render/{key}.jpg')==(RUN/'assets'/f'{key}.jpg').read_bytes()
    write(RUN/'evidence/results.json',dict(summary=summary,rows=cases,archive_sha256=sha(z),
        truth_sha256=sha(reference),fit_complete_sha256=sha(OUT/'fit_complete.json'),exit_status=0))
    print(summary,flush=True)

if __name__=='__main__':
    main()
