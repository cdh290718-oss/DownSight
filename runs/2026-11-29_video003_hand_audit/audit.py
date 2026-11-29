"""Inspect and compare hand predictions with fixed D v3 wrists."""
from pathlib import Path
import sys

import cv2
import numpy as np
import torch

RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[1]
OUT = ROOT/'outputs/video003_hand_audit_20261129'
PRIOR = RUN.parent/'2026-11-29_video003_midshoulder_native_wilor'
sys.path.insert(0,str(PRIOR))
import export_results as src

ARCH = src.OUT
SIDES = src.SIDES
read,write,sha = src.read,src.write,src.sha
KEYS = ('v003_02','v003_06','v003_07')


def unit(v):
    return v/np.linalg.norm(v)


def setup():
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    model, Camera = src.v3.ref.common.setup_model()
    layer = model.layer['neutral'].eval()
    prep = read(PRIOR/'evidence/inputs.json')
    evidence = read(PRIOR/'evidence/results.json')
    folder = ARCH/'fit/0'
    assert sha(folder/'prepared.json')==prep['shards']['0']
    assert sha(folder/'selected.npz')==evidence['selected_sha256']
    assert [sha(p) for p in src.cameras()]==prep['cameras']
    selected={r['pair']:r['offset']+2 for r in read(folder/'selected.json')}
    rows={r['pair']:r for r in read(folder/'prepared.json')['items']}
    with np.load(folder/'selected.npz') as store:
        params = dict(store)
    poses = {}
    for key in KEYS:
        ix=selected[key]
        body = np.vstack([params[k][ix].reshape(-1,3) for k in ('body_pose','delta','translation')]
                   + [np.zeros((30,3),dtype=params['body_pose'].dtype)])
        pack={s:params[s][ix] for s in ('betas','global0')}
        views=[np.array(rows[key]['inputs']['views'][s]['camera']['left_to_view']) for s in SIDES]
        poses[key]=(body,pack,views)
    return model,layer,[Camera(p) for p in src.cameras()],prep,evidence,poses


def seed(layer, poses):
    seeds={}
    for key,(body,pack,views) in poses.items():
        _,joints=src.mesh(layer,body,pack)
        seeds[key]={eye:{side:{name:(joints[n+i]@t[:3,:3].T+t[:3,3]).tolist()
                                  for n,name in [(18,'elbow'),(20,'wrist')]}
                          for i,side in enumerate(SIDES)} for eye,t in zip(SIDES,views)}
    write(OUT/'wrist_seeds.json',seeds)

sys.path.insert(0,str(RUN.parent/'2026-11-23_floor24_intersections'))
from inspect_obj import groups, self_intersections

IDS = np.array([[src.JOINT_NAMES.index(side+'_'+n) for n in
                 ['wrist']+[d+k for d in src.DIGITS for k in ('1','2','3','')]] for side in SIDES])


def angle(a,b):
    return float(np.rad2deg(np.arccos(np.clip(np.sum(unit(a)*unit(b)),-1.,1.))))


def transfer(layer,base,pack,rest,means,views,eye,side,data):
    i=SIDES.index(side)
    mirror=np.diag([-1.,1.,1.]) if i==0 else np.eye(3)
    q=src.palm_basis(rest[IDS[i]])@src.palm_basis(data['rest']).T
    cam=views[SIDES.index(eye)][:3,:3]
    pose=base.copy()
    world=[src.mat(base[21])@src.mat(pack['global0'])]
    for j in range(1,22):
        world.append(world[int(layer.parents[j])]@src.mat(base[j-1]))
    target=cam.T@data['camera_rotation']@mirror@data['global_orient'].reshape(3,3)@mirror@q.T
    parent=world[int(layer.parents[20+i])]
    pose[19+i]=src.rv(parent.T@target)
    f=slice(i*15,(i+1)*15)
    pose[23+f.start:23+f.stop]=src.rv(q@mirror@data['hand_pose']@mirror@q.T)-means[f]
    assert np.max(np.abs(parent@src.mat(pose[19+i])-target)) < 1e-4
    return pose


def overlay(photo,xy,faces,center,label):
    mask=np.zeros(photo.shape[:2],np.uint8)
    if xy is not None:
        assert np.isfinite(xy).all()
        pts=np.clip(np.rint(xy),-1e5,1e5).astype(np.int32)
        for tri in pts[faces]:
            cv2.fillConvexPoly(mask,tri,255)
    marked=photo.copy()
    inside=mask!=0
    marked[inside]=(.74*marked[inside]+.26*np.array([22,178,245])).astype(np.uint8)
    contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(marked,contours,-1,(23,120,255),2)
    tile=cv2.getRectSubPix(cv2.copyMakeBorder(marked,190,190,190,190,cv2.BORDER_CONSTANT,value=(55,55,55)),
                           (294,256),tuple(np.asarray(center,dtype=float)+190))
    tile=cv2.copyMakeBorder(tile,26,0,0,0,cv2.BORDER_CONSTANT,value=(28,28,28))
    cv2.putText(tile,label,(7,18),cv2.FONT_HERSHEY_SIMPLEX,.52,(255,255,255),1,cv2.LINE_AA)
    return tile


def describe(layer,model,cams,prep,evidence,poses):
    hand_predictions=read(RUN/'evidence/prediction.json')['views']
    archived_receipts=read(PRIOR/'evidence/hands.json')['views']
    faces=np.asarray(model.face,np.int32)
    face_labels=groups(layer,faces)
    calibration=read(RUN.parent/'2026-11-27_vidihand2_wrist/evidence/video.json')
    records={}
    for key,(body,pack,views) in poses.items():
        case=evidence['cases'][key]
        obj=ARCH/'export'/case['obj']['name']
        assert sha(obj)==case['obj']['sha256']
        prev_v,prev_faces=src.load_obj(obj)
        assert np.array_equal(faces,prev_faces)
        root=src.mat(body[21])@src.mat(pack['global0'])
        world=[root]
        for j in range(1,22):
            world.append(world[int(layer.parents[j])]@src.mat(body[j-1]))
        means=layer.pose_mean.detach().numpy().reshape(-1,3)[25:]
        neutral=np.zeros_like(body)
        neutral[23:]=-means
        _,rest=src.mesh(layer,neutral,dict(pack,global0=np.zeros(3)))
        previous,_=src.attach(body,layer,means,rest,views,archived_receipts,key,world)
        v0,j0=src.mesh(layer,previous,pack)
        assert np.max(np.abs(v0-prev_v))<1e-8
        photos=[cv2.imread(str(ARCH/'images'/f'{key}_{e}.png')) for e in SIDES]
        box_panels=[]
        for eye,t in zip(SIDES,views):
            shot=OUT/'hands'/f'{key}_{eye}_global.jpg'
            img=cv2.imread(str(shot))
            K=np.array(calibration[f'clip003_{eye}']['K'])
            t3=j0[20:22]@t[:3,:3].T+t[:3,3]
            uv=t3@K.T
            uv=uv[:,:2]/uv[:,2:]
            for i,(side,c) in enumerate(zip(SIDES,[(0,169,255),(255,255,0)])):
                rec=hand_predictions[f'{key}_{eye}_global'].get(side)
                if rec:
                    x,y,X,Y=map(int,rec['box'])
                    cv2.rectangle(img,(x,y),(X,Y),c,2)
                    cv2.putText(img,side,(x,y-5),cv2.FONT_HERSHEY_SIMPLEX,.6,c,2)
                cv2.drawMarker(img,tuple(np.rint(uv[i]).astype(int)),c,cv2.MARKER_CROSS,16,2)
            box_panels.append(img)
        assert cv2.imwrite(str(OUT/f'{key}_boxes.jpg'),np.hstack(box_panels))
        for i,side in enumerate(SIDES):
            name=f'{key}_{side}'
            topology=faces[face_labels==side[0].upper()+'_hand']
            idx,inv=np.unique(topology,return_inverse=True)
            local_faces=inv.reshape(-1,3).astype(np.int32)
            results={}
            options={}
            projected=[]
            source_eye=SIDES[int(case['hands'][side]['source'][-1])-3]
            source=f'{source_eye}_global'
            for family in ('global',side):
                for eye in SIDES:
                    tag=f'{key}_{eye}_{family}'
                    if side not in hand_predictions[tag]:
                        continue
                    rec=hand_predictions[tag][side]
                    file=OUT/'hands'/f'{tag}_{side}.npz'
                    assert sha(file)==rec['sha256']
                    with np.load(file) as cache:
                        data=dict(cache)
                    if family=='global':
                        archive=ARCH/'hands'/f'{key}_{eye}_{side}.npz'
                        with np.load(archive) as orig:
                            assert all(np.allclose(data[k],orig[k],atol=1e-6) for k in ('rest','hand_pose','global_orient'))
                    opt=f'{eye}_{family}'
                    pose=transfer(layer,previous,pack,rest,means,views,eye,side,data)
                    v,j=src.mesh(layer,pose,pack)
                    assert np.max(np.abs(j[:22]-j0[:22])) < 1e-7
                    if opt==source:
                        assert np.max(np.abs(v-prev_v)) < 1e-7
                    eye_rotation=views[SIDES.index(eye)][:3,:3]
                    native=data['native_joints']@data['camera_rotation'].T@eye_rotation
                    nb=src.palm_basis(native)
                    mb=src.palm_basis(j[IDS[i]])
                    options[opt]=(v[idx],j[IDS[i]])
                    all_hit=self_intersections(v[idx],local_faces)
                    native_hits=self_intersections(data['native_vertices'],data['faces'])
                    seed=cams[SIDES.index(eye)].world2camera(j[20+i:21+i]@eye_rotation.T+views[SIDES.index(eye)][:3,3])[0]
                    view=SIDES.index(eye)
                    wrist_pt=j0[20+i]@views[view][:3,:3].T+views[view][:3,3]
                    if family=='global':
                        xy=np.array(calibration[f'clip003_{eye}']['K'])@wrist_pt
                        rect_uv=xy[:2]/xy[2]
                        box_low,box_high=np.asarray(rec['box']).reshape(2,2)
                        gap=float(np.linalg.norm(np.maximum(np.maximum(box_low-rect_uv,rect_uv-box_high),0)))
                    else:
                        gap=None
                    results[opt]=dict(perspective_wrist_to_box_px=gap, confidence=rec['confidence'],native_self_crossings=len(native_hits),
                        fitted_self_crossings=len(all_hit),box=rec['box'],sha256=rec['sha256'],
                        wrist_seed_uv=seed.tolist(), palm_axis_transfer_deg=angle(nb[:,1],mb[:,1]),
                        palm_normal_transfer_deg=angle(nb[:,2],mb[:,2]),
                        forearm_to_palm_deg=angle(j[20+i]-j[18+i],mb[:,1]))
            results[source]['previous_selection']=True
            for opt,(_,j) in options.items():
                mb=src.palm_basis(j)
                pb=src.palm_basis(options[source][1])
                results[opt]['palm_axis_delta_deg']=angle(pb[:,1],mb[:,1])
                results[opt]['palm_normal_delta_deg']=angle(pb[:,2],mb[:,2])
            for cam,t,photo,eye in zip(cams,views,photos,SIDES):
                def project(v):
                    return cam.world2camera(v@t[:3,:3].T+t[:3,3])
                wrist=project(j0[[20+i]])[0]
                middle=project(j0[IDS[i][9:10]])[0]
                center=wrist+.55*(middle-wrist)
                tiles=[overlay(photo,None,local_faces,center,'Photo '+eye)]
                for opt in [source]+[x for x in options if x!=source]:
                    v,_=options[opt]
                    tiles.append(overlay(photo,project(v),local_faces,center,
                        ('Current ' if opt==source else '')+opt.replace('_', ' ')))
                projected.append(np.hstack(tiles))
            local_path=OUT/f'{name}_overlay.jpg'
            assert cv2.imwrite(str(local_path),np.vstack(projected))
            records[name]=dict(previous=source,candidates=results,before_obj_sha256=case['obj']['sha256'],
                               private_overlay_sha256=sha(local_path))
            print(name,{k:(v['native_self_crossings'],v['fitted_self_crossings'],round(v['palm_axis_delta_deg'],1),
                            round(v['forearm_to_palm_deg'],1)) for k,v in results.items()},flush=True)
    write(RUN/'evidence/audit.json',dict(hands=records, exit_status=0))


def repair(layer,model,poses,evidence):
    from zipfile import ZIP_DEFLATED, ZipFile
    choices={
        'v003_02':{'left':'left','right':'left'},
        'v003_06':{'left':'right','right':None},
        'v003_07':{'left':None},
    }
    faces=np.asarray(model.face,np.int32)
    face_labels=groups(layer,faces)
    hand_predictions=read(RUN/'evidence/prediction.json')['views']
    archived_receipts=read(PRIOR/'evidence/hands.json')['views']
    means=layer.pose_mean.detach().numpy().reshape(-1,3)[25:]
    results={}
    objects=[]
    for key, selections in choices.items():
        body,pack,views=poses[key]
        neutral=np.zeros_like(body)
        neutral[23:]=-means
        _,rest=src.mesh(layer,neutral,dict(pack,global0=np.zeros(3)))
        root=src.mat(body[21])@src.mat(pack['global0'])
        world=[root]
        for j in range(1,22):
            world.append(world[int(layer.parents[j])]@src.mat(body[j-1]))
        previous,_=src.attach(body,layer,means,rest,views,archived_receipts,key,world)
        old_v,old_j=src.mesh(layer,previous,pack)
        record=evidence['cases'][key]
        old_obj=ARCH/'export'/record['obj']['name']
        assert sha(old_obj)==record['obj']['sha256']
        assert np.max(np.abs(old_v-src.load_obj(old_obj)[0]))<1e-8
        pose=previous.copy()
        updated=np.zeros(len(pose),bool)
        for side,eye in selections.items():
            i=SIDES.index(side)
            updated[19+i]=True
            updated[23+15*i:38+15*i]=True
            if eye is None:
                pose[19+i]=body[19+i]
                pose[23+15*i:38+15*i]=body[23+15*i:38+15*i]
                continue
            tag=f'{key}_{eye}_{side}'
            file=OUT/'hands'/f'{tag}_{side}.npz'
            assert sha(file)==hand_predictions[tag][side]['sha256']
            with np.load(file) as data:
                pose=transfer(layer,pose,pack,rest,means,views,eye,side,data)
        assert np.array_equal(previous[~updated],pose[~updated])
        v,j=src.mesh(layer,pose,pack)
        drift=float(np.max(np.linalg.norm(j[:22]-old_j[:22],axis=1))*1000)
        assert drift < .001
        obj=OUT/'export'/f'{key}_hand_fix_cam3_m.obj'
        with obj.open('x') as stream:
            stream.write(f'# {key}, Golden D v3 with revised native WiLoR, cam3 CV metres\n')
            np.savetxt(stream,v,fmt='v %.9f %.9f %.9f')
            np.savetxt(stream,faces+1,fmt='f %d %d %d')
        vv,f=src.load_obj(obj)
        assert np.array_equal(f,faces) and np.max(np.abs(vv-v))<1e-8
        objects.append(obj)
        def save(name,img):
            path=RUN/'assets'/f'{name}.jpg'
            assert cv2.imwrite(str(path),img,[cv2.IMWRITE_JPEG_QUALITY,93])
            return sha(path)
        ortho=src.mat([0.,np.pi/2,0.])
        body_image=src.render_pair(vv,faces,(root,root@ortho),(key+' Front',key+' Side'))
        panels=[]
        for i,side in enumerate(SIDES):
            if side not in selections:
                continue
            topology=faces[face_labels==side[0].upper()+'_hand']
            idx,inv=np.unique(topology,return_inverse=True)
            reference_v=np.vstack([old_v[idx],vv[idx]])
            tris=inv.reshape(-1,3)
            basis_a=src.palm_basis(old_j[IDS[i]])
            basis_b=basis_a@ortho
            tiles=[]
            after_label='D v3 fallback' if selections[side] is None else 'Wrist-centred WiLoR'
            for name,verts in (('Before',old_v),(after_label,vv)):
                for basis in (basis_a,basis_b):
                    bounds=reference_v@basis
                    center=(bounds.min(0)+bounds.max(0))*.5
                    scale=min(315/np.ptp(bounds[:,0]),440/np.ptp(bounds[:,1]))
                    image=src.free_render(verts[idx],tris,basis,center,scale)
                    image=cv2.copyMakeBorder(image,36,0,0,0,cv2.BORDER_CONSTANT,value=src.DARK)
                    src.text(image,side+' '+name,(13,25),.6)
                    tiles.append(image)
            panels.append(np.hstack(tiles))
        results[key]=dict(selected=selections, obj=obj.name, obj_sha256=sha(obj),
            body_joints_max_drift_mm=drift, rmse_px=record['rmse_px'],
            obj_render_sha256=save(key+'_obj',body_image),
            hand_comparison_sha256=save(key+'_compare',np.vstack(panels)))
    zip_path=OUT/'video003_02_06_07_hand_fix_OBJ.zip'
    with ZipFile(zip_path,'x',ZIP_DEFLATED) as z:
        for item in objects:
            z.write(item,item.name)
    import hashlib
    with ZipFile(zip_path) as z:
        assert z.testzip() is None
        assert all(hashlib.sha256(z.read(p.name)).hexdigest()==sha(p) for p in objects)
    write(RUN/'evidence/repair.json',dict(cases=results, zip_sha256=sha(zip_path), exit_status=0))


if __name__ == '__main__':
    model,layer,cams,prep,evidence,poses=setup()
    command=sys.argv[1]
    if command=='seed':
        seed(layer,poses)
    elif command=='describe':
        describe(layer,model,cams,prep,evidence,poses)
    else:
        assert command=='repair'
        repair(layer,model,poses,evidence)
