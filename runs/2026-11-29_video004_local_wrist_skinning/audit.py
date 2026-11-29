"""Export a locally reskinned OBJ while preserving the fitted skeleton and hand rotations."""
from hashlib import sha256
import importlib.util
from pathlib import Path
import sys
from zipfile import ZIP_DEFLATED, ZipFile

import cv2
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from smplx.vertex_ids import vertex_ids

RUN=Path(__file__).resolve().parent
ROOT=RUN.parents[1]
OUT=ROOT/'outputs/video004_local_wrist_skinning_20261129'
WRIST=RUN.parent/'2026-11-29_video004_wrist_geometry'
spec=importlib.util.spec_from_file_location('old_wrist_audit',WRIST/'audit.py')
old=importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)
gate,src=old.gate,old.src
read,sha,write=old.read,old.sha,old.write
GATED=old.GATED
sys.path.insert(0,str(RUN.parent/'2026-11-23_floor24_intersections'))
from inspect_obj import self_intersections

AFFECTED={'v004_07':(0,), 'v004_09':(0,1)}
SECTION_MM=(-175,-150,-125,-100,-80,-60,-40,-20,-10,-5,0,5,10,20)
TRANSITION_MM=(-65.,-22.,9.,38.)
DISTRIBUTE_FRACTION=.80
ELBOW_CLEARANCE_MM=65.
ROLL_END_MM=-12.


def mul(a,b):
    a,b=np.broadcast_arrays(a,b)
    av,aw=a[...,:3],a[...,3:]
    bv,bw=b[...,:3],b[...,3:]
    return np.concatenate((aw*bv+bw*av+np.cross(av,bv),
        aw*bw-(av*bv).sum(-1,keepdims=True)),axis=-1)


def dqs(v,weights,T,reference,roll=None):
    q=Rotation.from_matrix(T[:,:3,:3]).as_quat()
    sign=np.where(q@q[reference]<0,-1.,1.)
    q*=sign[:,None]
    t=np.c_[T[:,:3,3],np.zeros(len(T))]
    d=.5*mul(t,q)
    blend=weights@q
    dual_blend=weights@d
    if roll is not None:
        rotation,center=roll
        qe=mul(rotation.as_quat(),q[reference])
        te=rotation.apply(T[reference,:3,3]-center)+center
        de=.5*mul(np.c_[te,np.zeros(len(te))],qe)
        influence=weights[:,reference,None]
        blend+=influence*(qe-q[reference])
        dual_blend+=influence*(de-d[reference])
    norm=np.linalg.norm(blend,axis=1,keepdims=True)
    assert np.all(norm>1e-6)
    qn=blend/norm
    dn=dual_blend/norm
    dn-=np.sum(qn*dn,axis=1,keepdims=True)*qn
    translation=2*mul(dn,qn*[-1,-1,-1,1])[:,:3]
    return Rotation.from_quat(qn).apply(v)+translation


def skin_inputs(layer,pose,pack):
    t=lambda v:torch.as_tensor(v,dtype=torch.float32).reshape(1,-1)
    zeros={k:t(np.zeros(d)) for k,d in [('jaw_pose',3),('leye_pose',3),('reye_pose',3),('expression',10)]}
    with torch.no_grad():
        model=layer(global_orient=t(pack['global0']),betas=t(pack['betas']),
            body_pose=t(pose[:21]),left_hand_pose=t(pose[23:38]),right_hand_pose=t(pose[38:]),
            return_full_pose=True,**zeros)
        rest=layer.v_template
        assert not np.any(pack['betas'])
        joint=(layer.J_regressor@rest)[None]
        r=old.batch_rodrigues(model.full_pose.reshape(-1,3)).reshape(1,-1,3,3)
        offset=((r[:,1:]-torch.eye(3)).reshape(1,-1)@layer.posedirs).reshape(-1,3)
        _,T=old.batch_rigid_transform(r,joint,layer.parents)
    root=model.joints[0,0].numpy().astype(float)
    delta=src.mat(pose[21])
    def to_camera(v):
        return (v-root)@delta.T+root+pose[22]
    return (rest+offset).numpy().astype(float),T[0].numpy().astype(float),to_camera


def ease(x):
    x=np.clip(x,0.,1.)
    return x*x*(3.-2.*x)


def weights_at_wrist(rest, joints, weights, side):
    s0,s1,s2,s3=TRANSITION_MM
    wrist,elbow=20+side,18+side
    bone=joints[wrist]-joints[elbow]
    axis=old.unit(bone)
    longitudinal=(rest-joints[wrist])@axis*1000
    end=ease((s3-longitudinal)/(s3-s2))
    chain=[elbow,wrist,*range(25+15*side,40+15*side)]
    own=ease((weights[:,chain].sum(1)-.6)/.35)
    local=ease((longitudinal-s0)/(s1-s0))*end*own
    length=np.linalg.norm(bone)*1000
    start=-min(DISTRIBUTE_FRACTION*length,length-ELBOW_CLEARANCE_MM)
    transition_start=start+23.
    distributed=ease((longitudinal-start)/(transition_start-start))*end*own
    t=np.clip((longitudinal-transition_start)/(ROLL_END_MM-transition_start),0.,1.)
    shoulder=.16
    roll=(t-shoulder/2 + np.maximum(shoulder-t,0.)**2/(2*shoulder)
                      - np.maximum(t-1+shoulder,0.)**2/(2*shoulder))/(1-shoulder)
    return local,distributed,roll,axis


def save_obj(path,v,f):
    with path.open('w') as stream:
        stream.write('# Video 004, wrist-local dual quaternion mesh, cam3 CV metres\n')
        np.savetxt(stream,v,fmt='v %.9f %.9f %.9f')
        np.savetxt(stream,f+1,fmt='f %d %d %d')
    vv,ff=src.load_obj(path)
    assert np.array_equal(ff,f) and np.max(np.abs(vv-v))<1e-8
    return vv


def metric_profile(cut,vertices):
    return {str(mm):old.metrics(old.contour(vertices,c)) for mm,c in cut.items()}


def compare_shape(v0,v1,faces):
    edges=np.unique(np.sort(np.vstack([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]]),axis=1),axis=0)
    a,b=edges.T
    x=np.linalg.norm(v0[a]-v0[b],axis=1)
    y=np.linalg.norm(v1[a]-v1[b],axis=1)
    ratios=y/np.maximum(x,1e-8)
    return dict(edge_length_ratio_p95=float(np.quantile(ratios,.95)),edge_length_ratio_max=float(ratios.max()))


def main():
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    poses,receipts=gate.inputs()
    assert receipts==read(GATED/'evidence/wrists.json')['fits']
    model,C=src.v3.ref.common.setup_model()
    layer=model.layer['neutral'].eval()
    faces=np.asarray(model.face,np.int32)
    rest=layer.v_template.numpy().astype(float)
    joints=(layer.J_regressor@layer.v_template).numpy().astype(float)
    weights=layer.lbs_weights.numpy().astype(float)
    means=layer.pose_mean.numpy().reshape(-1,3)[25:]
    neutral=np.zeros((53,3),np.float32)
    neutral[23:]=-means
    _,rest_j=src.mesh(layer,neutral,dict(betas=np.zeros(10),global0=np.zeros(3)))
    orig=read(GATED/'evidence/results.json')['cases']
    pred=read(GATED/'evidence/hands.json')['samples']
    src.OUT=gate.OUT
    old.RUN=RUN
    results={}
    objects=[]
    probe='probe' in sys.argv[1:]
    for key,sides in AFFECTED.items():
        p=poses[key]
        base,pack,views=p['body'],p['pack'],p['views']
        root=src.mat(base[21])@src.mat(pack['global0'])
        world=[root]
        for n in range(1,22):
            world.append(world[int(layer.parents[n])]@src.mat(base[n-1]))
        final,_=src.attach(base,layer,means,rest_j,views,gate.receipts_for_attachment(key,pred[key]),key,world)
        reconstructed,final_j=src.mesh(layer,final,pack)
        baseline,base_j=src.mesh(layer,base,pack)
        obj=orig[key]['obj']
        source=gate.OUT/'export'/obj['name']
        assert sha(source)==obj['sha256']
        v,f=src.load_obj(source)
        assert np.array_equal(f,faces) and np.max(np.abs(v-reconstructed))<1e-8
        assert np.max(np.abs(base_j[:22]-final_j[:22]))<1e-6
        posed,T,camera=skin_inputs(layer,final,pack)
        linear=weights@T.reshape(-1,16)
        linear=linear.reshape(-1,4,4)
        vv=camera(np.einsum('vij,vj->vi',linear[:,:3,:3],posed)+linear[:,:3,3])
        assert np.max(np.abs(vv-v))<2e-6
        coordinated=final.copy()
        coordination={}
        for i in sides:
            w,e=20+i,18+i
            parent=int(layer.parents[e])
            hand_world=world[e]@src.mat(final[w-1])
            axial_axis=old.unit(final_j[w]-final_j[e])
            angle,axial,_=old.angle_decomposition(world[w],hand_world,axial_axis)
            forearm_world=axial@world[e]
            coordinated[e-1]=src.rv(world[parent].T@forearm_world)
            coordinated[w-1]=src.rv(forearm_world.T@hand_world)
            rec_e=world[parent]@src.mat(coordinated[e-1])
            rec_w=rec_e@src.mat(coordinated[w-1])
            assert np.max(np.abs(rec_w-hand_world))<1e-6
            angle_deg=lambda R:float(np.rad2deg(Rotation.from_matrix(R).magnitude()))
            coordination[i]=dict(forearm_axial_roll_deg=angle['axial_deg'],
                previous_wrist_relative_change_deg=angle['total_deg'],
                remaining_wrist_relative_change_deg=angle_deg(src.mat(coordinated[w-1])@src.mat(base[w-1]).T),
                hand_orientation_error_deg=angle_deg(rec_w@hand_world.T))
        coordinated_mesh,coordinated_joints=src.mesh(layer,coordinated,pack)
        joint_drift=np.linalg.norm(coordinated_joints-final_j,axis=1)*1000
        assert joint_drift[:22].max()<.001
        assert joint_drift[25:55].max()<.001
        assert np.array_equal(coordinated[23:],final[23:])
        _,T_coordinated,_=skin_inputs(layer,coordinated,pack)
        fixed=v.copy()
        touched=np.zeros(len(v),bool)
        results[key]=dict(hands={},input_obj_sha256=obj['sha256'])
        for i in sides:
            side=gate.SIDES[i]
            local,a,roll,axis=weights_at_wrist(rest,joints,weights,i)
            active=a>0
            local_mask=local>0
            assert not np.any(touched&active)
            touched|=active
            w,e=20+i,18+i
            # Keep all finger correctives and remove only the affected wrist's old LBS corrective locally.
            finger_pose=final.copy()
            finger_pose[w-1]=base[w-1]
            pre_wrist,_,_=skin_inputs(layer,finger_pose,pack)
            dqs_full=camera(dqs(posed[local_mask],weights[local_mask],T,e))
            dqs_finger=camera(dqs(pre_wrist[local_mask],weights[local_mask],T,e))
            raw=v.copy()
            raw[local_mask]+=local[local_mask,None]*(dqs_full-v[local_mask])
            local_only=v.copy()
            local_only[local_mask]+=local[local_mask,None]*(dqs_finger-v[local_mask])
            twist=Rotation.from_matrix(T_coordinated[e,:3,:3]@T[e,:3,:3].T).as_rotvec()
            rotation=Rotation.from_rotvec((roll[active,None]-1.)*twist)
            center=T[e,:3,:3]@joints[w]+T[e,:3,3]
            mesh=camera(dqs(pre_wrist[active],weights[active],T_coordinated,e,(rotation,center)))
            fixed[active]+=a[active,None]*(mesh-v[active])
            cut={mm:old.section(rest,faces,joints[w],axis,mm) for mm in SECTION_MM}
            profiles={name:metric_profile(cut,mesh) for name,mesh in
                [('baseline',baseline),('previous',v),('dqs_full_pose_correctives',raw),('dqs_local',local_only),('coordinated_lbs',coordinated_mesh),('repaired',fixed)]}
            region=faces[active[faces].any(1)]
            elbow_faces=faces[(np.linalg.norm(rest[faces]-joints[e],axis=2)<.060).all(1)]
            assert len(elbow_faces) and not np.any(active[elbow_faces])
            intersections={name:len(self_intersections(mesh,region))
                           for name,mesh in [('previous',v),('dqs_local',local_only),('repaired',fixed)]}
            if not probe:
                assert intersections['repaired']==0
                assert abs(profiles['repaired']['0']['equivalent_diameter_mm']/
                           profiles['baseline']['0']['equivalent_diameter_mm']-1)<.1
            forearm_position=(rest-joints[w])@axis
            distal=(forearm_position>=.040)&(weights[:,w]+weights[:,25+15*i:40+15*i].sum(1)>.8)
            assert int(distal.sum())>0 and not active[distal].any()
            e_mm=-np.linalg.norm(joints[w]-joints[e])*1000.
            elbow_cut=old.section(rest,faces,joints[w],axis,e_mm)
            elbow_sections={name:old.metrics(old.contour(mesh,elbow_cut))
                            for name,mesh in [('previous',v),('coordinated_lbs',coordinated_mesh),
                                              ('repaired',fixed)]}
            elbow_drift=float(1000*np.linalg.norm(fixed[np.unique(elbow_faces)]-
                                                   v[np.unique(elbow_faces)],axis=1).max())
            assert elbow_drift==0.
            item=dict(sections=profiles,kinematics=coordination[i],affected_vertices=int(active.sum()),
                elbow_sections=elbow_sections,elbow_surface_max_drift_mm=elbow_drift,
                max_vertex_shift_mm=float(1000*np.linalg.norm(fixed[active]-v[active],axis=1).max()),
                max_upper_arm_weight=float(weights[active,16+i].max()),
                distal_hand_vertices=int(distal.sum()), intersections_in_edited_wrist_faces=intersections,
                edge_length_compare_to_baseline={name:compare_shape(baseline,m,region)
                    for name,m in [('dqs_local',local_only),('repaired',fixed)]})
            results[key]['hands'][side]=item
            print(key,side,{n:round(q['0']['equivalent_diameter_mm'],2) for n,q in profiles.items()},
                intersections,item['edge_length_compare_to_baseline'],flush=True)
        if probe:
            continue
        assert np.array_equal(fixed[~touched],v[~touched])
        strongest=weights.argmax(1)
        for group,name in (([16,17],'upper_arm'),([18,19],'proximal_forearm')):
            mask=np.isin(strongest,group)
            if name=='proximal_forearm':
                rest_right=np.linalg.norm(rest-joints[21],axis=1)
                rest_left=np.linalg.norm(rest-joints[20],axis=1)
                mask &= (rest_right>.20)&(rest_left>.20)
            assert np.array_equal(fixed[mask],v[mask])
        results[key]['unchanged_vertex_count']=int((~touched).sum())
        results[key]['edited_vertex_count']=int(touched.sum())
        cameras=[C(p) for p in gate.cameras()]
        scores=src.score(p['row'],coordinated_joints,final_j,cameras,views)
        count=sum(t['count'] for t in scores.values())
        squared=sum(t['sum_squared_px'] for t in scores.values())
        results[key]['body_points_rmse_px']=float(np.sqrt(squared/count))
        results[key]['body_points_previous_rmse_px']=orig[key]['rmse_px']
        results[key]['body_joints_max_drift_mm']=float(joint_drift[:22].max())
        results[key]['hand_joints_max_drift_mm']=float(joint_drift[25:55].max())
        tip_vertices=[vertex_ids['smplx'][s+digit] for s in ('l','r')
                      for digit in ('thumb','index','middle','ring','pinky')]
        assert not touched[tip_vertices].any()
        with (OUT/f'{key}_coordinated_pose.npz').open('wb') as stream:
            np.savez_compressed(stream,locked=coordinated,**pack)
        path=OUT/'export'/f'{key}_wrist_skin_cam3_m.obj'
        fixed=save_obj(path,fixed,faces)
        assert np.array_equal(fixed[~touched],v[~touched])
        results[key]['tip_surface_max_drift_mm']=float(1000*np.linalg.norm(
            fixed[tip_vertices]-v[tip_vertices],axis=1).max())
        assert results[key]['tip_surface_max_drift_mm']==0.
        objects.append(path)
        old.src.RUN=RUN
        ortho=src.mat([0.,np.pi/2,0.])
        full=src.render_pair(fixed,faces,(root,root@ortho),(key+' Front',key+' Side'))
        results[key]['obj']=dict(name=path.name,sha256=sha(path))
        results[key]['body_render']=src.save_image(key+'_obj',full)
        for i in sides:
            side=gate.SIDES[i]
            w=20+i
            e=18+i
            axis=old.unit(joints[w]-joints[e])
            axial=(rest-joints[w])@axis
            ownership=weights[:,[16+i,e,w,*range(25+15*i,40+15*i)]].sum(1)
            near=(ownership>.65)&(axial>-.24)&(axial<.115)
            f=faces[near[faces].all(1)]
            basis=src.palm_basis(base_j[src.HAND_JOINTS[i]])
            results[key]['hands'][side]['comparison_sha256']=old.render(key,side,
                (v,fixed),f,('Previous LBS','Forearm roll and DQS'),(basis,basis@ortho))
    if probe:
        return
    archive=OUT/'video004_07_09_wrist_skin_OBJ.zip'
    with ZipFile(archive,'w',ZIP_DEFLATED) as z:
        for f in objects:
            z.write(f,f.name)
    with ZipFile(archive) as z:
        assert z.testzip() is None and len(z.namelist())==2
        assert all(sha256(z.read(f.name)).hexdigest()==sha(f) for f in objects)
    write(RUN/'evidence/results.json',dict(cases=results,transition_mm=TRANSITION_MM,roll_start_forearm_fraction=DISTRIBUTE_FRACTION,elbow_clearance_mm=ELBOW_CLEARANCE_MM,
        archive=dict(name=archive.name,sha256=sha(archive)),exit_status=0))


if __name__=='__main__':
    main()
