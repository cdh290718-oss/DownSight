"""Render the standing mesh in both calibrated fisheyes on the original five-second timeline."""
import json
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np

RUN=Path(__file__).resolve().parent
ROOT=RUN.parents[1]
STAND=RUN.parent/'2026-12-02_video003_standing_gesture'
sys.path.insert(0,str(STAND))
import standing
from standing import torso, floor, src, read, write, sha
from paths_local import SIDES, SESSION, WORK, REAL, cameras
from calibrate import projection

OUT=ROOT/'outputs/video003_standing_projection'
END=300000


def encode(bins,stem,input_args,ticks,bitrate,width):
    temp=OUT/(stem+'.encoding.mp4')
    cmd=[str(bins/'ffmpeg'),'-v','error','-y',*input_args,'-an','-fps_mode','vfr','-enc_time_base','1:60000',
         '-c:v','libopenh264','-pix_fmt','yuv420p','-bf','0','-threads','2','-b:v',bitrate,
         '-video_track_timescale','60000','-bsf:v',f"setts=duration='if(eq(N,{len(ticks)-1}),{END-ticks[-1]},DURATION)'",
         '-movflags','+faststart',str(temp)]
    subprocess.run(cmd,check=True)
    info=probe(bins,temp)
    stream=info['streams'][0]
    assert [f['pts'] for f in info['frames']]==list(ticks) and stream['duration_ts']==END
    assert stream['time_base']=='1/60000' and (stream['width'],stream['height'])==(width,720)
    subprocess.run([str(bins/'ffmpeg'),'-v','error','-xerror','-i',str(temp),'-fps_mode','passthrough',
                    '-enc_time_base','1:60000','-f','null','-'],check=True)
    path=OUT/(stem+'.mp4')
    temp.replace(path)
    return dict(path=str(path.relative_to(ROOT)),sha256=sha(path),frames=len(ticks),duration_s=END/60000,
                size=[width,720],pts_verified=True,decode_exit_status=0)


def probe(bins,path):
    return json.loads(subprocess.check_output([str(bins/'ffprobe'),'-v','error','-select_streams','v:0',
          '-show_entries','stream=time_base,width,height,duration_ts:frame=pts','-of','json',str(path)]))


def stereo_encode(bins,name,folder,keys,ticks):
    lines=['ffconcat version 1.0']
    dt=np.diff(np.rint(np.r_[ticks,END]*1e6/60000).astype(np.int64))
    for key,duration in zip(keys,dt):
        lines.extend([f"file '{folder}/{key}.png'",'option framerate 60000',f'duration {duration/1e6:.6f}'])
    manifest=OUT/(folder+'.ffconcat')
    manifest.write_text('\n'.join(lines)+'\n')
    return encode(bins,name,['-f','concat','-safe','0','-i',str(manifest)],ticks,'16M',2560)


def main():
    torso.old.arm_job.early.torch.set_num_threads(1)
    cv2.setNumThreads(1)
    bins=Path(read(ROOT/'outputs/initialization_ablation_20261109/model_paths.json')['body_python']).parent
    evidence=read(torso.old.PREVIEW/'evidence/sequence.json')
    manifest=WORK/'all/evidence/frames.json'
    assert sha(manifest)==evidence['sync_manifest_sha256']
    rows=read(manifest)
    ticks=np.rint([r['pts_s']*60000 for r in rows]).astype(np.int64)
    videos={}
    for side,receipt in zip(SIDES,evidence['streams']):
        source=next((SESSION/'videos'/(side+'_lower')).glob('*_003.mp4'))
        assert sha(source)==receipt['video_sha256']
        info=probe(bins,source)
        assert info['streams'][0]['time_base']=='1/60000'
        native=np.array([f['pts'] for f in info['frames']])
        native-=native[0]
        native=native[native<END]
        if side=='left':
            assert np.array_equal(native,ticks)
        videos[side]=encode(bins,'video003_'+side+'_original_5s',
                            ['-i',str(source),'-vf','setpts=PTS-STARTPTS,trim=end=5'],native,'9M',1280)
    print('Verified both native clips',flush=True)
    final_pose=standing.OUT/'standing_pose.npz'
    assert sha(final_pose)==read(STAND/'evidence/motion.json')['output_pose_sha256']
    with np.load(final_pose) as z:
        pose,root,t,betas=[z[k] for k in ('pose','global0','pts','betas')]
    with np.load(torso.old.OUT/'smoothed_pose.npz') as z:
        assert sha(torso.old.OUT/'smoothed_pose.npz')==read(torso.PREV/'evidence/motion.json')['pose_sha256']
        base,oldroot=z['pose'],z['global0']
        assert np.array_equal(z['pts'],t)
    with np.load(torso.OUT/'pose.npz') as z:
        assert sha(torso.OUT/'pose.npz')==read(STAND/'evidence/motion.json')['source_pose_sha256']
        prev=z['pose']
        assert np.array_equal(z['global0'],oldroot)
    assert np.array_equal(ticks,np.rint(t*60000)) and len(rows)==len(pose)
    proj=torso.old.arm_job.proj
    model,_=src.v3.ref.common.setup_model()
    layer=model.layer['neutral'].eval()
    faces=np.asarray(model.face,np.int32)
    parts=proj.groups(layer,faces)
    classes=np.zeros(len(faces),np.uint8)
    for i,c in enumerate(('head','L_hand','R_hand'),1):
        classes[parts==c]=i
    cal=read(REAL/'evidence/calibration.json')
    assert [sha(p) for p in cameras()]==cal['converted']
    cams=list(map(read,cameras()))
    transforms=[np.eye(4),np.array(cal['T'])]
    rays=[proj.units_by_eye(m,c,(1280,720)) for m,c in zip(transforms,cams)]
    patches=np.array(read(floor.PATCHES)['neutral_sole_vertex_patches'])
    prepared={}
    for path in sorted(WORK.glob('b*/fit/0/prepared.json')):
        prepared.update({r['pair']:r for r in read(path)['items']})
    coverage=[]
    sums={'previous':np.zeros(2),'standing':np.zeros(2)}
    counts=np.zeros(2,int)
    max_roundtrip=0.
    for i,(r,heading) in enumerate(zip(rows,torso.heading(t))):
        key=r['pair']
        pack=dict(global0=oldroot[i],betas=betas)
        base_v,_=src.mesh(layer,base[i],pack)
        _,basis,origin=floor.floor_frame([base_v],patches,heading)
        prev_v,prev_j=src.mesh(layer,prev[i],pack)
        # Undo the preceding torso display's extra vertical contact adjustment.
        height=((prev_v-origin)@basis[:,1]).min()
        v,j=src.mesh(layer,pose[i],dict(global0=root[i],betas=betas))
        translation=origin+height*basis[:,1]
        cam_v=v@basis.T+translation
        cam_j=j@basis.T+translation
        residual=np.max(np.abs((cam_v-translation)@basis-v))
        max_roundtrip=max(max_roundtrip,float(residual))
        scene=proj.make_scene(cam_v,faces)
        raw_panels,overlays=[],[]
        hits=[]
        entry=prepared[key]
        points=entry['points']
        ids=[p['native_index'] for p in points]
        for eye,(side,cam,transform,grid) in enumerate(zip(SIDES,cams,transforms,rays)):
            assert np.array_equal(np.asarray(entry['inputs']['views'][side]['camera']['left_to_view']),transform)
            img=WORK/'all/images'/f'{key}_{side}.png'
            assert sha(img)==r['views'][side]['frame']
            photo=cv2.imread(str(img))
            assert photo.shape==(720,1280,3)
            overlay,pixels=proj.mesh_overlay(scene,len(faces),classes,photo,grid)
            hits.append([pixels[c] for c in proj.CATEGORIES])
            raw_panels.append(photo)
            overlays.append(overlay)
            ok=np.array([p['valid'][eye] for p in points])
            detected=np.array([p['xy'][eye] for p in points])
            counts[eye]+=ok.sum()
            for name,joints in [('previous',prev_j),('standing',cam_j)]:
                q=joints[ids]@transform[:3,:3].T+transform[:3,3]
                uv=projection(q,cam)
                assert np.isfinite(uv).all()
                sums[name][eye]+=np.sum((uv[ok]-detected[ok])**2)
        coverage.append(hits)
        for folder,panels in [('raw',raw_panels),('mesh',overlays)]:
            assert cv2.imwrite(str(OUT/folder/(key+'.png')),np.hstack(panels),[cv2.IMWRITE_PNG_COMPRESSION,1])
        if i%50==0:
            print(key,'rendered',flush=True)
    assert max_roundtrip<1e-10
    keys=[r['pair'] for r in rows]
    for folder,label in [('raw','original_stereo'),('mesh','standing_mesh_stereo')]:
        videos[label]=stereo_encode(bins,'video003_'+label+'_5s',folder,keys,ticks)
    write(RUN/'evidence/video.json',videos)
    write(RUN/'evidence/projection.json',dict(pose_sha256=sha(final_pose),pair_manifest_sha256=sha(manifest),
        camera_sha256=cal['converted'],frame_count=len(keys),color_categories=proj.CATEGORIES,
        mean_visible_pixels_by_eye_category=np.mean(coverage,axis=0).tolist(),max_transform_roundtrip_m=max_roundtrip,
        observations_per_eye=counts.tolist(),joint_rmse_px_by_eye={k:np.sqrt(s/counts).tolist() for k,s in sums.items()},
        native_sources=evidence['streams'],exit_status=0))


if __name__=='__main__':
    main()
