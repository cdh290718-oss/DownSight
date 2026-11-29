"""Compare the gallery's side-view posture against calibrated stereo landmarks."""
from pathlib import Path
import sys
import numpy as np
import torch

RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[1]
sys.path.insert(0,str(RUN.parent/'2026-11-27_video34_elbow_audit'))
import audit as a
from calibrate import rays
from render_result import load_obj

GALLERY = RUN.parent/'2026-11-28_video003_v5_headonly'
FINAL = ROOT/'outputs/video003_v5_headonly_20261128'
SIDES = ('left','right')
LANDMARKS = ['Shoulder','Hip','Knee','Ankle']
KEYS = [side+'_'+landmark for landmark in LANDMARKS for side in ('L','R')]
torch.set_num_threads(1)
model, _ = a.original.w.ref.prev.ref.common.setup_model()
layer = model.layer['neutral'].eval()
faces = np.asarray(model.face)
cams = list(map(a.read,a.cameras()))
folder = a.OUT/'fit/0'
prepared = folder/'prepared.json'
src = a.read(a.PRIOR/'evidence/inputs.json')
assert a.sha(prepared)==src['shards']['0']
rows = {r['pair']:r for r in a.read(prepared)['items']}
chosen = {r['pair']:r for r in a.read(folder/'selected.json')}
bankfile = folder/'selected.npz'
with np.load(bankfile) as f:
    bank = dict(f)

def triangulate(xy, transforms):
    centers = np.array([-t[:3,:3].T@t[:3,3] for t in transforms])
    dirs = np.array([rays(uv[None],cam)[0]@t[:3,:3] for uv,cam,t in zip(xy,cams,transforms)])
    dirs /= np.linalg.norm(dirs,axis=1,keepdims=True)
    matrix = np.stack([dirs[0],-dirs[1]],axis=1)
    depth = np.linalg.lstsq(matrix,centers[1]-centers[0],rcond=None)[0]
    hit = centers+depth[:,None]*dirs
    assert min(depth)>0 and np.linalg.cond(matrix)<150
    return hit.mean(0),float(np.linalg.norm(hit[0]-hit[1])*1000)

def directions(j):
    s,h,k,f = j.reshape(4,2,3).mean(1)
    return {'torso':s-h,'thigh':h-k,'shin':k-f,'leg':h-f}

def pitch(v,basis):
    local = v@basis
    return float(np.rad2deg(np.arctan2(local[2],local[1])))

def angle(u,v):
    return a.angle(u,v)

result = {}
for i in range(1,11):
    key = f'v003_{i:02d}'
    row = rows[key]
    transforms = [np.array(row['inputs']['views'][side]['camera']['left_to_view']) for side in SIDES]
    points = {p['name']:p for p in row['points']}
    ids = [points[name]['native_index'] for name in KEYS]
    assert len(set(ids))==8
    xy = np.array([points[name]['xy'] for name in KEYS]).transpose(1,0,2)
    assert all(all(points[name]['valid']) for name in KEYS)
    tri, gaps = zip(*(triangulate(uv,transforms) for uv in xy.transpose(1,0,2)))
    tri = np.array(tri)
    fitted_path = FINAL/'poses'/f'{key}.npz'
    pack = dict(np.load(fitted_path))
    pose = pack['locked']
    vertices,joints = a.pack_pose(layer,pack,pose)
    obj_path = FINAL/'export'/f'{key}.obj'
    assert a.sha(obj_path)==a.read(GALLERY/'evidence'/f'{key}.json')['obj_sha256']
    vertices_on_disk, topology = load_obj(obj_path)
    assert np.array_equal(topology,faces) and np.max(abs(vertices_on_disk-vertices))<1e-8
    rot = a.original.w.old.mat
    basis = rot(pose[21])@rot(pack['global0'])
    before = pose.copy()
    slot = chosen[key]['offset']+2
    for index,field in ((slice(21),'body_pose'),(21,'delta'),(22,'translation')):
        before[index]=bank[field][slot]
    before[23:]=0
    assert np.array_equal(pack['global0'],bank['global0'][slot])
    _,v3_joints = a.pack_pose(layer,pack,before)
    d = {mode:directions(j) for mode,j in [('stereo',tri),('v3',v3_joints[ids]),('output',joints[ids])]}
    pitch_by_mode={mode:{label:pitch(v,basis) for label,v in ds.items()} for mode,ds in d.items()}
    uv = np.stack([a.projection(joints[ids]@t[:3,:3].T+t[:3,3],cam) for t,cam in zip(transforms,cams)])
    errors = np.linalg.norm(uv-xy,axis=2)
    distances = np.linalg.norm(joints[ids]-tri,axis=1)*1000
    group_px = {name:float(np.sqrt(np.mean(errors[:,j:j+2]**2))) for j,name in zip(range(0,8,2),LANDMARKS)}
    result[key]=dict(pitch_deg=pitch_by_mode,fit_vs_stereo_direction_deg={n:angle(d['stereo'][n],v) for n,v in d['output'].items()},
                     torso_vs_leg_angle_deg={n:angle(q['torso'],q['leg']) for n,q in d.items()},
                     two_ray_gaps_mm=dict(zip(KEYS,gaps)),delta_to_triangulation_mm=dict(zip(KEYS,distances.tolist())),
                     reprojection_rmse_px=group_px,obj_sha256=a.sha(obj_path),source_pose_sha256=a.sha(fitted_path))
a.write(RUN/'evidence/results.json',dict(frames=result,prepared_sha256=a.sha(prepared),archive_sha256=a.sha(bankfile),exit_status=0))
for key,r in result.items():
    print(key,{n:{k:round(x,1) for k,x in d.items()} for n,d in r['pitch_deg'].items()},
          'two-ray gap mm',max(r['two_ray_gaps_mm'].values()),'RMSE',r['reprojection_rmse_px'],flush=True)
