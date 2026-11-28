"""Replace the known Head observation with a calibrated stereo nose point."""
from pathlib import Path
import sys
import numpy as np
import torch
from smplx.vertex_ids import vertex_ids

RUN=Path(__file__).resolve().parent
ROOT=RUN.parents[1]
OUT=ROOT/'outputs/rw12_dv5_triangulated_nose_20261128'
sys.path.insert(0,str(RUN.parent/'2026-11-28_rw12_head_contour_only'))
from body_only import v3, torso_translation, TorsoOnly, camera_paths
read,write,sha=v3.read,v3.write,v3.sha
GOLD=v3.base.OUT
NOSE_INPUT=RUN.parent/'2026-11-28_rw12_headonly/evidence/inputs.json'
NOSE_VERTEX=vertex_ids['smplx']['nose']


def triangulate(row, cameras, adapters, pixels):
    tf = [np.asarray(row['inputs']['views'][e]['camera']['left_to_view']) for e in ('left','right')]
    origins = np.stack([-t[:3,:3].T @ t[:3,3] for t in tf])
    rays = np.stack([t[:3,:3].T @ cam.camera2world_ray(uv[None]*ad['scale']+ad['offset'])[0]
                     for t,cam,ad,uv in zip(tf,cameras,adapters,pixels)])
    rays /= np.linalg.norm(rays,axis=1,keepdims=True)
    matrix = np.column_stack([rays[0],-rays[1]])
    depth,_,rank,_ = np.linalg.lstsq(matrix,origins[1]-origins[0],rcond=None)
    points = origins + rays*depth[:,None]
    result = dict(nose_xy=pixels.tolist(),ray_depth_m=depth.tolist(),
                  ray_gap_mm=float(1000*np.linalg.norm(points[0]-points[1])),condition_number=float(np.linalg.cond(matrix)))
    if rank!=2 or result['condition_number']>=150 or min(depth)<=0:
        return None,dict(result,status='invalid_forward_intersection')
    return points.mean(0),dict(result,status='triangulated')


def prepare():
    model, camera = v3.ref.common.setup_model()
    layer=model.layer['neutral']
    rest=(layer.J_regressor @ layer.v_template).detach().numpy()
    cameras=[camera(p) for p in camera_paths()]
    adapters=[read(p)['input_adapter'] for p in camera_paths()]
    sources=read(NOSE_INPUT)['rows']
    gold={row['pair']:row for row in read(GOLD/'prepared.json')['items'] if row['condition']=='rw20000'}
    gallery=read(RUN.parent/'2026-11-23_fixed_floor24/evidence/sample.json')['rows']
    rows,receipts=[],{}
    prior_images=ROOT/'outputs/rw12_headonly_20261128/images'
    for case in gallery:
        if case['split']!='test': continue
        key=case['pair']
        source=gold[key]
        row={k:source[k] for k in ('pair','points','inputs','initial_body_rotation')}
        observations=sources[key]['eyes']
        for side in ('left','right'):
            f=prior_images/f'{key}_{side}.png'
            assert sha(f)==observations[side]['image_sha256']
        uv=np.array([observations[s]['nose_xy'] for s in ('left','right')])
        if np.isfinite(uv).all() and ((uv>=0)&(uv<872)).all():
            pos,record=triangulate(row,cameras,adapters,uv)
        else:
            pos,record=None,dict(status='outside_image',nose_xy=uv.tolist())
        if pos is None:
            row['torso_translation'],_=torso_translation(row,cameras,rest)
            row['torso_translation']=row['torso_translation'].tolist()
        row.update(condition='baseline',nose_position=None if pos is None else pos.tolist())
        rows.append(row)
        receipts[key]=dict(record,nose_cam3_m=row['nose_position'],
                           scores=[observations[s]['score'] for s in ('left','right')])
        print(key,receipts[key],flush=True)
    assert len(rows)==12 and set(sources)==set(receipts)
    write(OUT/'prepared.json',dict(items=rows))
    (OUT/'protocol.json').write_bytes((GOLD/'protocol.json').read_bytes())
    write(RUN/'evidence/inputs.json',dict(rows=receipts,nose_inputs_sha256=sha(NOSE_INPUT),
          prepared_sha256=sha(OUT/'prepared.json'),protocol_sha256=sha(OUT/'protocol.json'),
          cameras_sha256=list(map(sha,camera_paths()))))


class NoseProblem(TorsoOnly):
    def __init__(self, rows, cfg, model, camera_cls):
        adapted=[dict(row,head_position=row['nose_position'] or [0.,0.,0.]) for row in rows]
        super().__init__(adapted,cfg,model,camera_cls)
        layer=model.layer['neutral']
        rest=(layer.J_regressor @ layer.v_template).detach()
        self.nose_offset=(layer.v_template[NOSE_VERTEX]-rest[15]).detach()
        self.nose_valid=self.t([row['nose_position'] is not None for row in rows]).bool()
        with torch.no_grad():
            body,beta=self.parameters()
            joints,rot=self.fk(body,beta,self.global0,self.delta,torch.zeros_like(self.tr))
            fallback=self.t([row.get('torso_translation',[0.,0.,0.]) for row in rows])
            t=self.head_pos-self.nose_point(joints,rot)
            self.tr.copy_(torch.where(self.nose_valid[:,None],t,fallback))

    def nose_point(self,joints,rotation):
        return joints[:,15]+rotation @ self.nose_offset

    def objective(self,values):
        joints,rotation,beta=values
        _,ok,terms=super().objective(values)
        offset=(self.nose_point(joints,rotation)-self.head_pos)/self.cfg['head_position_sigma_m']
        terms['head_position']=self.cfg['head_position_weight']*offset.square().sum(1)*self.nose_valid
        return sum(terms.values()),ok,terms


def bind():
    v3.ref.camera_files=v3.base.fit.camera_files=camera_paths
    v3.base.trial.TorsoOnly=NoseProblem


if __name__=='__main__':
    torch.set_num_threads(1)
    sys.addaudithook(v3.base.fit.forbid_gt)
    if sys.argv[1]=='prepare':
        prepare()
    else:
        bind()
        v3.base.fit.RUN=v3.base.fit.OUT=OUT
        v3.base.fit.Problem=NoseProblem
        sys.argv=[__file__,'--threads','1']
        v3.base.fit.main()
