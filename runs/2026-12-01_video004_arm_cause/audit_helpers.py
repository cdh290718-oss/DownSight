"""Shared read-only setup and stereo pixel geometry for the arm diagnosis."""
import sys

import numpy as np
from scipy.optimize import least_squares
import torch

from sample import RUN, KEY
sys.path.insert(0,str(RUN.parent/'2026-12-01_video004_shoulder_hinge'))
from egosmplx_pipeline.io import read, sha
from fit_arms import Problem, body_reference
from geometry_terms import ArmMesh,Hinge,ShoulderSurface,gate,proj,src

ARM_IDS = (16,18,20,17,19,21)
CHAINS = {'left':(16,18,20), 'right':(17,19,21)}
NAMES = ('L_Shoulder','L_Elbow','L_Wrist','R_Shoulder','R_Elbow','R_Wrist')
CHANNELS = (5,7,62,6,8,41)


def unit(x):
    return x / max(1e-12,np.linalg.norm(x))


def project(camera, transform, xyz):
    return camera.world2camera(np.asarray(xyz)@transform[:3,:3].T + transform[:3,3])


def triangulate(xy,cameras,transforms,refine=True):
    t = transforms[1]
    origin = -t[:3,:3].T@t[:3,3]
    a,b = [unit(cam.camera2world_ray(uv[None])[0]) for cam,uv in zip(cameras,xy)]
    b = t[:3,:3].T@b
    m = np.column_stack((a,-b))
    depth,_,rank,_ = np.linalg.lstsq(m,origin,rcond=None)
    if rank!=2 or min(depth)<=0. or np.linalg.cond(m)>150.:
        return None
    p,q = a*depth[0],origin+b*depth[1]
    xyz = (p+q)*.5

    def residual(v):
        return np.concatenate([project(c,x,v[None])[0]-uv for c,x,uv in zip(cameras,transforms,xy)])
    initial = residual(xyz)
    if refine:
        best = least_squares(residual,xyz,max_nfev=30)
        if best.success and np.isfinite(best.x).all() and best.x[2]>0 and (t[:3,:3]@best.x+t[:3,3])[2]>0:
            xyz = best.x
    error = np.linalg.norm(residual(xyz).reshape(2,2),axis=1)
    return xyz,dict(ray_gap_mm=float(1000*np.linalg.norm(p-q)), ray_depth_m=depth.tolist(),
                    reprojection_px=error.tolist(), midpoint_reprojection_px=np.linalg.norm(initial.reshape(2,2),axis=1).tolist())


class Context:
    def __init__(self):
        torch.set_num_threads(1)
        cases,self.fits = gate.inputs()
        self.case = cases[KEY]
        self.row = self.case['row']
        self.pack = self.case['pack']
        self.base_pose = self.case['body']
        self.paths = gate.cameras()
        self.transforms = self.case['views']
        calibration = read(RUN.parent/'2026-11-25_realvideo4_dv3/evidence/calibration.json')
        assert [sha(p) for p in self.paths] == calibration['converted']
        assert np.array_equal(self.transforms[0],np.eye(4)) and np.allclose(self.transforms[1],calibration['T'])
        self.calibration = calibration
        self.model, self.camera = src.v3.ref.common.setup_model()
        self.cameras = [self.camera(p) for p in self.paths]
        self.layer = self.model.layer['neutral'].eval()
        self.faces = np.asarray(self.model.face,np.int32)
        self.parts = proj.groups(self.layer,self.faces)
        self.template = self.layer.v_template.detach().numpy()
        self.rest = (self.layer.J_regressor@self.layer.v_template).detach().numpy().astype(float)
        self.parents = self.layer.parents.numpy()
        vertices,joints = src.mesh(self.layer,self.base_pose,self.pack)
        self.surface = ShoulderSurface(self.faces,self.parts,self.template,self.rest,vertices)
        self.hinge = Hinge(self.rest,self.row['points'],self.cameras,self.transforms)
        self.mesh = ArmMesh(self.layer,self.base_pose,self.pack,{})
        self.zeros = torch.zeros((6,3),dtype=torch.float64),torch.zeros(6,dtype=torch.float64)
        self.state = self.mesh.model(*self.zeros)
        self.initial_v,self.initial_j = self.state[:2]
        assert np.max(abs(self.initial_v.numpy()-vertices))<3e-6
        assert np.max(abs(self.initial_j[:22].numpy()-joints[:22]))<3e-6
        _,_,self.cfg,self.inputs = body_reference.load_baseline()
        self.problem = Problem(self.case,self.pack,self.model,self.camera,self.cfg,self.mesh,self.surface,self.hinge,False)
        self.points = {p['native_index']:p for p in self.row['points']}
        self.names = dict(zip(ARM_IDS,NAMES))
        self.xy = {p:np.asarray(self.points[p]['xy'],dtype=float) for p in ARM_IDS}
        self.root = self.state[3][0].numpy()
