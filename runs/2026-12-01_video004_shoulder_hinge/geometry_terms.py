"""Shoulder collision and shape terms, and a side-specific elbow hinge."""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[1]
OUT = ROOT / 'outputs/video004_shoulder_hinge_20261201'


def load(name, relative):
    spec = spec_from_file_location(name, RUN.parent / relative)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


old = load('shoulder_cones', '2026-11-30_video004_conical_from_dv3/from_dv3.py')
elbow_model = load('model_elbow', '2026-11-24_elbow_limits/limits.py')
cone = old.cone
prior, proj, gate, src = cone.prior, cone.proj, cone.gate, cone.src
as_t, rot, mat, rv = cone.as_t, cone.exp_rotation, cone.mat, cone.rv
strict_intersections = cone.old.self_intersections
SIDES = ('left', 'right')
ARMS, NEXT = old.ARMS, old.NEXT
RADIUS_M = .17
SHALLOW_MM = .60
AREA_ALLOWANCE_MM2 = 160.
AREA_SCALE_MM2 = 300.


def unit(value):
    return F.normalize(value, dim=-1, eps=1e-12)


def angle_between(a, b):
    return torch.atan2(torch.linalg.vector_norm(torch.cross(a, b, dim=-1), dim=-1), (a*b).sum(-1))


def matrix_angle(value):
    sine = .5 * torch.linalg.vector_norm(
        torch.stack([value[..., 2, 1]-value[..., 1, 2],
                     value[..., 0, 2]-value[..., 2, 0],
                     value[..., 1, 0]-value[..., 0, 1]], dim=-1), dim=-1)
    cosine = (value.diagonal(dim1=-2, dim2=-1).sum(-1)-1)/2
    return torch.atan2(sine, cosine)


class ArmMesh(cone.Mesh):
    """The archived standard SMPL-X forward pass with compensated bone-axis rotations."""
    def __init__(self, layer, pose, pack, wrist_targets):
        super().__init__(layer, pose, pack)
        self.axes = unit(self.rest[list(NEXT)]-self.rest[list(ARMS)])
        self.wrist_targets = {20+i: as_t(q) for i,q in wrist_targets.items()}

    def model(self, angular, twist):
        local = list(self.local.unbind())
        for idx, change in zip(ARMS, rot(angular)):
            local[idx] = local[idx] @ change
        for joint, child, change in zip(ARMS, NEXT, rot(twist[:, None]*self.axes)):
            # Counter-rotate the child so a pure axial start preserves downstream centers.
            local[joint] = local[joint] @ change
            local[child] = change.T @ local[child]
        joints, world = [self.root], [local[0]]
        for i,parent in enumerate(self.parents[1:], 1):
            joints.append(joints[parent]+world[parent]@self.pairwise_offsets[i-1])
            if i in self.wrist_targets:
                local[i] = world[parent].T @ self.wrist_targets[i]
            elif i in (20,21):
                local[i] = self.local[i]
            world.append(world[parent] @ local[i])
        world, joints, local = torch.stack(world), torch.stack(joints), torch.stack(local)
        corrected = self.template + (((local[1:]-self.eye).reshape(-1) @ self.correctives).reshape(-1,3))
        translation = joints-(world@self.rest[:,:,None]).squeeze(-1)
        weighted = (self.weights @ world.reshape(-1,9)).reshape(-1,3,3)
        vertices = (weighted @ corrected[:,:,None]).squeeze(-1)+self.weights@translation
        return vertices, joints, local, world

    def export(self, local):
        pose = self.pose.copy().astype(float)
        ids = np.array((*ARMS, 20, 21))
        pose[ids-1] = rv(local[ids].detach().numpy())
        return pose


def crossing_depth(triangles):
    """Local triangle straddle depth in mm, not a volumetric penetration distance."""
    a,b = triangles.unbind(1)

    def straddle(sample, plane):
        normal = unit(torch.cross(plane[:,1]-plane[:,0],plane[:,2]-plane[:,0],dim=-1))
        signed = ((sample-plane[:,:1])*normal[:,None]).sum(-1)
        return torch.minimum(signed.max(1).values,-signed.min(1).values).clamp_min(0.)

    return 1000 * torch.minimum(straddle(a,b), straddle(b,a))


class ShoulderSurface:
    def __init__(self, faces, parts, template, rest, reference):
        nearby = [np.linalg.norm(template-rest[16+i], axis=1)<RADIUS_M for i in range(2)]
        candidates = np.isin(parts, ('trunk','L_upperarm','R_upperarm'))
        self.patch = (nearby[0] | nearby[1])[faces].all(1) & candidates
        self.ids = np.flatnonzero(self.patch)
        self.faces_np = faces[self.ids]
        self.parts = parts[self.ids]
        self.faces = torch.as_tensor(self.faces_np, dtype=torch.long)
        centers = template[self.faces_np].mean(1)
        distances = np.linalg.norm(centers[:,None,:]-rest[[16,17]],axis=-1)
        self.face_sides = torch.as_tensor(distances.argmin(1))
        self.face_area_mm2 = 5e5 * torch.linalg.vector_norm(
            torch.cross(as_t(template[self.faces_np[:,1]]-template[self.faces_np[:,0]]),
                        as_t(template[self.faces_np[:,2]]-template[self.faces_np[:,0]]),dim=-1),dim=-1)
        edges = np.concatenate([self.faces_np[:,[i,(i+1)%3]] for i in range(3)])
        unique, inv, counts = np.unique(np.sort(edges,axis=1),axis=0,return_inverse=True,return_counts=True)
        self.edges = torch.as_tensor(unique[counts==2],dtype=torch.long)
        owners = np.tile(np.arange(len(self.faces_np)),3)
        self.adjacent = torch.as_tensor(owners[np.argsort(inv,kind='stable')][np.repeat(counts==2,counts)].reshape(-1,2))
        self.edge_sides = self.face_sides[self.adjacent[:,0]]
        nominal,_ = self.edge_values(as_t(template))
        self.nominal = nominal.clamp_min(1e-7)
        length, angles = self.edge_values(as_t(reference))
        self.reference_ratio, self.reference_angle = length/self.nominal, angles

    def hits(self, vertices):
        return torch.as_tensor(strict_intersections(vertices.detach().numpy(), self.faces_np),
                               dtype=torch.long).reshape(-1,2)

    def edge_values(self, vertices):
        a,b = vertices[self.edges].unbind(1)
        tri = vertices[self.faces]
        normal = unit(torch.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0],dim=-1))
        first,second = normal[self.adjacent].unbind(1)
        return torch.linalg.vector_norm(a-b,dim=-1), torch.rad2deg(angle_between(first,second))

    def values(self, vertices, pairs):
        depths = crossing_depth(vertices[self.faces[pairs]])
        left,right = pairs.unbind(1)
        sides = self.face_sides[left]
        # Classify a trunk / arm crossing by the arm side. Other pairs use the nearer shoulder.
        sides = torch.where(torch.as_tensor(self.parts[right] == 'L_upperarm'), 0, sides)
        sides = torch.where(torch.as_tensor(self.parts[right] == 'R_upperarm'), 1, sides)
        sides = torch.where(torch.as_tensor(self.parts[left] == 'L_upperarm'), 0, sides)
        sides = torch.where(torch.as_tensor(self.parts[left] == 'R_upperarm'), 1, sides)
        area = self.face_area_mm2[pairs].min(1).values
        length, angles = self.edge_values(vertices)
        return depths, area, sides, length/self.nominal, angles

    def loss(self, vertices, pairs):
        depth, area, sides, ratio, angles = self.values(vertices,pairs)
        costs = []
        for side in (0,1):
            use = sides==side
            # Aggregate the area of each hit face once, even if it crosses many neighbours.
            coverage = ((depth[use]-.15)/SHALLOW_MM).clamp(0.,1.)
            occupied = torch.zeros_like(self.face_area_mm2).scatter_reduce(
                0, pairs[use].reshape(-1), coverage.repeat_interleave(2), reduce='amax', include_self=True)
            area_above = F.relu(((occupied*self.face_area_mm2).sum()-AREA_ALLOWANCE_MM2)/AREA_SCALE_MM2)
            depth_cost = (area[use]*((depth[use]-SHALLOW_MM).relu()/1.5).square()).sum()/AREA_SCALE_MM2
            edge = self.edge_sides==side
            ratio_slack = (ratio[edge]-self.reference_ratio[edge]).abs()
            stretch = ((ratio_slack-.075).relu()/.2).square().mean()
            fold = ((angles[edge]-torch.maximum(self.reference_angle[edge]+8., angles.new_tensor(45.))).relu()/20.).square().mean()
            costs.append(torch.stack((depth_cost+.30*area_above.square(),stretch+fold)))
        return torch.stack(costs)

    @torch.no_grad()
    def measure(self, vertices, pairs):
        depth, _, sides, ratio, angles = self.values(vertices,pairs)
        rows = {}
        for i,side in enumerate(SIDES):
            use, edge = sides==i,self.edge_sides==i
            hit = pairs[use].flatten().unique()
            supported = pairs[use & (depth>SHALLOW_MM)].flatten().unique()
            labels = self.parts[pairs[use]]
            arm = ('L_upperarm','R_upperarm')[i]
            rows[side] = dict(count=int(use.sum()), arm_trunk=int(((labels==arm).any(1)&(labels=='trunk').any(1)).sum()),
                deep_count=int((depth[use]>SHALLOW_MM).sum()), max_depth_mm=float(depth[use].max()) if use.any() else 0.,
                depth_above_mm=float((depth[use]-SHALLOW_MM).relu().sum()),
                unique_contact_area_mm2=float(self.face_area_mm2[hit].sum()),
                deep_contact_area_mm2=float(self.face_area_mm2[supported].sum()),
                stretch_p95_pct=100*float(torch.quantile(ratio[edge],.95)-1),
                compression_p95_pct=100*float(1-torch.quantile(ratio[edge],.05)),
                fold_p95_deg=float(torch.quantile(angles[edge],.95)),
                new_sharp_edges=int(((angles[edge]>45.)&(angles[edge]-self.reference_angle[edge]>25.)).sum()))
        return rows


class Hinge:
    def __init__(self, rest, observations, cameras, transforms):
        self.frames = [elbow_model.Elbow(rest,i) for i in range(2)]
        for frame in self.frames:
            frame.check()
        self.basis = as_t(np.stack([f.axes for f in self.frames]))
        self.sign = as_t(np.stack([f.sign for f in self.frames]))
        right = transforms[1]
        inv, center = right[:3,:3].T, -right[:3,:3].T@right[:3,3]
        points = {p['native_index']:p for p in observations}

        def solve(index):
            point = points[index]
            if not all(point['valid']):
                return None
            a,b = [cam.camera2world_ray(np.asarray(uv)[None])[0] for cam,uv in zip(cameras,point['xy'])]
            a, b = a/np.linalg.norm(a), inv@(b/np.linalg.norm(b))
            system = np.column_stack((a,-b))
            depths,_,rank,_ = np.linalg.lstsq(system,center,rcond=None)
            if rank!=2 or min(depths)<=0 or np.linalg.cond(system)>150:
                return None
            p,q = a*depths[0],center+b*depths[1]
            point3d = (p+q)/2
            error = max(np.linalg.norm(cam.world2camera((t[:3,:3]@point3d+t[:3,3])[None])[0]-uv)
                        for cam,t,uv in zip(cameras,transforms,point['xy']))
            return point3d, np.linalg.norm(p-q), error

        self.observations = []
        for chain in elbow_model.CHAINS:
            found = [solve(j) for j in chain]
            if any(x is None for x in found):
                self.observations.append(dict(weight=0., normal=[0.,0.,0.], reason='missing or unstable rays'))
                continue
            a,b,c = [p[0] for p in found]
            first,second = elbow_model.unit(b-a),elbow_model.unit(c-b)
            cross = np.cross(first,second)
            sine = np.linalg.norm(cross)
            gap, error = max(x[1] for x in found),max(x[2] for x in found)
            weight = min(1., (sine/.45)**2) * max(0.,1-(gap/.045)**2) * max(0.,1-(error/24)**2)
            if sine < .17:
                weight = 0.
            self.observations.append(dict(weight=float(weight), normal=(cross/max(sine,1e-12)).tolist(),
                bend_deg=float(np.rad2deg(np.arctan2(sine,first@second))), ray_gap_mm=float(1000*gap), reprojection_px=float(error)))
        self.normal = as_t([d['normal'] for d in self.observations])
        self.confidence = as_t([d['weight'] for d in self.observations])

    def values(self, local, world):
        q = self.basis.transpose(1,2)@local[[18,19]]@self.basis
        angles = torch.rad2deg(torch.stack((torch.atan2(q[:,1,0],q[:,0,0]),
            torch.atan2(-q[:,2,0],torch.linalg.vector_norm(q[:,:2,0],dim=1)),
            torch.atan2(q[:,2,1],q[:,2,2])),dim=1))*self.sign
        hinges = (world[[16,17]] @ (self.basis[:,:,2]*self.sign[:,:1])[:,:,None]).squeeze(-1)
        discrepancy = angle_between(hinges, self.normal + (1-self.confidence.gt(0).to(hinges.dtype))[:,None]*hinges)
        return angles, discrepancy

    def loss(self, local, world):
        angles, error = self.values(local,world)
        low,high = as_t(elbow_model.LOW),as_t(elbow_model.HIGH)
        bound = (F.relu(low-angles)+F.relu(angles-high))/20
        plane = ((torch.rad2deg(error)-12.).relu()/30.).square()*self.confidence
        return bound.square().sum(1) + .55*plane
