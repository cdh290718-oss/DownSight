"""Apply the current shoulder shape metrics to the older low-intersection result."""
import numpy as np
import torch

from geometry_terms import RUN, ShoulderSurface, as_t, gate, old, proj, src
from egosmplx_pipeline.io import read, sha, write


def main():
    torch.set_num_threads(1)
    cases,_ = gate.inputs()
    case = cases['v004_09']
    model,_ = src.v3.ref.common.setup_model()
    layer = model.layer['neutral'].eval()
    faces = np.asarray(model.face,np.int32)
    parts = proj.groups(layer,faces)
    template = layer.v_template.detach().numpy()
    rest = (layer.J_regressor@layer.v_template).detach().numpy()
    reference,_ = src.mesh(layer,case['body'],case['pack'])
    surface = ShoulderSurface(faces,parts,template,rest,reference)
    previous_path = old.RUN/'evidence/results.json'
    previous = read(previous_path)
    obj = old.OUT/'export'/previous['obj']['name']
    assert sha(obj)==previous['obj']['sha256']
    vertices,topology = src.load_obj(obj)
    assert np.array_equal(faces,topology)
    vertices = as_t(vertices)
    shoulder = surface.measure(vertices,surface.hits(vertices))
    assert sum(row['count'] for row in shoulder.values())==previous['variants']['conical']['shoulder']
    write(RUN/'evidence/prior_case09.json',dict(older_result_sha256=sha(previous_path),old_obj_sha256=sha(obj),
          shoulder=shoulder,reprojection={k:previous['variants']['conical'][k]
                         for k in ('rmse_px','wrist_rmse_px')},exit_status=0))


if __name__=='__main__':
    main()
