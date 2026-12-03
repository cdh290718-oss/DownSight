"""Compare the sorted intersection pair IDs on real full and shoulder meshes."""
import hashlib
import json
import sys
import numpy as np
import rw

early,cases,_,_,_,_=rw.bind(0)
sys.path.insert(0,str(rw.RUN.parent/'2026-12-02_golden_d_v9h'))
import torch
from geometry_terms import strict_intersections
from collision_cpu import intersections
from fit_arms import ShoulderSurface,proj

torch.set_num_threads(1)
case=cases['pair009']
model,_=early.src.v3.ref.common.setup_model()
layer=model.layer['neutral'].eval()
faces=np.asarray(model.face,np.int32)
v,_=early.src.mesh(layer,case['body'],case['pack'])
rest=(layer.J_regressor@layer.v_template).numpy()
shoulder=ShoulderSurface(faces,proj.groups(layer,faces),layer.v_template.numpy(),rest,v)
records={}
for label,indices in [('whole',faces),('shoulder',shoulder.faces_np)]:
    expected=np.asarray(sorted(strict_intersections(v,indices)),dtype=np.int64).reshape(-1,2)
    actual=intersections(v,indices)
    assert np.array_equal(expected,actual)
    records[label]=dict(count=len(expected),pair_index_sha256=hashlib.sha256(expected.tobytes()).hexdigest())
(rw.RUN/'evidence/collision_pairs.json').write_text(json.dumps(records,indent=2)+'\n')
