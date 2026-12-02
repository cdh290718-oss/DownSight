"""Render the earlier visual preference beside the automatic choice on the same scales."""
from select_arms import (RUN, GROUP, OUT, DEST, CLIP, SIDES, cameras, read, write, inputs,
                         early, prior, proj, cone, selector, full_counts, mat, np, torch, cv2)
assert CLIP=='003'
torch.set_num_threads(1)
cv2.setNumThreads(1)
example=read(GROUP/'evidence/rejected_example.json')
key=example['pair']
cases,_=inputs()
c=cases[key]
record=read(DEST/(key+'_forearm.json'))
n=example['trial_index']
t=record['trials'][n]
src=early.src
src.OUT=OUT
model,_=src.v3.ref.common.setup_model()
layer=model.layer['neutral'].eval()
faces=np.asarray(model.face,np.int32)
rest=(layer.J_regressor@layer.v_template).numpy().astype(float)
parts=proj.groups(layer,faces)
labels=np.zeros(len(faces),np.uint8)
for i,name in enumerate(('head','L_hand','R_hand'),1):
    labels[parts==name]=i
mode,start,step=t['start'].split('_')
i=list(cases).index(key)+(early.MODES.index(mode)*len(early.SEEDS)+int(start))*len(cases)
body=c['body'].copy()
with np.load(OUT/'checkpoints.npz') as z:
    body[:23]=z[step][i]
for i,side in enumerate(SIDES):
    frame=selector.elbow_model.Elbow(rest,i)
    angles=frame.decompose(mat(body[17+i]))
    angle=t['target_twist']
    angles[2]=record['base']['elbow'][side]['twist_deg'] if angle=='original' else angle
    body[17+i]=selector.rv(frame.compose(angles))
means=layer.pose_mean.numpy().reshape(-1,3)[25:]
neutral=np.zeros_like(body)
neutral[23:]=-means
_,rh=src.mesh(layer,neutral,dict(betas=np.zeros(10),global0=np.zeros(3)))
world=prior.fk(body,c['pack'],rest,layer.parents.numpy())[1]
receipts=early.gate.receipts_for_attachment(key,read(GROUP/'evidence/hands.json')['samples'][key])
hand,_=src.attach(body,layer,means,rh,c['views'],receipts,key,world)
preferred,_=src.mesh(layer,hand,c['pack'])
assert full_counts(preferred,faces,parts)==example['whole_mesh']['Rejected trial']
meshes={'Strict':src.load_obj(OUT/'export'/(key+'_final.obj'))[0],
        'Previous example':preferred,'Relaxed selection':src.load_obj(DEST/(key+'_final.obj'))[0]}
proj.RUN=RUN
root=mat(c['body'][21])@mat(c['pack']['global0'])
images=[cv2.imread(str(OUT/'images'/f'{key}_{s}.png')) for s in SIDES]
render=cone.base.render(key+'_three',meshes,faces,root,labels,c['views'],images,list(map(read,cameras())),{})
write(RUN/'evidence/three.json',dict(render=render,example=n,automatic=record['selected'],exit_status=0))
