"""Verify frame provenance, paired controls, final geometry receipts and stage exits."""
import hashlib
import json
import math
import subprocess
from pathlib import Path

RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[1]
OUT = ROOT / 'outputs/video003_new_arms'
REFERENCE = RUN.parent / '2026-12-02_video004_new_arms'
EVIDENCE = RUN/'evidence'


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(name, data):
    (EVIDENCE/name).write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')


def verify():
    results = read(EVIDENCE/'results.json')
    samples = read(EVIDENCE/'frames.json')
    excluded = read(EVIDENCE/'sample_sources.json')['excluded']
    keys = [r['pair'] for r in samples]
    assert list(results['cases']) == keys == [f'v003_new{i:02d}' for i in range(1,5)]
    previous_fit = read(REFERENCE/'evidence/results.json')['early_fit']
    fit = results['early_fit']
    for k in ('steps','seeds','modes','checkpoints'):
        assert fit[k] == previous_fit[k]
    assert not set(keys).intersection(previous_fit['sources']['cases'])
    for eye in ('left','right'):
        indices = {f['views'][eye]['index_zero_based'] for f in samples}
        assert len(indices)==len(keys) and indices.isdisjoint(excluded[eye])
    assert sha(RUN/'assets/overview.jpg') == results['overview_sha256']
    selected = read(EVIDENCE/'selection.json')
    for frame in samples:
        key = frame['pair']
        case = results['cases'][key]
        for s,img in frame['views'].items():
            assert sha(OUT/'images'/f'{key}_{s}.png') == img['frame']
        assert sha(OUT/'export'/f'{key}_final.obj') == case['obj_sha256']
        for view in ('mesh_projection','full_render'):
            info = case['render'][view]
            assert sha(RUN/'assets'/info['name']) == info['sha256']
        for mode in ('control','hinge'):
            final = case[mode]
            assert final['selected'] == selected[key][mode]['selected']
            if final['selected'] is None:
                assert final['final']==case['baseline']['final'] and final['whole_mesh']==case['baseline']['whole_mesh']
                assert all(h['max_hand_joint_motion_mm']==0 for h in final['palm'].values())
            else:
                for name,value in final['whole_mesh'].items():
                    assert value<=case['baseline']['whole_mesh'][name]
    for mode,t in results['summary'].items():
        rows = [v[mode]['final'] for v in results['cases'].values()]
        weight = sum(r['weight'] for r in rows)
        assert math.isclose(t['body_px'],math.sqrt(sum(r['pixels']['sum_sq_px'] for r in rows)/sum(r['pixels']['n'] for r in rows)))
        if weight:
            assert math.isclose(t['plane_deg'],sum((r['plane'] or 0)*r['weight'] for r in rows)/weight)
        assert t['count']==sum(r['count'] for r in rows)
    diag=read(OUT/'fit/0/diagnostic_20000.json')
    assert diag['selected_feasible']==[True]*len(keys)
    save('body_diagnostic.json',diag)
    stages = ['sample','detect','prepare','fit','select','seed','hands','early','measure',
              *[f'{mode}_{i}' for mode in ('control','hinge') for i in range(4)],'render','diagnose','inspect_starts','rejected_example']
    codes = {k:int((OUT/(k+'.status')).read_text()) for k in stages}
    assert all(code==0 for code in codes.values())
    save('execution.json',dict(baseline_commit=subprocess.check_output(
        ['git','rev-parse','af19044^{commit}'],cwd=ROOT,text=True).strip(),
        run_command=f'bash {RUN.relative_to(ROOT)}/execute.sh',stage_exit_codes=codes,
        verify_command=f'python -B {RUN.relative_to(ROOT)}/verify.py',exit_status=0,
        archived_sources={f:sha(REFERENCE/f) for f in ('body_job.py','arm_job.py','diagnose.py')},
        private_trial_receipts={p.name:sha(p) for p in sorted(OUT.glob('*_forearm.json'))},
        worktree='New run and index entry; pre-existing unrelated changes.'))


if __name__=='__main__':
    verify()
