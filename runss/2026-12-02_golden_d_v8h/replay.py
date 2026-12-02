"""Replay the frozen final selection in a separate local directory."""
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT/'runss/2026-12-02_arm_wrist_rank'
sys.path.insert(0, str(SOURCE))
import rank

def main():
    clip = rank.CLIP
    directory = Path(tempfile.mkdtemp(prefix=clip+'_', dir=ROOT/'outputs/golden_d_v8h_replay'))
    (directory/'assets').mkdir()
    (directory/'evidence').mkdir()
    rank.RUN = rank.DEST = directory
    rank.main()
    filename = f'video{clip}.json'
    actual = rank.read(directory/'evidence'/filename)
    expected = rank.read(SOURCE/'evidence'/filename)
    assert actual['input_sha256'] == expected['input_sha256']
    assert actual['cases'].keys() == expected['cases'].keys()
    for key,row in actual['cases'].items():
        reference = expected['cases'][key]
        for field in ('previous','choice','matched','local_candidates','after','checks','palm_delta_deg'):
            assert row[field] == reference[field], (key,field)
        if 'obj_sha256' in reference:
            assert rank.sha(directory/(key+'_final.obj')) == reference['obj_sha256']
    verification = dict(method_id='golden-d-2d-v8h', clip=clip, exit_status=0,
                        reference_sha256=rank.sha(SOURCE/'evidence'/filename),
                        selected={k:r['choice'] for k,r in actual['cases'].items()})
    (directory/'verified.json').write_text(json.dumps(verification,indent=2)+'\n')
    print(directory.relative_to(ROOT)/'verified.json')

if __name__=='__main__':
    main()
