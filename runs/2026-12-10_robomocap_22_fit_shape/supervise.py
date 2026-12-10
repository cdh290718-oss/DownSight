"""Copy references to the frozen observations, then run the archived scheduler."""
import argparse
import importlib.util
import json
from pathlib import Path

RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[1]
SOURCE = ROOT / 'outputs/robomocap_v10h_official22_full_20261209'
PRIOR = ROOT / 'runs/2026-12-09_robomocap_v10h_official22_full'


def link_inputs(out):
    assert int((out / 'execution/shape.rc').read_text()) == 0
    proof = json.loads((out / 'shape_evidence.json').read_text())
    inputs = json.loads((SOURCE / 'projection_summary.json').read_text())
    assert proof['frames'] == inputs['pairs'] and proof['source_body_input_sha256'] == inputs['body_input_sha256']
    for name in ('images', 'actions', 'camera_left.json', 'camera_right.json', 'window.json',
                 'projection_summary.json', 'score_window.py', 'prepare_window.py', 'run_v10h.py'):
        (out / name).symlink_to(SOURCE / name)
    (out / 'evidence/inputs.json').symlink_to(SOURCE / 'evidence/inputs.json')
    for i in range(inputs['shards']):
        name = f'input_{i}.json'
        (out / 'body' / name).symlink_to(SOURCE / 'body' / name)
    (out / 'verification.json').write_text(json.dumps(dict(
        revision='9c4e42d1bab3039a46bc1bd87ce17b7330308a5e',
    )) + '\n')
    (out / 'execution/prepare.rc').write_text('0\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    out = parser.parse_args().out.resolve()
    link_inputs(out)
    spec = importlib.util.spec_from_file_location('robo_shape_archived_job', PRIOR / 'supervise.py')
    archived = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(archived)
    archived.RUN = RUN
    archived.supervise(out)


if __name__ == '__main__':
    main()
