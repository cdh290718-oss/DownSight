"""Run the archived EgoSMPLX checkpoint on both native Video 004 eyes."""
import os
from pathlib import Path
import subprocess
import sys

from egosmplx_pipeline.io import read, sha, write

RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[1]
OUT = ROOT / 'outputs/video004_v7_network_spine_20261130'
ARCHIVE = ROOT / 'outputs/video34_dv3_wrist_gated_20261129'
SOURCE_RUN = RUN.parent / '2026-11-29_video34_dv3_wrist_gated'
CAMERAS = [ROOT / f'outputs/realvideo4_dv3_20261125/{side}_cal.json' for side in ('left', 'right')]
KEYS = [f'v004_{i:02d}' for i in range(1, 11)]


def main():
    configuration = read(ROOT / 'configs/pipeline.head01.developer.json')
    p = configuration['paths']
    checkpoint, config = Path(p['egosmplx_checkpoint']), Path(p['egosmplx_config'])
    digests = dict(checkpoint=sha(checkpoint), config=sha(config))
    assert digests['checkpoint'] == configuration['checkpoint_sha256']['egosmplx']
    assert digests['config'] == configuration['checkpoint_sha256']['egosmplx_config']
    receipt = read(SOURCE_RUN / 'evidence/inputs.json')
    assert [sha(c) for c in CAMERAS] == receipt['cameras']
    env = dict(os.environ, EGOSMPLX_REPO_ROOT=p['egosmplx_repo'])
    reports = {}
    for i, side in enumerate(('left', 'right')):
        images = {key: sha(ARCHIVE / f'images/{key}_{side}.png') for key in KEYS}
        assert all(h == receipt['cases'][key]['images'][i] for key, h in images.items())
        destination = OUT / f'network_{side}'
        destination.mkdir(exist_ok=False)
        args = [p['body_python'], '-m', 'egosmplx_pipeline.egosmplx_predict',
                '--image-dir', str(ARCHIVE / 'images'), '--image-glob', f'v004_*_{side}.png',
                '--fisheye-calibration', str(CAMERAS[i]), '--config-path', str(config),
                '--checkpoint-path', str(checkpoint), '--output-dir', str(destination),
                '--smplx-input-mode', 'full_image', '--no-detector']
        with (OUT / f'network_{side}.log').open('xb') as log:
            result = subprocess.run(args, env=env, cwd=p['egosmplx_repo'], stdout=log, stderr=subprocess.STDOUT)
        if result.returncode:
            print(f'{side}: exited {result.returncode}, see network_{side}.log', file=sys.stderr)
            sys.exit(result.returncode)
        manifest = read(destination / 'manifest.json')
        files = {}
        for key in KEYS:
            matches = list((destination / 'smplx').glob(f'{key}_{side}*_smplx.npz'))
            assert len(matches) == 1, (side, key, len(matches))
            files[key] = dict(file=matches[0].name, npz_sha256=sha(matches[0]), image_sha256=images[key])
        reports[side] = dict(files=files, manifest_sha256=sha(destination / 'manifest.json'),
                             images=len(images), mode=manifest['smplx_input_mode'], exit_status=result.returncode)
        print(f'{side}: {len(files)} pose predictions', flush=True)
    write(RUN / 'evidence/prediction.json', dict(model=checkpoint.name, assets_sha256=digests, cameras=receipt['cameras'],
          views=reports, gpu_count=1, no_detector=True, original_network_only=True, exit_status=0))


if __name__ == '__main__':
    main()
