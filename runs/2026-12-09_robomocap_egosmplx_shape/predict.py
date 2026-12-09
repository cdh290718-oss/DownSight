"""Predict one EgoSMPLX beta vector per left image in the frozen RoboMoCap window."""
import os
from pathlib import Path
import subprocess

import numpy as np

from egosmplx_pipeline.io import read, sha, write

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT/'outputs/robomocap_10h_3s_20261208'
OUT = ROOT/'outputs/robomocap_egosmplx_shape_20261209'


def main():
    pairs = [r['pair'] for r in read(SOURCE/'window.json')['pairs']]
    inputs = read(SOURCE/'evidence/inputs.json')
    assert len(pairs) == len(set(pairs)) == 90
    images = SOURCE/'images'
    names = [f'{pair}_left.png' for pair in pairs]
    assert [p.name for p in sorted(images.glob('robo*_left.png'))] == names
    digests = [sha(images/name) for name in names]
    assert digests == [inputs['cases'][pair]['images'][0] for pair in pairs]
    camera = SOURCE/'camera_left.json'
    camera_sha = sha(camera)
    assert camera_sha == inputs['cameras'][0]
    config = read(ROOT/'configs/pipeline.head01.developer.json')
    paths = config['paths']
    weights = sha(paths['egosmplx_checkpoint'])
    config_sha = sha(paths['egosmplx_config'])
    assert weights == config['checkpoint_sha256']['egosmplx']
    assert config_sha == config['checkpoint_sha256']['egosmplx_config']
    output = OUT/'network'
    command = [paths['body_python'], '-Bu', '-m', 'egosmplx_pipeline.egosmplx_predict',
               '--image-dir', str(images), '--image-glob', 'robo*_left.png',
               '--fisheye-calibration', str(camera), '--config-path', paths['egosmplx_config'],
               '--checkpoint-path', paths['egosmplx_checkpoint'], '--output-dir', str(output),
               '--smplx-input-mode', 'full_image', '--no-detector', '--contact-sheet-limit', '0']
    env = dict(os.environ, PYTHONPATH=str(ROOT), PYTHONDONTWRITEBYTECODE='1',
               EGOSMPLX_REPO_ROOT=paths['egosmplx_repo'])
    print('Checked frozen inputs and starting EgoSMPLX on 90 images.',flush=True)
    proc = subprocess.run(command,cwd=paths['egosmplx_repo'],env=env)
    public_command = command.copy()
    public_command[0] = '<BODY_PYTHON>'
    for flag,label in (('--image-dir','<ROBO_WINDOW>/images'),
                       ('--fisheye-calibration','<ROBO_WINDOW>/camera_left.json'),
                       ('--config-path','<EGOSMPLX_CONFIG>'),('--checkpoint-path','<EGOSMPLX_CHECKPOINT>'),
                       ('--output-dir','<OUTPUT>/network')):
        public_command[public_command.index(flag)+1] = label
    info = dict(command=public_command, exit_status=proc.returncode, camera_sha256=camera_sha,
                model_sha256=weights, config_sha256=config_sha, checkpoint=Path(paths['egosmplx_checkpoint']).name)
    write(OUT/'prediction_execution.json',info)
    proc.check_returncode()
    manifest_file = output/'manifest.json'
    manifest = read(manifest_file)
    assert manifest['processed_images'] == manifest['projected_persons'] == len(pairs)
    assert not manifest['detector_enabled'] and manifest['smplx_input_mode'] == 'full_image'
    rows = []
    for pair,name,digest in zip(pairs,names,digests):
        name_in_network = Path(name).stem
        p = output/'smplx'/f'{name_in_network}_00_smplx.npz'
        meta = read(output/'meta'/f'{name_in_network}_00.json')
        assert Path(meta['image_path']).resolve() == (images/name).resolve()
        with np.load(p,allow_pickle=False) as payload:
            beta = payload['betas'].reshape(10)
            assert np.isfinite(beta).all()
        rows.append(dict(pair=pair,image_sha256=digest,prediction_sha256=sha(p),betas=beta.tolist()))
    beta = np.array([r['betas'] for r in rows], dtype=np.float32)
    write(OUT/'betas.json',dict(method='per_component_median',frames=len(rows),
          median=np.median(beta,axis=0).tolist(), first_frame=rows[0]['betas'], last_frame=rows[-1]['betas'],
          p05=np.percentile(beta,5,axis=0).tolist(), p95=np.percentile(beta,95,axis=0).tolist(),
          manifest_sha256=sha(manifest_file), elapsed_s=manifest['elapsed_sec'],rows=rows))


if __name__ == '__main__':
    main()
