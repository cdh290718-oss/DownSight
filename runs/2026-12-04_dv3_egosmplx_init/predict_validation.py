"""Produce matched left-eye EgoSMPLX predictions for the frozen RWfull validation pairs."""
import argparse
import os
from pathlib import Path
import subprocess

from egosmplx_pipeline.io import read, sha, write

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'outputs/rwfull_validation_20261204'


def main(output):
    receipt = read(SOURCE / 'evidence/inputs.json')
    cases = receipt['cases']
    camera = Path(read(SOURCE / 'body/input_0.json')['cameras'][0])
    if sha(camera) != receipt['cameras'][0]:
        raise ValueError('Left calibration does not match the frozen validation')
    config = read(ROOT / 'configs/pipeline.head01.developer.json')
    paths = config['paths']
    assets = {name: sha(paths[name]) for name in ('egosmplx_checkpoint', 'egosmplx_config')}
    expected = config['checkpoint_sha256']
    if assets != {'egosmplx_checkpoint': expected['egosmplx'], 'egosmplx_config': expected['egosmplx_config']}:
        raise ValueError('EgoSMPLX model or config does not match the configured checkpoint')
    output.mkdir()
    staged = output / 'left_images'
    staged.mkdir()
    for pair, case in cases.items():
        image = Path(case['paths'][0])
        if sha(image) != case['images'][0]:
            raise ValueError(f'{pair}: left image checksum mismatch')
        (staged / f'{pair}.png').symlink_to(image)
    network = output / 'ego_left'
    env = dict(os.environ, PYTHONPATH=str(ROOT), PYTHONDONTWRITEBYTECODE='1',
               EGOSMPLX_REPO_ROOT=paths['egosmplx_repo'])
    command = [paths['body_python'], '-Bu', '-m', 'egosmplx_pipeline.egosmplx_predict',
               '--image-dir', str(staged), '--image-glob', '*.png',
               '--fisheye-calibration', str(camera), '--config-path', paths['egosmplx_config'],
               '--checkpoint-path', paths['egosmplx_checkpoint'], '--output-dir', str(network),
               '--smplx-input-mode', 'full_image', '--no-detector', '--contact-sheet-limit', '0']
    with (output / 'predict.log').open('xb') as log:
        result = subprocess.run(command, cwd=paths['egosmplx_repo'], env=env, stdout=log, stderr=subprocess.STDOUT)
    public_command = command.copy()
    public_command[0] = '<BODY_PYTHON>'
    for flag, label in (('--image-dir', '<OUTPUT>/left_images'), ('--fisheye-calibration', '<LEFT_CAMERA>'),
                        ('--config-path', '<EGOSMPLX_CONFIG>'), ('--checkpoint-path', '<EGOSMPLX_CHECKPOINT>'),
                        ('--output-dir', '<OUTPUT>/ego_left')):
        public_command[command.index(flag) + 1] = label
    execution = dict(command=public_command, exit_status=result.returncode, assets_sha256=assets,
                     camera_sha256=receipt['cameras'][0], checkpoint=Path(paths['egosmplx_checkpoint']).name)
    write(output / 'prediction.json', execution)
    result.check_returncode()
    manifest_path = network / 'manifest.json'
    manifest = read(manifest_path)
    if manifest['processed_images'] != len(cases) or manifest['projected_persons'] != len(cases):
        raise ValueError('EgoSMPLX did not produce exactly one prediction for each validation image')
    predictions = {}
    for pair, case in cases.items():
        path = network / 'smplx' / f'{pair}_00_smplx.npz'
        metadata = read(network / 'meta' / f'{pair}_00.json')
        if Path(metadata['image_path']).resolve() != Path(case['paths'][0]).resolve():
            raise ValueError(f'{pair}: prediction metadata references a different image')
        predictions[pair] = dict(file=str(path.relative_to(output)), sha256=sha(path), image_sha256=case['images'][0])
    execution.update(images=len(cases), predictions=predictions, manifest_sha256=sha(manifest_path),
                     mode=manifest['smplx_input_mode'], detector_enabled=manifest['detector_enabled'],
                     elapsed_seconds=manifest['elapsed_sec'])
    write(output / 'prediction.json', execution)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    main(parser.parse_args().output.resolve())
