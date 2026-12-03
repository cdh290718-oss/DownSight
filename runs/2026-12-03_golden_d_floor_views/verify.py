"""Check the report's reference renders and the three Golden D entry points."""

import hashlib
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np

from egosmplx_pipeline.golden_d_views import floor_frame, render_floor_views


RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[1]
OUTPUT = ROOT/'outputs/golden_d_floor_views_20261203'


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def replay_result(name):
    return ROOT/(OUTPUT/f'{name}_final.log').read_text().splitlines()[-1]


def image_shape(path):
    image = cv2.imread(str(path))
    assert image is not None
    return list(image.shape)


def verify_reference():
    directory = ROOT/'runs/2026-12-02_arm_wrist_floor_views'
    spec = spec_from_file_location('reference_floor_views', directory/'render.py')
    archive = module_from_spec(spec)
    spec.loader.exec_module(archive)
    result = {}
    for key in archive.KEYS:
        meshes, faces, root, _ = archive.inputs(key)
        aligned, basis, origin = floor_frame(meshes, root)
        image = render_floor_views(dict(zip(archive.ROWS, meshes)), faces, root)
        ok, jpg = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 94])
        assert ok and jpg.tobytes() == (directory/'assets'/f'{key}.jpg').read_bytes()
        error = max(float(np.max(np.abs(v @ basis.T + origin - m))) for v, m in zip(aligned, meshes))
        heights = [float(v[:, 1].min() * 1000) for v in aligned]
        assert error < 1e-12 and abs(min(heights)) < 1e-9
        result[key] = dict(jpeg_identical=True, roundtrip_m=error, lowest_mm=heights)
    image = render_floor_views({'Wide pose': meshes[0] * 2}, faces, root)
    return dict(archived=result, enlarged_mesh_shape=list(image.shape))


def verify_v7():
    output = OUTPUT/'v7'
    report = read(output/'selection.json')
    assert sha(output/'selected.npz') == report['selected_sha256']
    old = ROOT/'outputs/golden_d_v7_rw100/0'
    last = {row['pair']: row for row in read(old/'selection.json')['rows']}
    views = read(output/'floor_views.json')
    rows = []
    with np.load(output/'selected.npz') as new, np.load(old/'selected.npz') as original:
        for row in report['rows']:
            pair = row['pair']
            reference = last[pair]
            shape = image_shape(output/views[pair])
            maximum = max(float(np.max(abs(new[k][row['index']] - original[k][reference['index']])))
                          for k in new.files)
            assert maximum < 1e-4 and row['choice'] == reference['choice']
            assert shape == [582, 860, 3]
            rows.append(dict(pair=pair, choice=row['choice'], archive_parameter_max_delta=maximum, shape=shape))
    assert report['exit_status'] == 0 and rows
    return rows


def verify_v8h():
    result = {}
    for clip in ('003', '004'):
        file = replay_result('v8h_'+clip)
        receipt = read(file)
        directory = file.parent
        reference = ROOT/'runss/2026-12-02_arm_wrist_rank/evidence'/f'video{clip}.json'
        actual = read(directory/'evidence'/reference.name)['cases']
        expected = read(reference)['cases']
        assert receipt['exit_status'] == 0 and actual.keys() == expected.keys()
        for key, row in actual.items():
            if 'render' in row:
                projection = row['render']['mesh_projection']
                assert row['obj_sha256'] == expected[key]['obj_sha256']
                assert projection['sha256'] == expected[key]['render']['mesh_projection']['sha256']
                assert sha(directory/'assets'/projection['name']) == projection['sha256']
                assert row['render']['visible_pixels'] == expected[key]['render']['visible_pixels']
            shape = image_shape(directory/'assets'/f'{key}_obj.jpg')
            assert shape == [1164 if 'render' in row else 582, 860, 3]
            result[key] = dict(shape=shape, choice=row['choice'], previous=row['previous'])
            if 'render' in row:
                result[key]['stereo_jpeg_identical'] = True
    return result


def verify_v9h():
    results = {}
    for frame in (274, 277):
        label = f'v9h_{frame}'
        path = replay_result(label)
        receipt = read(path)
        subprocess.run(['bash', 'runss/2026-12-02_golden_d_v9h/run.sh', 'check',
                        str(path.relative_to(ROOT))], check=True)
        shape = image_shape(path.parent/'floor_views.jpg')
        assert shape == [1164, 860, 3]
        results[str(frame)] = dict(status=receipt['status'], v8h_sha256=receipt['v8h_sha256'],
                                   v9h_sha256=receipt['v9h_sha256'], shape=shape)
    return results


if __name__ == '__main__':
    report = dict(reference=verify_reference(), v7=verify_v7(),
                  v8h=verify_v8h(), v9h=verify_v9h(), exit_status=0)
    (RUN/'evidence/verification.json').write_text(json.dumps(report, indent=2)+'\n')
