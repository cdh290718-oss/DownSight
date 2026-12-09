"""Bind the archived Video 004 body and hand pipeline to full-clip batches."""
import sys

from paths_local import OUT, REFERENCE, RUN, read

sys.path.insert(1, str(REFERENCE))


def prepare(body_job):
    """Allow a narrow sensor-edge continuation for head initialization."""
    from functools import wraps

    import numpy as np

    original = body_job.prepare

    @wraps(original)
    def adapt(prior):
        triangulate = prior.triangulate

        def head_shoulder(point, cameras, stereo):
            if all(point['valid']):
                return triangulate(point, cameras, stereo)
            xy = np.asarray(point['xy'])
            limits = np.array([1280, 720])
            assert point['name'] in ('L_Shoulder', 'R_Shoulder') and sum(point['valid']) == 1
            beyond = np.maximum(-xy, xy-limits).max()
            assert 0 <= beyond <= 16, (point['name'], xy, beyond)
            value, receipt = triangulate(dict(point, valid=[True, True]), cameras, stereo)
            receipt.update(in_image=point['valid'], head_seed_only=True,
                           outside_sensor_px=float(beyond))
            return value, receipt

        prior.triangulate = head_shoulder
        original(prior)

    body_job.prepare = adapt
    body_job.main('prepare')
    cases = read(RUN/'evidence/inputs.json')['cases']
    adjusted = [key for key, case in cases.items() if any(p.get('head_seed_only') for p in case['shoulders'])]
    if adjusted:
        print('Head seed used near-edge detections only in', len(adjusted), 'frames:', *adjusted, flush=True)


def main():
    stage = sys.argv[1]
    if stage == 'detect':
        import detect
        detect.RUN, detect.OUT = RUN, OUT
        detect.main()
    elif stage in ('prepare', 'fit', 'select', 'seed', 'hands'):
        import body_job
        if stage == 'prepare':
            prepare(body_job)
        else:
            body_job.main(stage)
    elif stage in ('early', 'measure'):
        import arm_job
        arm_job.early.torch.set_num_threads(1)
        {'early': arm_job.early.main, 'measure': arm_job.measure.main}[stage]()
    elif stage == 'finish':
        from video004_selector import solve
        solve()
    else:
        raise ValueError(stage)


if __name__ == '__main__':
    main()
