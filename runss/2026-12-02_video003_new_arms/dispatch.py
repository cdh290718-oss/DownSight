"""Reuse the Video 004 solvers and selector on the manifest for Video 003."""
import os
import runpy
import sys

from paths_local import RUN

REFERENCE = RUN.parent/'2026-12-02_video004_new_arms'
sys.path.insert(1, str(REFERENCE))
job = sys.argv[1]
if job in ('hands','prepare','fit','select','seed'):
    import body_job
    body_job.main(job)
else:
    import arm_job
    arm_job.early.CLIP = '003'
    os.environ['DOWNSIGHT_ARM_CLIP'] = '003'
    arm_job.torch.set_num_threads(1)
    arm_job.cv2.setNumThreads(1)
    if job=='diagnose':
        runpy.run_path(str(REFERENCE/'diagnose.py'),run_name='__main__')
    elif job in ('hinge','control'):
        arm_job.forearm.main(int(sys.argv[2]), job)
    else:
        {'early':arm_job.early.main,'measure':arm_job.measure.main,'render':arm_job.render}[job]()
