"""Reuse the exact RW20000 detector path from the original Video 004 run."""
from importlib.util import module_from_spec,spec_from_file_location
import sys

from sample import OUT,RUN
from egosmplx_pipeline.io import read,write

source = RUN.parent/'2026-11-25_realvideo4_dv3'
sys.path.insert(0,str(source))
spec = spec_from_file_location('archived_video_detector',source/'detect.py')
pipeline = module_from_spec(spec)
spec.loader.exec_module(pipeline)
pipeline.RUN = pipeline.OUT = OUT
write(OUT/'evidence/frames.json',read(OUT/'frames.json'))
pipeline.main()
