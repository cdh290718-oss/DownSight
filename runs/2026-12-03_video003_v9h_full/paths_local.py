import os
import sys
from pathlib import Path

SOURCE = Path(__file__).resolve().parent
ROOT = SOURCE.parents[1]
OLD = ROOT / 'runs'
REAL = OLD / '2026-11-25_realvideo4_dv3'
ARM = OLD / '2026-12-01_video34_early_arm_gallery'
BASE = OLD / '2026-11-29_video34_dv3_wrist_gated'
sys.path.insert(0, str(REAL))
from fileset import SIDES, SESSION, cameras, read, sha, write

WORK = ROOT / 'outputs/video003_v9h_full'
OUT = RUN = WORK / os.environ.get('V8H_BATCH', 'all')
