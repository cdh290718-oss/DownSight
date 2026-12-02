from pathlib import Path
import sys

RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[1]
OLD = ROOT / 'runs'
OUT = ROOT / 'outputs/video004_new_arms'
REAL = OLD / '2026-11-25_realvideo4_dv3'
BASE = OLD / '2026-11-29_video34_dv3_wrist_gated'
ARM = OLD / '2026-12-01_video34_early_arm_gallery'
sys.path.insert(0, str(REAL))
from fileset import SIDES, cameras, read, sha, write
