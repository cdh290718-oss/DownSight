"""Bind the shared neutral shape to the archived v10h clip stages."""
import argparse
import importlib.util
from pathlib import Path

from shape import ROOT, install_baked_shape

PRIOR = ROOT / 'runs/2026-12-09_robomocap_v10h_official22_full'
ARCHIVE = ROOT / 'outputs/robomocap_10h_3s_20261208'


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('body', 'seed', 'hands', 'early', 'select'))
    parser.add_argument('out', type=Path)
    parser.add_argument('--shard', type=int)
    parser.add_argument('--part', type=int, choices=(0, 1))
    args = parser.parse_args()
    out = args.out.resolve()
    install_baked_shape(out)
    prior = load('robo_shape_archived_fitting', PRIOR / 'fit_clip.py')
    prior.run(args.stage, out, args.shard, args.part)


if __name__ == '__main__':
    main()
