"""Render the full v10h clip with the same shared template used during fitting."""
import argparse
from pathlib import Path

from fit_clip import PRIOR, install_baked_shape, load


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    out = parser.parse_args().out.resolve()
    install_baked_shape(out)
    archived = load('robo_shape_archived_render', PRIOR / 'render_raw.py')
    archived.VIDEO = 'robomocap_v10h_official22_fitted_shape_raw'
    archived.render(out)


if __name__ == '__main__':
    main()
