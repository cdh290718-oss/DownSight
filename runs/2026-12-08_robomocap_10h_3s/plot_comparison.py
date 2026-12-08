"""Render the paired body and knee-angle errors without subject images."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def plot(comparison, destination):
    rows = comparison['rows']
    if not rows:
        raise ValueError('No paired predictions')
    by_frame = {row['frame']: row for row in rows}
    first = rows[0]['frame']
    last = rows[-1]['frame']
    frames = np.arange(first, last + 1)
    times = (frames - first) / 30
    fig = plt.figure(figsize=(12, 7.4), layout='constrained', facecolor='#FAFAF8')
    grid = fig.add_gridspec(2, 2, height_ratios=(1, 0.88))
    overall = fig.add_subplot(grid[0, :])
    knees = [fig.add_subplot(grid[1, i]) for i in range(2)]
    for ax in [overall, *knees]:
        ax.set_facecolor('#FAFAF8')
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='y', color='#D9DBD7', linewidth=0.7)
        ax.set_axisbelow(True)
        ax.set_xlabel('Seconds from first scored frame')
    for field, label, color in (('mpjpe_mm', 'MPJPE (left camera)', '#1C5D8A'),
                                ('pa_mpjpe_mm', 'PA-MPJPE (similarity aligned)', '#AA5C27')):
        values = [by_frame[index][field] if index in by_frame else np.nan for index in frames]
        overall.plot(times, values, label=label, color=color, linewidth=1.8)
    overall.set_title('Mean position error across 12 body joints', loc='left', fontweight='bold')
    overall.set_ylabel('Position error (mm)')
    overall.legend(loc='best', frameon=False)
    for ax, side, title in zip(knees, ('L', 'R'), ('Left knee', 'Right knee')):
        for field, label, color, style in (('knee_ref_deg', 'RoboMoCap reference', '#313D43', '-'),
                                            ('knee_pred_deg', 'Golden D v10h', '#1C5D8A', '--')):
            values = [by_frame[index][field][side] if index in by_frame else np.nan for index in frames]
            ax.plot(times, values, label=label, color=color, linestyle=style, linewidth=1.7)
        ax.set_title(title, loc='left', fontweight='bold')
        ax.set_ylabel('Hip–knee–ankle angle (degrees)')
        ax.legend(loc='best', frameon=False)
    summary = comparison['summary']
    fig.suptitle('Golden D v10h on RoboMoCap DR03 / session_007\n'
                 f'{summary["pairs"]}/{summary["requested_frames"]} paired frames · source window 5–8 s',
                 fontsize=16, fontweight='bold', ha='left', x=0.05)
    fig.savefig(destination, dpi=155)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('comparison', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    with args.comparison.open(encoding='utf-8') as data:
        plot(json.load(data), args.output)
