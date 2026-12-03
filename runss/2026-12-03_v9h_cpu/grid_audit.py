"""Count the original eligible single-arm candidates for the unresolved pair009."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from time import monotonic

import rw
import numpy as np


def main():
    rw.arm_modules()
    sys.path.insert(0,str(rw.RUN.parent/'2026-12-02_golden_d_v9h'))
    import v9h
    import fast_cpu
    # The original scalar grid and original local filters are run in full. Only
    # the broad phase changes. Stop just before the expensive Cartesian product.
    captures = []
    def inspect_product(*streams,key):
        sizes = [len(stream.__reduce__()[1][1]) for stream in streams]
        if len(set(sizes))>1:
            raise ValueError('inconsistent right-side pool')
        captures.append(dict(left=len(streams),right=sizes[0] if sizes else 0,
                             cartesian_size=sum(sizes)))
        return iter(())
    v9h.merge = inspect_product
    v9h.ShoulderSurface = fast_cpu.Surface
    v9h.full_counts = fast_cpu.whole_counts
    dest=rw.ROOT/'outputs/v9h_cpu_20261203/grid_audit'
    dest.mkdir(exist_ok=False)
    started=monotonic()
    rw.main(SimpleNamespace(shard=0,keys=['pair009'],reference=True,output=dest))
    assert len(captures)==1
    (dest/'counts.json').write_text(json.dumps(dict(**captures[0],seconds=monotonic()-started),indent=2))


if __name__=='__main__':
    main()
