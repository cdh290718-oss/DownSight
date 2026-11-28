"""Prepare an image-geometry-only feasible start for initially infeasible frames."""
import sys
import torch
from anchor24 import OUT, RUN, ShoulderProblem, guard, prev, read, sha, v3, write
RETRY = OUT/'positive_start'


class PositiveStart(ShoulderProblem):
    def __init__(self, rows, cfg, model, camera):
        super().__init__(rows, cfg, model, camera)
        with torch.no_grad():
            xyz = self.forward()[0][:,self.native_ids]
            for i, row in enumerate(rows):
                needed = 0.
                for transform in self.transforms[i]:
                    zrow = transform[2,:3]
                    z = (xyz[i] @ zrow + transform[2,3])[self.selected[i]]
                    assert zrow[2] > 0
                    needed = max(needed, float((.01 - z.min()) / zrow[2]))
                self.tr[i,2] += needed
            assert self.objective(self.forward())[1].all()


def retry():
    torch.set_num_threads(1)
    sys.addaudithook(guard)
    cfg = read(OUT/'protocol.json')
    rows = read(OUT/'prepared.json')['items']
    model, camera = prev.ref.common.setup_model()
    p = ShoulderProblem(rows, cfg, model, camera)
    with torch.no_grad():
        ok = p.objective(p.forward())[1].tolist()
    keys = {r['pair'] for r, good in zip(rows, ok) if not good}
    selected = [r for r in rows if r['pair'] in keys]
    if not selected:
        return
    RETRY.mkdir(exist_ok=True)
    write(RETRY/'protocol.json', cfg)
    write(RETRY/'prepared.json', dict(items=selected))
    write(RUN/'evidence/retry.json', dict(initially_infeasible=[[r['pair'],r['mode']] for r,g in zip(rows,ok) if not g],
          initial_floor_m=.01, prepared_sha256=sha(RETRY/'prepared.json'), use='only if primary fit has no feasible checkpoint'))
    v3.base.fit.RUN = v3.base.fit.OUT = RETRY
    v3.base.fit.Problem = PositiveStart
    sys.argv = [__file__, '--threads', '1']
    v3.base.fit.main()


if __name__ == '__main__':
    retry()
