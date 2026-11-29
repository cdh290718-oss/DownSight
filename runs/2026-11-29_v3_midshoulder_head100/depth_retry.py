"""Test a positive-depth initial translation if the ordinary solve finds no checkpoint."""
import sys

import torch

from midshoulder import OUT, RUN, checked_folder, prev, read, select, sha, write

RETRY = OUT/'positive_start'


class PositiveStart(prev.base.trial.TorsoOnly):
    def __init__(self, rows, cfg, model, camera):
        super().__init__(rows, cfg, model, camera)
        with torch.no_grad():
            xyz = self.forward()[0][:, self.native_ids]
            for i, point_set in enumerate(xyz):
                transforms = self.transforms[i, :, 2]
                assert (transforms[:, 2] > 0).all()
                depths = (transforms[:, :3] @ point_set[self.selected[i]].T) + transforms[:, 3, None]
                offset = ((.01-depths.min(dim=1).values)/transforms[:, 2]).max()
                self.tr[i, 2] += offset.clamp_min(0.)
            assert self.objective(self.forward())[1].all()


def main():
    torch.set_num_threads(1)
    shard = checked_folder(1)
    rows = [r for r in read(shard/'prepared.json')['items'] if r['pair']=='pair010']
    assert len(rows) == 4
    RETRY.mkdir(exist_ok=True)
    cfg = read(shard/'protocol.json')
    write(RETRY/'prepared.json', dict(items=rows))
    write(RETRY/'protocol.json', cfg)
    fit = prev.base.fit
    fit.RUN = fit.OUT = RETRY
    fit.Problem = PositiveStart
    sys.argv = [__file__, '--threads', '1']
    fit.main()
    select(RETRY)
    write(RUN/'evidence/retry.json', dict(pair='pair010', initial_minimum_depth_m=.01, rows=4,
          prepared_sha256=sha(RETRY/'prepared.json'), protocol_sha256=sha(RETRY/'protocol.json'),
          selection_sha256=sha(RETRY/'selection.json'), exit_status=0))


if __name__ == '__main__':
    main()
