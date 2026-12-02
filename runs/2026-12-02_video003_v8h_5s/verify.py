"""Cross-check frame receipts, solver status, coverage, and elapsed wall time."""
import json
import subprocess
from pathlib import Path
from statistics import median
from paths_local import ROOT, SESSION, SOURCE, WORK, read, write, sha

def main():
    receipts = read(SOURCE/'evidence/frames.json')
    frames = read(WORK/'all/evidence/frames.json')
    encoded = read(SOURCE/'evidence/encoded.json')
    assert len(receipts)==len(frames)==encoded['frames']
    assert sha(ROOT/encoded['file'])==encoded['sha256']
    feasible,converged,wall,clearance = [],[],{},[]
    for batch in sorted(WORK.glob('b[0-9]*')):
        diag = read(batch/'fit/0/diagnostic_20000.json')
        feasible.extend(diag['selected_feasible'])
        converged.extend(diag['convergence_pass'])
        for job in ('prepare','fit','select','seed','early','measure','hands','finish'):
            ran = read(batch/(job+'.done.json'))
            assert ran['exit_status']==0
            wall.setdefault(job,[]).append(ran['elapsed_s'])
    for i,(row,receipt) in enumerate(zip(frames,receipts)):
        assert receipt['left']==row['views']['left']['index_zero_based']==i
        assert row['views']['right']['index_zero_based']==receipt['right']
        panel = WORK/f'b{i//20*20:04d}'/'panels'/(row['pair']+'.json')
        actual = read(panel)
        assert actual['choice']==receipt['chosen'] and actual['matched_hands']==receipt['matched_hands']
        clearance.append(abs(actual['floor_clearance_mm']))
        assert clearance[-1] < 1e-8
    assert len(feasible)==len(receipts) and all(feasible)
    first_image=(WORK/'all/images/v003_f0000_left.png').stat().st_mtime
    # The preview measurement starts at the first extracted left image.
    end=(SOURCE/'evidence/encoded.json').stat().st_mtime
    seconds=end-first_image
    total=read(SOURCE/'evidence/sequence.json')['streams'][0]['decoded']
    ffprobe=Path(read(ROOT/'outputs/initialization_ablation_20261109/model_paths.json')['body_python']).with_name('ffprobe')
    left=next((SESSION/'videos/left_lower').glob('*_003.mp4'))
    full=json.loads(subprocess.check_output([str(ffprobe),'-v','error','-select_streams','v:0',
                    '-show_entries','stream=duration,start_time,nb_frames','-of','json',str(left)]))['streams'][0]
    assert int(full['nb_frames'])==total
    write(SOURCE/'evidence/execution.json',dict(baseline='6ce841e16acf42cfb930ef17f7da773968a7fe0e',
          commands=['bash <RUN>/job.sh frames','bash <RUN>/job.sh detect','python -Bu <RUN>/sequence.py',
                    'python -B <RUN>/verify.py'],worktree_dirty=True,video_sha256=encoded['sha256'],
          feasible=sum(feasible),strict_convergence=sum(converged),max_abs_clearance_mm=max(clearance),
          elapsed_s=seconds,elapsed_scope='first extracted left PNG to verified encode receipt',
          full_left_stream=full,estimated_full_min=seconds/60*total/len(receipts),
          stage_median_batch_s={k:median(v) for k,v in wall.items()},batch_seconds=wall,exit_status=0))
    print('Verified',len(frames),'complete frame receipts')

if __name__=='__main__':
    main()
