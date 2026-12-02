import sys
from paths_local import OUT, ROOT, RUN

REFERENCE = ROOT/'runss/2026-12-02_video004_new_arms'
sys.path.insert(1,str(REFERENCE))

def main():
    stage = sys.argv[1]
    if stage=='detect':
        import detect
        detect.RUN,detect.OUT=RUN,OUT
        detect.main()
    elif stage in ('prepare','fit','select','seed','hands'):
        import body_job
        body_job.main(stage)
    else:
        from finish import run
        run(stage)

if __name__=='__main__':
    main()
