from pathlib import Path
import runpy,sys
HERE=Path(__file__).resolve().parent
BASE=HERE.parent/'robust_code'
sys.path.insert(0,str(BASE))
evaluate=runpy.run_path(str(BASE/'pilot.py'))['evaluate']
if __name__=='__main__':
    evaluate.__globals__['HERE']=HERE
    for i in [5,19]:
        evaluate(i)
