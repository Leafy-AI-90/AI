"""Predeclared frame veto. Predictions use only neural maps and decoded pixels."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'12_Augmentation'/'Benchmark'))
from decision import filtered,policy,np,alert
from scipy.ndimage import binary_dilation

modes=['raw','filtered','verify','context','two_cue']
def verification(new,old,context,im,side):
    assert side in (128,512)
    base=filtered(old,context,im,side)[0]
    base128=base if side==128 else filtered(old,context,im,128)[0]
    result={'raw':policy.project(new,side)>=.90,'filtered':filtered(new,context,im,side)[0]}
    student=policy.project(new,128)
    absent=base128.any() and not alert(student>=.90)
    roi=binary_dilation(base128,np.ones((3,3),bool),iterations=2)
    weak_context=policy.project(context,128)[roi].max(initial=0)<.85
    weak_local=student[roi].max(initial=0)<.90
    for mode,gate in [('verify',weak_context and weak_local),('context',weak_context),('two_cue',weak_local)]:
        result[mode]=np.zeros_like(base) if absent and gate else base
    return result

