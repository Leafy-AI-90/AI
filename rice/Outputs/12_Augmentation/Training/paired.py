"""Additional paired healthy-effect test. Import with Training and Benchmark on the module path."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'Benchmark'))
from decision import np,policy,filtered
from scipy.ndimage import binary_dilation
def veto(d,e,old,context,im):
    active=filtered(old,context,im,128)[0]
    if not active.any():return False
    vicinity=binary_dilation(active,np.ones((3,3)),iterations=2)
    before=policy.project(d,128)[vicinity]
    after=policy.project(e,128)[vicinity]
    return bool(before.max()>=.90 and after.max()<.50)
def paired_mask(d,e,old,context,im,side):
    base=filtered(old,context,im,side)[0]
    if veto(d,e,old,context,im):return np.zeros_like(base)
    return base

