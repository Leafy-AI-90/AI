"""Single post-study hypothesis about unsupported frame activity."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'Benchmark'))
from decision import np,policy,filtered,alert
from scipy.ndimage import binary_dilation
def reject(b,c,d,e,old,context,im):
    original=filtered(old,context,im,128)[0]
    if not original.any() or alert(policy.project(e,128)>=.90):return False
    hood=binary_dilation(original,np.ones((3,3)),iterations=2)
    strong=any(policy.project(fine,128)[hood].max()>=.99 for fine in (b,c,d))
    supported=policy.project(context,128)[hood].max()>=.85
    return bool(not strong and not supported)
def fusion_mask(b,c,d,e,old,context,im,side):
    base=filtered(old,context,im,side)[0]
    return np.zeros_like(base) if reject(b,c,d,e,old,context,im) else base

