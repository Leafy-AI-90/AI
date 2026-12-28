"""Predictions from RGB and neural map evidence only. No labels or identifiers."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'12_Augmentation'/'Benchmark'))
from decision import filtered,policy,np,alert,chroma
from scipy.ndimage import binary_dilation
modes=['raw','filtered','suppress','recover','dual']
conn=np.ones((3,3),bool)

def extra_components(base,student,teacher,side):
    """Keep isolated small additions supported by the teacher on the same grid."""
    ids,area=policy.regions(student)
    peak=policy.max_per(ids,teacher,len(area))
    margin=binary_dilation(base,conn,iterations=side//128)
    eligible=(area>=(8 if side==512 else 1))&(area<32*(side//128)**2)&(peak>=.70)
    eligible[ids[margin]]=False
    eligible[0]=False
    return eligible[ids]

def verification(new,old,context,im,side):
    assert side in (128,512)
    base=filtered(old,context,im,side)[0]
    base128=base if side==128 else filtered(old,context,im,128)[0]
    student=filtered(new,context,im,side)[0]
    student128=policy.project(new,128)
    veto=False
    if base128.any() and not alert(student128>=.90):
        hood=binary_dilation(base128,conn,iterations=2)
        if student128[hood].max()<.90:
            v=chroma.vetoes(old,context,im)
            veto=bool(policy.project(context,128)[hood].max()<.85 or v['rim_or_green'] or v['rim_streak'])
    recover=base
    if alert(base128):
        recover=base|extra_components(base,student,policy.project(old,side),side)
    return dict(raw=policy.project(new,side)>=.90,filtered=student,
                suppress=np.zeros_like(base) if veto else base,recover=recover,
                dual=np.zeros_like(base) if veto else recover)

