"""Post-lock diagnostics. Does not change the inference rule or decision."""
import csv
from pathlib import Path
from PIL import Image
import numpy as np
from scipy import ndimage as nd
import leaf
from dev import HERE, UP, photos
from tiles import candidate, a_model


@candidate.torch.inference_mode()
def compare(im, a, row, result):
    rgb=np.asarray(im.convert('RGB').resize((512,512),Image.Resampling.BICUBIC))
    r,g,b=rgb.astype(np.int16).transpose(2,0,1)
    paper=(rgb.min(2)>155)&(np.ptp(rgb,axis=2)<60)
    green=(g-r>=4)&(g-b>=18)&~paper
    mask=np.zeros_like(paper)
    for k in range(4):
        cut=leaf.boundary(np.rot90(paper,k))
        if cut is not None:mask |= np.rot90(cut,-k)
    if not mask.any():return
    # Also measure rejected cuts, to show what the guards protected.
    donors=nd.minimum_filter(paper&~mask,5)
    if not donors.any():return
    ij=nd.distance_transform_edt(~donors,return_distances=False,return_indices=True)
    alt=rgb.copy()
    alt[mask]=rgb[ij[0][mask],ij[1][mask]]
    changed=np.any(alt!=rgb,axis=2)
    if result['eligible']=='True':
        assert np.array_equal(alt,leaf.geometry(rgb,a)[0])
    target=np.load(UP/'Training/cache'/f"{int(row['index']):03d}.npz")['target']
    e,h=a_model()[:2]
    def prob(q):
        return candidate.forward(e,h,candidate.inp(Image.fromarray(q),512)[None])[0,0].numpy()
    orig=prob(rgb)
    counter=prob(alt)
    support=changed&(a>=.90)
    return dict(index=row['index'],role=row['role'],kind=row['kind'],eligible=result['eligible'],
                veto=result['veto'],reason=result['reason'],changed=int(changed.sum()),
                changed_green=int(green[changed].sum()),changed_marked=int(target[changed].sum()),
                changed_core=int(support.sum()),max_replay_error=float(np.max(np.abs(a-orig))),
                raw_alert_before=bool(candidate.alert(candidate.policy.project(orig,128)>=.90)),
                raw_alert_after=bool(candidate.alert(candidate.policy.project(counter,128)>=.90)),
                peak_before=float(orig[support].max()) if support.any() else '',
                peak_after=float(counter[support].max()) if support.any() else '',
                core_before=int((orig>=.90).sum()),core_after=int((counter>=.90).sum()))


if __name__=='__main__':
    with (HERE/'audit.csv').open() as f:prior={r['index']:r for r in csv.DictReader(f)}
    records=[]
    for row,im,a,c in photos():
        if row['index'] not in prior:continue
        effect=compare(im,a,row,prior[row['index']])
        if effect:records.append(effect)
    with (HERE/'interventions.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=records[0])
        w.writeheader()
        w.writerows(records)
    print(len(records))

