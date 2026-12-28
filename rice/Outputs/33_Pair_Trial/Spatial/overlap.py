"""Known-pixel overlap within historical review supports at original resolution."""
from native import *


def main():
    model,lock=load()
    roles,_=targets()
    fit={r['id'] for r in read(W/'pixels.csv')}
    decisions=read(D/'Decisions/regions.csv')
    old={r['region_id']:r for r in decisions if r['decision']=='approve_fp'}
    records=defaultdict(list)
    for r in decisions:
        records[r['image_id']].append((r['region_id'],O/'22_FP_Review'/r['mask']))
    for r in read(D/'Blast_Check/regions.csv'):
        records[r['image_id']].append((r['region_id'],D/'Blast_Check'/r['mask']))
    assert len(records)==123 and sum(map(len,records.values()))==213
    rows=[]
    (W/'Refined').mkdir(exist_ok=True)
    for uid,keys in records.items():
        rgb=image(uid)
        dims=rgb.shape[:2]
        truth=label(uid,dims)
        base=np.zeros(dims,bool)
        for rid,path in keys:
            with Image.open(path) as im:
                mask=np.asarray(im.convert('L').resize(dims[::-1],Image.Resampling.NEAREST))>0
            assert not (base&mask).any()
            base |= mask
            if rid in old:
                assert sha(path)==old[rid]['mask_sha256']
                # Leave any held/unsure footprints unknown, even on adjacent prior negatives.
                assert not ((truth==1)&mask).any()
                if uid not in PHOTOS:
                    truth[mask]=0
        idx=np.flatnonzero(base)
        kept=np.zeros_like(base)
        for start in range(0,len(idx),20000):
            sel=idx[start:start+20000]
            kept.flat[sel]=predict(model,samples(rgb,sel))>=lock['pixel_cutoff']
        dest=W/'Refined'/f'{uid}.png'
        with dest.open('xb') as f:
            Image.fromarray(kept.astype('uint8')*255).save(f,format='PNG')
        role=roles[uid]['role']
        group='fit' if uid in fit else 'audit' if role=='audit' else 'blast' if role=='blast' else 'other'
        rows.append(dict(id=uid,role=group,old_role=role,positive=int((truth==1).sum()),negative=int((truth==0).sum()),
            prior_positive=int((base&(truth==1)).sum()),retained_positive=int((kept&(truth==1)).sum()),
            prior_negative=int((base&(truth==0)).sum()),retained_negative=int((kept&(truth==0)).sum()),
            prior_unknown=int((base&(truth==255)).sum()),retained_unknown=int((kept&(truth==255)).sum()),
            mask_sha256=sha(dest)))
    write(W/'overlap.csv',rows)
    summary=[]
    for group in ('fit','audit','blast','other'):
        group_rows=[r for r in rows if r['role']==group]
        totals={key:sum(r[key] for r in group_rows) for key in list(rows[0])[3:-1]}
        assert totals['prior_positive']>=totals['retained_positive']
        out=dict(role=group,photos=len(group_rows),**totals,
            lost_positive_pixels=totals['prior_positive']-totals['retained_positive'],
            removed_negative_pixels=totals['prior_negative']-totals['retained_negative'],
            lost_all_positive_overlap='|'.join(r['id'] for r in group_rows if r['prior_positive'] and not r['retained_positive']))
        summary.append(out)
        print(out)
    write(W/'overlap_summary.csv',summary)


if __name__=='__main__':
    main()

