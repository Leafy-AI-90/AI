"""Exploratory additive segmentation on already-flagged photos only. No feedback to alerts."""
from dense import *
from collections import defaultdict
E=R/'Overlay'
E.mkdir(exist_ok=True)
def load_overlay():
    meta=json.loads((R/'evaluation_lock.json').read_text())
    assert meta['model']=='stage4' and sha((R/'locked.json').read_bytes())==meta['paired']
    lock=json.loads((R/'locked.json').read_text())
    enc=backbone()
    models=[]
    for seed in SEEDS:
        key='stage4_'+str(seed)
        cfg=lock['weights'][key];p=R/(key+'.safetensors')
        check(p,cfg['sha256'])
        m=Branch(enc,True)
        m.load_state_dict(load_file(str(p)))
        models.append((m.eval(),cfg))
    return enc,models
def project_candidates(im,bundle):
    enc,models=bundle
    pts=denser(im)
    feats=features(enc,np.stack([views(im,x,y) for x,y in pts]))
    votes=[]
    for m,cfg in models:
        p,s=predict(m,feats)
        votes.append(((p>=cfg['threshold'])&(s>cfg['gate'])[:,None,None]).numpy())
    for (x,y),v in zip(pts,np.sum(votes,axis=0)>=2):
        if not v.any():continue
        mask=clean(v)
        q=project(mask,x,y,*im.size,512)
        if 0<q.sum()<512:yield {512:q,128:project(mask,x,y,*im.size,128)}
def merge(prior,candidates):
    out={n:p.copy() for n,p in prior.items()}
    margin={n:ndi.binary_dilation(p,CONN) for n,p in prior.items()}
    for c in candidates:
        for n in out:
            if not np.any(c[n]&margin[n]):out[n]|=c[n]
    return out
def overlay(im,bundle,prior,alert):
    return (merge(prior,project_candidates(im,bundle)) if alert else {n:p.copy() for n,p in prior.items()}),alert
def main():
    d=ds();rows=[r for r in d.rows if r['role'] in ('primary','challenge','external')]
    ids=[r['id'] for r in rows]
    base={};result={};all_masks={}
    for n in (128,512):
        with np.load(B/('Masks/extra_veto_'+str(n)+'.npz')) as a:
            assert list(a['ids'])==ids
            base[n]=a['pred'];result[n]=[];all_masks[n]=[]
    flags={r['id']:int(r['current']) for r in read(B/'benchmark_photos.csv')}
    expected={(r['id'],int(r['grid'])):r for r in read(D/'per_image.csv') if r['model']=='stage4' and r['verification']=='gated' and r['mode']=='plus'}
    # The dense trace records component area before testing overlap with Joint_veto.
    # A verified zero for every window implies an empty mask at both grids.
    trace=defaultdict(list)
    for q in read(D/'candidates.csv'):trace[q['id']].append(q)
    assert set(trace)==set(ids)
    bundle=load_overlay()
    detail=[];targets=[];extra=[];summary=[]
    for j,r in enumerate(rows):
        uid=r['id'];im,mark=d.pair(r)
        prior={n:base[n][j] for n in base}
        cached=trace[uid]
        assert denser(im)==[(int(a['x']),int(a['y'])) for a in cached]
        areas=[int(a['gated_stage4']) for a in cached if int(a['gated_stage4'])]
        replay=list(project_candidates(im,bundle)) if areas else []
        assert [int(c[512].sum()) for c in replay]==areas
        flag=flags[uid]
        dense=merge(prior,replay)
        candidate=merge(prior,replay if flag else [])
        for n in base:
            p=candidate[n];prev=prior[n]
            result[n].append(p);all_masks[n].append(dense[n])
            y=np.asarray(mark.resize((n,n),Image.Resampling.NEAREST))>127
            before,orig,_=calc(y,prev,n)
            after,parts,miss=calc(y,p,n)
            full=after if flag else calc(y,dense[n],n)[0]
            assert all(int(expected[uid,n][k])==v for k,v in full.items()),(uid,n,full)
            assert not np.any(prev&~p)
            additions=p&~prev
            assert not (ndi.binary_dilation(prev,CONN)&additions).any()
            meta=dict(grid=n,id=uid,label=r['label'])
            info=dict(**meta,alert=flag,equal_dense=int(np.array_equal(p,dense[n])),retained_pixels=int((prev&p).sum()),lost_pixels=int((prev&~p).sum()),added_pixels=int(additions.sum()),
                      unmatched_change=after['unmatched']-before['unmatched'],matched_change=after['matched']-before['matched'],
                      prior_unmatched=before['unmatched'],prior_matched=before['matched'],**after)
            detail.append(info)
            lab=ndi.label(p,CONN)[0]
            for e in miss:
                new=bool(np.any(additions&(lab==e['prediction'])))
                extra.append(dict(**meta,**e,added=int(new)))
            if r['label']=='Blast':
                for z,ref in zip(parts,orig,strict=True):
                    targets.append(dict(**meta,**z,previous=ref['matched'],change=z['matched']-ref['matched']))
        if j%8==7:log('overlay',j+1)
    for n in base:
        np.savez_compressed(E/f'masks_{n}.npz',ids=ids,prior=base[n],positive_only=result[n],all_photos=all_masks[n])
        block=[a for a in detail if a['grid']==n and a['label']=='Blast']
        changes=[a for a in targets if a['grid']==n]
        q={k:sum(a[k] for a in block) for k in after}
        q.update(gains=sum(t['change']==1 for t in changes),losses=sum(t['change']==-1 for t in changes),
                 larger_losses=sum(t['change']==-1 and not t['small'] for t in changes),
                 equal_dense_all48=sum(a['equal_dense'] for a in detail if a['grid']==n),
                 retained_pixels=sum(a['retained_pixels'] for a in block),lost_pixels=sum(a['lost_pixels'] for a in block),
                 added_pixels=sum(a['added_pixels'] for a in block),unmatched_per_photo=q['unmatched']/len(block),iou=q['tp']/(q['tp']+q['fp']+q['fn']))
        summary.append(dict(grid=n,photos=len(block),**q))
        log(n,q)
    save(E/'benchmark.csv',summary);save(E/'targets.csv',targets);save(E/'per_image.csv',detail);save(E/'unmatched.csv',extra)
    save(E/'target_changes.csv',[q for q in targets if q['change']])
    screen=[dict(id=r['id'],label=r['label'],current=int(r['current']),after=int(r['current'])) for r in read(B/'screen_photos.csv')]
    assert len(screen)==894 and sum(r['after'] for r in screen if r['label']=='Healthy')==108 and sum(r['after'] for r in screen if r['label']=='Blast')==451
    save(E/'screen_by_rule.csv',screen)
if __name__=='__main__':main()

