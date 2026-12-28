"""Post-lock, development-only dense verification sweep. No benchmark labels used for calibration."""
from dense import *
def dev():
    enc,models,chosen=diagnostic_setup()
    assert chosen=='stage4'
    # Preselected arm only. Discard the full-view and frozen controls here.
    models={k:v for k,v in models.items() if k.startswith(chosen+'_')}
    rows=[];n=0
    for r,im,mark,known in roster():
        if r['role']!='dev':continue
        pts=denser(im)
        f=features(enc,np.stack([views(im,x,y) for x,y in pts]))
        masks=[];scores=[];thresholds=[]
        for model,cfg in models.values():
            m,s=predict(model,f)
            masks.append((m>=cfg['threshold']).numpy());scores.append(s.numpy());thresholds.append(cfg['gate'])
        masks=np.stack(masks);scores=np.stack(scores)
        pos=r['kind']=='Blast'
        y=np.asarray(mark.resize((512,512),Image.Resampling.NEAREST))>127 if pos else np.zeros((512,512),bool)
        cache={}
        for rule in ['top8','as_locked',0.,.5,.9,.99,.999,.9999,.99999,.999999,1.]:
            t=np.array(thresholds)[:,None] if isinstance(rule,str) else rule
            votes=masks&(scores>t)[:,:,None,None]
            flags=votes[0].astype(np.uint8)+2*votes[1]+4*votes[2]
            out=np.zeros_like(y)
            for i,(x,y0) in enumerate(pts[:8] if rule=='top8' else pts):
                token=(i,tuple((scores[:,i]>(np.array(thresholds) if isinstance(rule,str) else rule)).tolist()))
                if token not in cache:
                    u=flags[i]
                    pred=(u==3)|(u>=5)
                    if pred.any():
                        p=project(clean(pred),x,y0,im.width,im.height,512)
                        cache[token]=np.flatnonzero(p) if 0<p.sum()<512 else []
                    else:cache[token]=[]
                if len(cache[token]):out.ravel()[cache[token]]=True
            if pos:rec=calc(y,out,512)[0]
            else:rec=dict(matched=0,small=0,tiny=0,unmatched=0,splits=0)
            rows.append(dict(id=r['id'],kind=r['kind'],rule=str(rule),alert=int(out.any()),matched=rec['matched'],small=rec['small'],tiny=rec['tiny'],unmatched=rec['unmatched'],splits=rec['splits']))
        n+=1
        if n%10==0:log('dev',n)
    assert n==68
    save(D/'dev_per_photo.csv',rows)
    summary=[]
    for rule in dict.fromkeys(r['rule'] for r in rows):
        block=[r for r in rows if r['rule']==rule]
        b=[r for r in block if r['kind']=='Blast']
        q=dict(rule=rule,negative_alerts=sum(r['alert'] for r in block if r['kind']!='Blast'),blast_alerts=sum(r['alert'] for r in b),
               **{k:sum(r[k] for r in b) for k in ['matched','small','tiny','unmatched','splits']})
        summary.append(q);log(q)
    save(D/'dev.csv',summary)
    base=summary[0]
    eligible=[r for r in summary[1:] if r['negative_alerts']==0 and r['unmatched']<=base['unmatched'] and r['small']>=base['small'] and r['tiny']>=base['tiny'] and r['small']+r['tiny']>base['small']+base['tiny']]
    best=max(eligible,key=lambda r:(r['tiny'],r['small'],-r['unmatched'])) if eligible else None
    (D/'dev_selected.json').write_text(json.dumps(dict(code=sha(Path(__file__).read_bytes()),base=base,chosen=best),indent=2))
if __name__=='__main__':dev()

