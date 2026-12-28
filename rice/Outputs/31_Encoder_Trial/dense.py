"""Post-lock coverage diagnostic. All scores on prior masks are retrospective."""
from evaluate import *
from trial import proposals as primary_proposals
D=R/'Dense'
D.mkdir(exist_ok=True)
torch.set_num_threads(1)
CAP=64
def denser(im):
    # Rank local red-green / darkness excursions inside a green neighbourhood.
    w,h=im.size
    s=min(1,512/max(w,h))
    a=np.asarray(im.resize((round(w*s),round(h*s)),Image.Resampling.BILINEAR),dtype=np.float32)
    r,g,b=a.transpose(2,0,1)
    signal=r-1.65*g+.10*b
    broad=ndi.uniform_filter(signal,19)
    near=ndi.uniform_filter(signal,3)
    green=ndi.uniform_filter(((g>r+3)&(g>b+5)).astype(np.float32),25)
    score=(near-broad)*np.sqrt(green.clip(.015,1))
    valid=(score==ndi.maximum_filter(score,11))&(score>2)
    y,x=np.nonzero(valid)
    order=np.argsort(-score[y,x],kind='stable')[:CAP]
    return [(int((x[i]+.5)/s),int((y[i]+.5)/s)) for i in order] or [(w//2,h//2)]

def diagnostic_setup():
    enc=backbone()
    lock=json.loads((R/'evaluation_lock.json').read_text())
    assert sha((R/'evaluate.py').read_bytes())==lock['scorer']
    models={}
    for folder,prefix,key,cls in [(R,'','paired',Branch),(R/'Whole','whole_','whole',WholeBranch)]:
        assert sha((folder/'locked.json').read_bytes())==lock[key]
        for tag,row in json.loads((folder/'locked.json').read_text())['weights'].items():
            p=folder/(tag+'.safetensors')
            check(p,row['sha256'])
            m=cls(enc,tag.startswith('stage4'))
            missing,extra=m.load_state_dict(load_file(str(p)),strict=m.live)
            assert all(k.startswith('stage.') for k in missing) and not extra
            models[prefix+tag]=(m.eval(),row)
    meta=dict(primary=sha((R/'evaluation_lock.json').read_bytes()),scorer=sha(Path(__file__).read_bytes()),cap=CAP,chosen=lock['model'])
    (D/'diagnostic_lock.json').write_text(json.dumps(meta,indent=2))
    return enc,models,lock['model']
def stack_masks(enc,models,im,uid):
    pts=denser(im)
    assert pts[:8]==primary_proposals(im)
    thumbs=np.asarray(im.resize((64,64),Image.Resampling.BILINEAR))
    a=np.stack([views(im,x,y) for x,y in pts])
    f=features(enc,a)
    with torch.no_grad():
        z=torch.tensor(thumbs.copy()).permute(2,0,1)[None].float()/255
        z=(z-z.new_tensor([.485,.456,.406])[None,:,None,None])/z.new_tensor([.229,.224,.225])[None,:,None,None]
        wc,wd=enc(z,output_hidden_states=True).hidden_states[2:]
        allf=(*f[:2],torch.cat((f[2],wc.expand(len(pts),-1,-1,-1)[:,None]),1),torch.cat((f[3],wd.expand(len(pts),-1,-1,-1)[:,None]),1))
    raw={};accepted={};scores={}
    for tag,(m,config) in models.items():
        mask,s=predict(m,allf if tag.startswith('whole_') else f)
        raw[tag]=(mask>=config['threshold']).numpy()
        accepted[tag]=raw[tag]&(s>config['gate']).numpy()[:,None,None]
        scores[tag]=s.numpy()
    for arm in ARMS:
        for variants in [raw,accepted]:
            variants[arm]=sum(variants[arm+'_'+str(seed)].astype(np.uint8) for seed in SEEDS)>=2
    return pts,raw,accepted,scores
def add(p,x,y,base,grids):
    mask=clean(p)
    if not mask.any():return 0
    w,h=base['dims']
    fine=project(mask,x,y,w,h,512)
    area=int(fine.sum())
    if not 0<area<512:return 0
    for n,q in ((512,fine),(128,project(mask,x,y,w,h,128))):
        grids[n]['alone']|=q
        if not np.any(q&base[n]['margin']):grids[n]['plus']|=q
    return area
def run():
    enc,models,chosen=diagnostic_setup()
    d=ds();rows=[r for r in d.rows if r['role'] in ('primary','challenge','external')]
    ids=[r['id'] for r in rows]
    old={}
    for n in (128,512):
        with np.load(B/('Masks/extra_veto_'+str(n)+'.npz')) as a:
            assert list(a['ids'])==ids
            old[n]=a['pred']
    assert len(rows)==48
    log('setup',chosen,CAP)
    points=[];targets=[];detail=[];coverage=[];extra=[]
    for j,r in enumerate(rows):
        uid=r['id'];im,mark=d.pair(r)
        pts,raw,accepted,scores=stack_masks(enc,models,im,uid)
        base={'dims':im.size}
        for n in old:
            y=np.asarray(mark.resize((n,n),Image.Resampling.NEAREST))>127
            truth=old[n][j]
            base[n]=dict(mask=truth,y=y,margin=ndi.binary_dilation(truth,CONN),refs=calc(y,truth,n)[1])
        rr=[dict(id=uid,rank=i+1,x=x,y=y,width=im.width,height=im.height,**{k+'_score':float(v[i]) for k,v in scores.items()}) for i,(x,y) in enumerate(pts)]
        for gate,votes in [('ungated',raw),('gated',accepted)]:
            for tag,v in votes.items():
                grids={n:dict(alone=np.zeros_like(old[n][j]),plus=old[n][j].copy()) for n in old}
                key=gate+'_'+tag
                for i,(x,y) in enumerate(pts):
                    rr[i][key]=add(v[i],x,y,base,grids) if v[i].any() else 0
                for n in old:
                    for mode,p in grids[n].items():
                        rec,refs,miss=calc(base[n]['y'],p,n)
                        meta=dict(model=tag,verification=gate,mode=mode,grid=n,id=uid,label=r['label'])
                        detail.append(dict(**meta,**rec))
                        if r['label']!='Blast':continue
                        extra.extend(dict(**meta,**item) for item in miss)
                        for ref,item in zip(base[n]['refs'],refs,strict=True):
                            targets.append(dict(**meta,**item,previous=ref['matched'],change=item['matched']-ref['matched']))
        points.extend(rr)
        if r['label']=='Blast':
            lab,n=ndi.label(base[512]['y'],CONN)
            for i,q in enumerate(base[512]['refs']):
                if not q['small']:continue
                yy,xx=np.where(lab==i+1)
                xv=((xx+.5)*im.width/512).astype(int);yv=((yy+.5)*im.height/512).astype(int)
                hits=[];core=[];verified=[];out=[]
                for a in rr:
                    x=xv-a['x'];y=yv-a['y']
                    if not ((x>=-32)&(x<32)&(y>=-32)&(y<32)).any():continue
                    hits.append(a['rank'])
                    if ((x>=-12)&(x<12)&(y>=-12)&(y<12)).any():core.append(a['rank'])
                    if sum(a[k+'_score']>cfg['gate'] for k,(_,cfg) in models.items() if k.startswith(chosen+'_'))>=2:verified.append(a['rank'])
                    if a['gated_'+chosen]>0:out.append(a['rank'])
                coverage.append(dict(id=uid,region=i+1,tiny=q['tiny'],joint=q['matched'],**{k:(v[0] if v else 0) for k,v in zip(('touch','core','verified','output'),(hits,core,verified,out))}))
        if j%4==3:log('scored',j+1)
    save(D/'candidates.csv',points);save(D/'coverage.csv',coverage)
    save(D/'targets.csv',targets);save(D/'per_image.csv',detail);save(D/'unmatched.csv',extra)
    summary=[]
    for tag in (*models,*ARMS):
        for gate in ('ungated','gated'):
            for n in old:
                for mode in ('alone','plus'):
                    def selected(r):return r['model']==tag and r['verification']==gate and r['grid']==n and r['mode']==mode and r['label']=='Blast'
                    group=[r for r in detail if selected(r)]
                    changes=[t for t in targets if selected(t)]
                    q={k:sum(r[k] for r in group) for k in rec}
                    q.update(gains=sum(t['change']==1 for t in changes),losses=sum(t['change']==-1 for t in changes),
                             larger_losses=sum(t['change']==-1 and not t['small'] for t in changes),
                             tiny_gains=sum(t['change']==1 and t['tiny'] for t in changes),
                             tiny_losses=sum(t['change']==-1 and t['tiny'] for t in changes),
                             small_gains=sum(t['change']==1 and t['small'] for t in changes),
                             small_losses=sum(t['change']==-1 and t['small'] for t in changes),
                             unmatched_per_photo=q['unmatched']/len(group),iou=q['tp']/(q['tp']+q['fp']+q['fn']))
                    summary.append(dict(model=tag,verification=gate,mode=mode,grid=n,photos=len(group),**q))
                    if tag==chosen:log(tag,gate,n,mode,q['small'],q['tiny'],q['unmatched'],q['splits'])
    save(D/'benchmark.csv',summary)
    for n in (8,16,32,64):
        for name,sub in [('small',coverage),('tiny',[r for r in coverage if r['tiny']])]:
            log(n,name,len(sub),*[sum(0<r[k]<=n for r in sub) for k in ('touch','core','verified','output')])
if __name__=='__main__':run()

