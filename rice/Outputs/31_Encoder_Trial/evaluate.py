"""Prospective additive test of fixed dev-selected checkpoints. Use after trial.py."""
from trial import *
from scipy.optimize import linear_sum_assignment
from collections import Counter
CONN=np.ones((3,3),bool)
ARMS=('frozen','stage4','whole_frozen','whole_stage4')
class WholeBranch(Branch):
    def __init__(self,enc,live):
        super().__init__(enc,live)
        self.verify=nn.Sequential(nn.LayerNorm(768),nn.Linear(768,48),nn.SiLU(),nn.Linear(48,1))
        self.film=nn.Sequential(nn.LayerNorm(768),nn.Linear(768,32))
    def latent(self,c):
        patch,blocks,norm=self.stage
        v,h,w=patch(c.flatten(0,1))
        for b in blocks:v=b(v,h,w,False)[0]
        return norm(v).transpose(1,2).reshape(-1,3,256,h,w)
def setup():
    meta=json.loads((R/'locked.json').read_text())
    enc=backbone()
    assert meta['trainer_sha']==sha((R/'trial.py').read_bytes())
    models={}
    for tag,row in meta['weights'].items():
        p=R/(tag+'.safetensors')
        check(p,row['sha256'])
        m=Branch(enc,tag.startswith('stage4'))
        missing,extra=m.load_state_dict(load_file(str(p)),strict=m.live)
        assert all(k.startswith('stage.') for k in missing) and not extra
        models[tag]=(m.eval(),row)
    full=json.loads((R/'Whole/locked.json').read_text())
    assert full['trainer_sha']==sha((R/'whole.py').read_bytes()) and full['crops_sha']==meta['crops_sha']
    for tag,row in full['weights'].items():
        p=R/'Whole'/(tag+'.safetensors')
        check(p,row['sha256'])
        m=WholeBranch(enc,tag.startswith('stage4'))
        missing,extra=m.load_state_dict(load_file(str(p)),strict=m.live)
        assert all(k.startswith('stage.') for k in missing) and not extra
        models['whole_'+tag]=(m.eval(),row)
    chosen=max(ARMS,key=lambda k:sum(models[k+'_'+str(seed)][1]['objective'] for seed in SEEDS))
    pre=dict(model=chosen,paired=sha((R/'locked.json').read_bytes()),whole=sha((R/'Whole/locked.json').read_bytes()),scorer=sha(Path(__file__).read_bytes()))
    (R/'evaluation_lock.json').write_text(json.dumps(pre,indent=2))
    return enc,models,chosen
def clean(p):
    # Keep central connected component only. No minimum on the 128 grid.
    lab,n=ndi.label(p,CONN)
    ar=np.bincount(lab.ravel(),minlength=n+1)
    core=np.bincount(lab[20:44,20:44].ravel(),minlength=n+1)
    core[0]=0
    k=np.argmax(core)
    if core[k]<2 or ar[k]<4:return np.zeros_like(p)
    return lab==k
def project(p,x,y,w,h,n):
    # Evaluate nearest native pixel for each grid centre, respecting clipped windows.
    ix=((np.arange(n)+.5)*w/n).astype(int)-x+32
    iy=((np.arange(n)+.5)*h/n).astype(int)-y+32
    grid=np.zeros((n,n),bool)
    okx=(ix>=0)&(ix<64);oky=(iy>=0)&(iy<64)
    grid[np.ix_(oky,okx)]=p[np.ix_(iy[oky],ix[okx])]
    return grid
def details(enc,models,batch):
    records=[];a=[]
    wide=[];index=[]
    for j,(uid,im) in enumerate(batch):
        wide.append(np.asarray(im.resize((64,64),Image.Resampling.BILINEAR)))
        for x,y in proposals(im):
            index.append(j);records.append((uid,im.width,im.height,x,y));a.append(views(im,x,y))
    f=features(enc,np.stack(a))
    with torch.no_grad():
        z=torch.tensor(np.stack(wide)).permute(0,3,1,2).float()/255
        z=(z-z.new_tensor([.485,.456,.406])[None,:,None,None])/z.new_tensor([.229,.224,.225])[None,:,None,None]
        wc,wd=enc(z,output_hidden_states=True).hidden_states[2:]
        allf=(*f[:2],torch.cat((f[2],wc[index,None]),1),torch.cat((f[3],wd[index,None]),1))
    votes={};scores={}
    for tag,(m,config) in models.items():
        mask,s=predict(m,allf if tag.startswith('whole_') else f)
        votes[tag]=((mask>=config['threshold'])&(s>config['gate'])[:,None,None]).numpy()
        scores[tag]=s.numpy()
    for arm in ARMS:
        votes[arm]=sum(votes[arm+'_'+str(seed)].astype(int) for seed in SEEDS)>=2
    for i,(uid,w,h,x,y) in enumerate(records):
        row=dict(id=uid,x=x,y=y,width=w,height=h)
        candidates={}
        for tag,v in votes.items():
            if tag in scores:row[tag+'_score']=float(scores[tag][i])
            if v[i].any():
                p=clean(v[i]);fine=project(p,x,y,w,h,512)
                if 0<fine.sum()<512:
                    candidates[tag]={512:fine,128:project(p,x,y,w,h,128)}
            row[tag+'_area512']=int(candidates[tag][512].sum()) if tag in candidates else 0
        yield row,candidates
def screen(enc,models,chosen):
    rows=read(O/'09_Reviewed/Benchmark/res512_screen.csv')
    old={q['id']:q for q in read(B/'screen_photos.csv')}
    checks={r['id']:r for r in read(OLD/'Benchmark/input_check.csv') if r['group']=='screen'}
    assert len(rows)==len(old)==len(checks)==894
    flags=[];points=[]
    hashes={r['sha'] for r in read(OLD/'Training/logs/roster.csv')}
    for i in range(0,len(rows),8):
        batch=[];found={}
        for r in rows[i:i+8]:
            uid=r['id'];data=(O/'02_Sources/JournalData'/r['path']).read_bytes()
            assert sha(data) not in hashes
            im=rgb(data)
            assert sha(im.tobytes())==checks[uid]['full_rgb_sha']
            found[uid]=set();batch.append((uid,im))
        for row,pred in details(enc,models,batch):
            points.append(row);found[row['id']].update(pred)
        for uid,found_tags in found.items():
            o=old[uid];current=int(o['current']);candidate=int(chosen in found_tags)
            flags.append(dict(id=uid,label=o['label'],current=current,candidate=candidate,added=candidate*(1-current),after=max(candidate,current),
                              **{tag:int(tag in found_tags) for tag in (*models,*ARMS)}))
        if len(flags)%80==0 or len(flags)==894:
            log('screen',len(flags))
            save('screen.csv',flags)
    save('screen.csv',flags);save('screen_candidates.csv',points)
    report=[]
    for tag in (*models,*ARMS):
        for label in ['Healthy','Blast']:
            pool=[r for r in flags if r['label']==label]
            prior=sum(r['current'] for r in pool)
            assert prior==(108 if label=='Healthy' else 451)
            add=[r['id'] for r in pool if r[tag] and not r['current']]
            report.append(dict(model=tag,label=label,n=len(pool),prior=prior,standalone=sum(r[tag] for r in pool),lost=0,added=len(add),after=prior+len(add),added_ids=' '.join(add)))
    save('screen_summary.csv',report);log('additions',[(r['model'],r['label'],r['added']) for r in report])
def calc(gt,p,n):
    a,k=ndi.label(gt,CONN);b,l=ndi.label(p,CONN)
    joint=np.bincount((a*(l+1)+b).ravel(),minlength=(k+1)*(l+1)).reshape(k+1,l+1)
    area=joint.sum(1)[1:];size=joint.sum(0)[1:];over=joint[1:,1:]
    iou=over/np.maximum(area[:,None]+size[None,:]-over,1)
    ix,iy=linear_sum_assignment(iou,maximize=True)
    pairs={int(i):int(j) for i,j in zip(ix,iy) if iou[i,j]>=.5}
    hits=set(pairs.values());touch=over>0
    flags=[]
    for i,g in enumerate(area):
        flags.append(dict(region=i+1,area=int(g),small=int(g<32*(n//128)**2),tiny=int(g<=4*(n//128)**2),matched=int(i in pairs),
                          prediction=pairs.get(i,-1)+1,covered=int(over[i].sum()),touches=int(touch[i].sum()),best_iou=float(iou[i].max(initial=0))))
    missed=[dict(prediction=i+1,area=int(size[i]),first_y=int(y.start),first_x=int(x.start),overlap=int(over[:,i].sum())) for i,(y,x) in enumerate(ndi.find_objects(b)) if i not in hits]
    rec=dict(truth=k,predicted=l,matched=len(pairs),unmatched=len(missed),splits=int((touch.sum(1)>1).sum()),merges=int((touch.sum(0)>1).sum()),
             small=sum(r['small']*r['matched'] for r in flags),tiny=sum(r['tiny']*r['matched'] for r in flags),
             tp=int((gt&p).sum()),fp=int((~gt&p).sum()),fn=int((gt&~p).sum()))
    return rec,flags,missed
def benchmark(enc,models):
    d=ds();rows=[r for r in d.rows if r['role'] in ('primary','challenge','external')]
    ids=[r['id'] for r in rows];assert len(ids)==48
    prior='Joint_veto'
    tags=(*models,*ARMS)
    maps={}
    for n in (128,512):
        with np.load(B/('Masks/extra_veto_'+str(n)+'.npz')) as a:
            assert list(a['ids'])==ids
            maps[n]={tag:a['pred'].copy() for tag in (prior,*tags)}
    points=[];gt={}
    for i in range(0,len(rows),8):
        batch=[]
        for r in rows[i:i+8]:
            im,mark=d.pair(r);uid=r['id'];batch.append((uid,im));gt[uid]=mark
        if i==0:
            from itertools import zip_longest
            def anonymous(b):
                for q,v in details(enc,models,b):
                    q.pop('id')
                    yield q,{k:sha(z[512].tobytes()+z[128].tobytes()) for k,z in v.items()}
            assert all(a==b for a,b in zip_longest(anonymous(batch),anonymous([('blind',im) for uid,im in batch])))
            log('ID invariance passed on first 8 photos')
        for point,pred in details(enc,models,batch):
            j=ids.index(point['id']);points.append(point)
            for tag,bands in pred.items():
                for n,p in bands.items():
                    if not (ndi.binary_dilation(maps[n][prior][j],CONN)&p).any():
                        maps[n][tag][j]|=p
    save('benchmark_candidates.csv',points)
    detail=[];targets=[];unmatched=[];summary=[]
    old={(int(r['grid']),r['id'],int(r['region'])):int(r['matched']) for r in read(B/'targets.csv') if r['model']=='extra_veto'}
    for n in (128,512):
        np.savez_compressed(R/f'masks_{n}.npz',ids=ids,**maps[n])
        for j,r in enumerate(rows):
            uid=r['id'];mask=np.asarray(gt[uid].resize((n,n),Image.Resampling.NEAREST))>127
            for tag,pm in maps[n].items():
                rec,flags,miss=calc(mask,pm[j],n)
                meta=dict(model=tag,grid=n,id=uid,label=r['label'])
                unmatched.extend(dict(**meta,**z) for z in miss)
                detail.append(dict(**meta,**rec))
                if r['label']!='Blast':continue
                for item in flags:
                    ref=old[n,uid,item['region']]
                    if tag==prior:assert item['matched']==ref
                    targets.append(dict(**meta,**item,previous=ref,change=item['matched']-ref))
        for tag in maps[n]:
            block=[a for a in detail if a['grid']==n and a['model']==tag and a['label']=='Blast']
            changes=[a for a in targets if a['grid']==n and a['model']==tag]
            q={k:sum(a[k] for a in block) for k in rec}
            q.update(total_small=sum(a['small'] for a in changes),total_tiny=sum(a['tiny'] for a in changes),
                     gains=sum(a['change']==1 for a in changes),losses=sum(a['change']==-1 for a in changes),
                     larger_losses=sum(a['change']==-1 and not a['small'] for a in changes),
                     unmatched_per_photo=q['unmatched']/len(block),iou=q['tp']/(q['tp']+q['fp']+q['fn']))
            if tag==prior:assert (q['small'],q['tiny'],q['unmatched'])==((39,7,121) if n==128 else (33,6,142))
            summary.append(dict(model=tag,grid=n,photos=len(block),**q))
            log(n,tag,q['small'],q['tiny'],q['unmatched'])
    save('benchmark.csv',summary);save('per_image.csv',detail);save('targets.csv',targets);save('unmatched.csv',unmatched)
    effects=[]
    for n in (128,512):
        for tag in tags:
            sub=[v for v in targets if v['model']==tag and v['grid']==n and v['tiny']]
            for uid in sorted({a['id'] for a in sub}):
                remaining=[r for r in sub if r['id']!=uid]
                effects.append(dict(grid=n,model=tag,excluded=uid,tiny=len(remaining),before=sum(r['previous'] for r in remaining),after=sum(r['matched'] for r in remaining)))
    save('leave_one_out.csv',effects)
if __name__=='__main__':
    args=sys.argv[1:] or ['benchmark','screen']
    enc,models,chosen=setup()
    log('loaded',chosen)
    if 'benchmark' in args:benchmark(enc,models)
    if 'screen' in args:screen(enc,models,chosen)

