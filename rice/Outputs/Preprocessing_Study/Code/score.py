"""Identical primary 128 grid, 30 blast, 18 brown spot, 894 label-only checks."""
from fit_heads import *
import time
ref=O/'09_Reviewed/Benchmark'
old=O/'05_Benchmark'
def loadmods():
    locked=json.loads((models/'locked.json').read_text())
    assert list(locked)==list('ABCDEFG')
    rgb={};nets={}
    for k,r in locked.items():
        p=models/(k+'.safetensors')
        assert digest(p.read_bytes())==r['sha256']
        s=r['side']
        if s not in rgb:rgb[s]=backbone(s)
        assert r['rgb_model']==rgb[s][-1]['hash']
        m=Residual(r['features']);m.load_state_dict(load_file(str(p)));nets[k]=m.eval()
    cuts={k:r['threshold'] for k,r in locked.items()}
    return rgb,nets,cuts
def batch(ims,rgb,nets):
    res={}
    for s,(enc,h,lock) in rgb.items():
        x=torch.stack([torch.from_numpy(np.array(im.convert('RGB').resize((s,s),Image.Resampling.BICUBIC))).permute(2,0,1) for im in ims])
        aux=[auxiliary(im) if s==512 else torch.zeros(5,s,s) for im in x]
        z,hid=forward(enc,h,x);loc=locations(s)
        res['res'+str(s)]=F.interpolate(z[:,None].sigmoid(),128,mode='bilinear',align_corners=False)[:,0].numpy()
        inputs=[extract(*row,loc) for row in zip(x,aux,z,hid)]
        for tag in ('A' if s==256 else 'BCDEFG'):
            res[tag]=torch.cat([prob(f,nets[tag]) for f in inputs]).numpy()
    return res
def comp(y,p):
    a,n=nd.label(y,np.ones((3,3)));b,m=nd.label(p,np.ones((3,3)))
    tab=np.bincount((a*(m+1)+b).ravel(),minlength=(n+1)*(m+1)).reshape(n+1,m+1)
    areas=tab.sum(1)[1:];over=tab[1:,1:]
    iou=over/np.maximum(1,areas[:,None]+tab.sum(0)[None,1:]-over)
    from scipy.optimize import linear_sum_assignment
    r,c=linear_sum_assignment(iou,maximize=True);match=set(r[iou[r,c]>=.5])
    return [dict(component=i+1,area=int(areas[i]),hit=int(i in match),touched=int(over[i].sum()>0)) for i in np.flatnonzero(areas<32)]
def score(rgb,nets,cuts):
    d=ds();rows=[r for r in d.rows if r['role'] in ('primary','challenge','external')]
    images=[d.pair(r) for r in rows]
    Y=np.stack([np.array(y.resize((128,128),Image.Resampling.NEAREST))>127 for x,y in images])
    names=[r['id'] for r in rows];np.savez_compressed(results/'truth.npz',ids=names,y=Y)
    qr=defaultdict(list);outcomes=[];small=[];stats=[]
    for i in range(0,len(rows),4):
        pred=batch([x for x,y in images[i:i+4]],rgb,nets)
        for k,v in pred.items():qr[k].append(v)
    for k in ['encoder','all95','res256','res512',*'ABCDEFG']:
        if k in ['encoder','all95']:
            a=np.load(old/(k+'.npz'));q=a['probability'];assert list(a['ids'])==names;t=float(a['threshold'])
        else:
            q=np.concatenate(qr[k]);t=cuts[k]
        assert q.shape==Y.shape==(48,128,128) and np.isfinite(q).all()
        P=q>=t
        if k not in nets:
            f=np.load(ref/(k+'_128.npz'));assert list(f['ids'])==names and np.array_equal(P,f['pred']),k
        np.savez_compressed(results/(k+'_prob.npz'),probability=q,threshold=t,ids=names)
        for r,y,p in zip(rows,Y,P):
            a=measures(y,p)
            outcomes.append(dict(method=k,id=r['id'],role=r['role'],label=r['label'],**a))
            if r['label']=='Blast':small.extend(dict(method=k,id=r['id'],**v) for v in comp(y,p))
        g=[r for r in outcomes if r['method']==k and r['label']=='Blast']
        b=[r for r in outcomes if r['method']==k and r['label']=='Brownspot']
        z=agg('all',k,g);sm=[r for r in small if r['method']==k]
        assert len(sm)==116 and sum(r['hit'] for r in sm)==z['small_match'] and z['regions']==220
        row=dict(method=k,threshold=t,small=z['small_match'],tiny=sum(r['hit'] for r in sm if r['area']<=4),overlap=sum(r['touched'] for r in sm),matched=z['matched'],unmatched=z['proposed']-z['matched'],region_precision=z['matched']/max(z['proposed'],1),IoU=z['IoU'],pixel_precision=z['precision'],pixel_recall=z['recall'],brown_overlap=agg('brown',k,b,True)['brown_overlap'],brown_any=sum(r['proposed']>0 for r in b))
        stats.append(row);print(k,'small',row['small'],'unmatched',row['unmatched'],'IoU',round(z['IoU'],4),flush=True)
    savecsv(results/'mask_benchmark.csv',stats);savecsv(results/'small116.csv',small);savecsv(results/'per_image.csv',outcomes)
def screen(rgb,nets,cuts):
    rows=read(old/'photo_screen_details.csv')
    saved=[r for r in rows if r['method'] in ('encoder','all95')]
    images=[r for r in saved if r['method']=='encoder']
    assert len(images)==894
    actual=[];start=time.time()
    for i in range(0,len(images),4):
        ims=[];chunk=images[i:i+4]
        for r in chunk:
            with Image.open(O/'02_Sources/JournalData'/r['path']) as im:
                im.draft('RGB',(480,480));ims.append(im.convert('RGB'))
        pred=batch(ims,rgb,nets)
        for k,q in pred.items():
            for r,p in zip(chunk,q>=cuts[k]):
                a,n=nd.label(p,np.ones((3,3)));largest=int(np.bincount(a.ravel())[1:].max(initial=0))
                actual.append(dict(method=k,id=r['id'],source_label=r['source_label'],path=r['path'],area=int(p.sum()),largest=largest,flag=int(largest>=8)))
        if i%100==0:
            savecsv(results/'progress.csv',actual)
            print('screen',i+len(ims),round(time.time()-start,1),flush=True)
    for k in ['res256','res512']:
        a={r['id']:int(r['flag']) for r in read(ref/(k+'_screen.csv'))}
        assert len(a)==894 and all(r['flag']==a[r['id']] for r in actual if r['method']==k)
    savecsv(results/'screen_per_image.csv',saved+actual)
    summary=read(results/'mask_benchmark.csv')
    for r in summary:
        for cl in ('Healthy','Blast'):
            g=[t for t in saved+actual if t['method']==r['method'] and t['source_label']==cl]
            assert len(g)==(420 if cl=='Healthy' else 474)
            r[cl+'_alerts']=sum(int(t['flag']) for t in g)
            r[cl+'_rate']=r[cl+'_alerts']/len(g)
    savecsv(results/'benchmark.csv',summary)
    print('Verified screen',flush=True)
@torch.inference_mode()
def main():
    rgb,nets,cuts=loadmods()
    for s in rgb:cuts['res'+str(s)]=rgb[s][-1]['threshold']
    if 'skip_mask' not in sys.argv:score(rgb,nets,cuts)
    if 'skip_screen' not in sys.argv:screen(rgb,nets,cuts)
if __name__=='__main__':main()
