"""No benchmark or screen index. Only 26 approved negative images and fit positives."""
from verifier import *
import torch.nn.functional as F

@torch.inference_mode()
def main():
    assert not (HERE/'locked.json').exists()
    from eval_fixed import model,forward,inp
    torch.set_num_threads(3)
    rows=positives()
    negatives=read(ROOT/'Split/train.csv')
    ids=sorted({r['image_id'] for r in negatives})
    assert len(ids)==26 and len(negatives)==46 and len(rows)==164
    assert not {r['sha'] for r in rows}&{r['image_sha256'] for r in negatives}
    net=encoder()
    context=model('res256')
    review=OUT/'22_FP_Review'
    feats=[]
    records=[]
    def add(uid,i,g,y,m,stages,a,c,hit):
        records.append(dict(id=uid,region=i,group=g,label=y,hit=hit,area=int(m.sum()),support=int((a>=.9).sum()),context=float(c.max()),guard=guard(a,c)))
        feats.append(pool(stages,m))
    for uid in ids:
        rr=[r for r in negatives if r['image_id']==uid]
        src=review/rr[0]['image']
        assert sha(src)==rr[0]['image_sha256']
        with Image.open(src) as srcim: im=ImageOps.exif_transpose(srcim).convert('RGB')
        x,z=encode(net,im)
        a=net[1]([F.pixel_unshuffle(F.avg_pool2d(x,2),2),*z]).sigmoid()[0,0].numpy()
        c=forward(*context[:2],inp(im,256)[None])[0,0].numpy()
        for r in rr:
            assert sha(review/r['mask'])==r['mask_sha256']
            m=np.asarray(Image.open(review/r['mask']).convert('L'))>127
            assert m.sum()==int(r['area']) and len(proposals(m))==1
            add(uid,r['region_id'],'n'+r['group_id'],0,m,[v[0].numpy() for v in z],a,c,0)
    print('Encoded negatives')
    index={r['sha']:i for i,r in enumerate(read(CACHE/'train.csv'))}
    maps=[np.load(CACHE/f'train{k}.npy',mmap_mode='r') for k in range(1,5)]
    with np.load(HERE/'fit.npz') as data:
        assert [r['id'] for r in rows]==data['ids'].tolist()
        for r,c,raw in zip(rows,data['c'],data['mask'],strict=True):
            with np.load(STUDY/f"Training/cache/{int(r['index']):03}.npz") as d:
                a=d['teacher']
                target=d['target'].astype(bool)
            j=index[r['sha']]
            stages=[v[j] for v in maps]
            for i,m in enumerate(proposals(raw),1):
                hit=int(np.any(m.repeat(4,0).repeat(4,1)&target&(a>=.90)))
                add(r['id'],i,'p'+r['fold_group'],1,m,stages,a,c,hit)
    np.save(HERE/'features.npy',np.stack(feats))
    save(HERE/'samples.csv',records)
    print('Features',len(records),len(set(r['id'] for r in records if r['label'])))
if __name__=='__main__': main()

