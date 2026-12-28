"""Local, frozen RGB decoder plus learned pixel-wise correction from precomputed features."""
from pathlib import Path
import sys
root=Path(__file__).resolve().parents[1]
O=root.parent
sys.path[:0]=[str(O/'09_Reviewed/Training'),str(O/'06_Code'),str(O.parent/'RicePilot/Training')]
from net import *
from reviewed import dataset,maps,read,readmodel
from features import derive,scaled,nd
from evaluate_more import measures,agg
torch.set_num_threads(4)
models=root/'Models';results=root/'Results'
work=root/'Cache';work.mkdir(exist_ok=True)
def backbone(s):
    a=O/'09_Reviewed/Training'/('res'+str(s))
    lock=json.loads((a/'locked.json').read_text())
    assert lock['hash']==digest((a/'model.safetensors').read_bytes())
    assert digest((O/'09_Reviewed/approved.csv').read_bytes())==json.loads((a/'settings.json').read_text())['source_sha']
    return (*readmodel(a/'model.safetensors'),lock)
@torch.no_grad()
def forward(enc,h,x):
    f=maps(enc,x.float()/255)
    feat=torch.cat([F.interpolate(p(t),size=f[0].shape[-2:],mode='bilinear',align_corners=False) for p,t in zip(h.proj,f,strict=True)],1)
    hidden=h.fuse[:4](feat)
    logit=h.fuse[4:](hidden)[:,0]
    return logit,hidden
def auxiliary(im):
    return torch.from_numpy(scaled(derive(im.permute(1,2,0).numpy())))
def locations(s):
    # Exactly the four samples in bilinear reduction to 128 at align_corners=False.
    y,x=torch.meshgrid(torch.arange(128),torch.arange(128),indexing='ij')
    a=s//128;xy=torch.tensor([0,0,1,1])
    return ((y.flatten()[:,None]*a+a//2-1)+xy).flatten(),((x.flatten()[:,None]*a+a//2-1)+xy[[0,2,1,3]]).flatten()
def extract(image,extra,z,h,loc):
    y,x=loc
    return torch.cat((z[y,x,None],h[:,y//4,x//4].T,(image[:,y,x].T.float()/255-.45)*4,extra[:,y,x].T),1)
def sample(mask,neg,kind,z,rng):
    m=mask.numpy();n=neg.numpy()
    def pick(sel,k):
        ids=np.flatnonzero(sel.ravel())
        return rng.choice(ids,k,replace=True)
    if kind=='Blast':
        a,nc=nd.label(m,np.ones((3,3)))
        ids=np.flatnonzero(m);cc=a.ravel()[ids]
        w=1/np.sqrt(np.bincount(cc)[cc]);pos=rng.choice(ids,512,replace=True,p=w/w.sum())
        hard=(~m)&(z.numpy()>-3.)
        if not hard.any():hard=~m
        bg=np.r_[pick(hard,256),pick(~m,256)]
    elif kind=='Brownspot':
        pos=[];bg=pick(m,1024)
    else:
        assert n.any()
        pos=pick(m,512);bg=pick(n,512)
    ids=np.r_[pos,bg].astype(np.int64)
    return tuple(torch.from_numpy(t) for t in np.unravel_index(ids,m.shape)),torch.from_numpy(m.ravel()[ids]).float()
def prepare(s):
    import time
    start=time.time()
    e,h,info=backbone(s)
    X,Y,N,rows,dx,dy,db=dataset(s)
    savecsv(results/f'fit{s}.csv',rows)
    rng=np.random.default_rng(41);features=[];labels=[];weights=[];loc=locations(s)
    print('Inputs loaded',s,len(rows),flush=True)
    for phase,images in [('fit',X),('dev',(dx*255).round().byte())]:
        for i in range(0,len(images),4):
            b=images[i:i+4]
            aux=[auxiliary(im) for im in b]
            logits,hid=forward(e,h,b)
            for j,(im,ex,z,h0) in enumerate(zip(b,aux,logits,hid)):
                k=i+j
                if phase=='fit':
                    r=rows[k]
                    rc,y=sample(Y[k,0],N[k,0],r['kind'],z,rng)
                    features.append(extract(im,ex,z,h0,rc));labels.append(y)
                    weights.append({'Blast':1.,'Brownspot':.18,'approved':.20}[r['kind']]*r['weight'])
                else:
                    f=extract(im,ex,z,h0,loc)
                    assert torch.allclose(f[:,0].sigmoid().view(128,128,4).mean(-1),F.interpolate(z[None,None].sigmoid(),128,mode='bilinear',align_corners=False)[0,0],atol=1e-6)
                    np.save(work/f'dev{s}_{k}.npy',f.numpy())
            if i%60==0:print(s,phase,i,round(time.time()-start,1),flush=True)
    np.savez(work/f'sample{s}.npz',x=torch.stack(features).numpy(),y=torch.stack(labels).numpy(),w=np.array(weights,np.float32),dy=dy[:,0].numpy().astype(bool),db=db.numpy())
    print('prepared',s,round(time.time()-start,1),flush=True)
if __name__=='__main__':
    for side in sys.argv[1:]:prepare(int(side))

