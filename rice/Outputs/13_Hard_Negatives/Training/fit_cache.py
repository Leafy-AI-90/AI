"""Lock training and development only, then compute frozen teacher features once."""
from pathlib import Path
import sys,time,hashlib,json,csv,collections
here=Path(__file__).resolve().parent
outputs=here.parents[1]
cache=here/'cache'
sys.path.insert(0,str(outputs/'10_Round2/Training'))
import continual as ref
from continual import torch,F,nn,readmodel,ckpt,savecsv,jsonout,digest,read,maps,raw,Image,msk,np,ds,extend
from scipy.ndimage import label
torch.set_num_threads(6)
weights=outputs/'12_Augmentation/Training/A/model.safetensors'
sha=digest(weights.read_bytes())
assert sha=='d5a9ea6de129ed2dd49ee693f14c9cdab7d0ee26bfa0a92813763df9ef3f8014'
def store(p,shape,dtype=np.float32):
    return np.lib.format.open_memmap(cache/(p+'.npy'),mode='w+',dtype=dtype,shape=shape)
def load(p):return np.load(cache/(p+'.npy'),mmap_mode='r')
def data():
    X,Y,N,rr,dx,dy,db=ref.dataset(512)
    train=read(outputs/'12_Augmentation/Healthy/train.csv')
    assert len(train)==132
    xx=[];idx=[]
    for r in train:
        p=outputs/r['photo']
        assert digest(p.read_bytes())==r['sha256']
        xx.append(raw(Image.open(p),512))
        idx.append(dict(id=r['id'],kind='Healthy',sha=r['sha256'],weight=1.,mark_pixels=0,clear_pixels=0))
    a=ds();extend(a)
    dev=[dict(id=r['id'],kind=r['label'],sha=r['sha']) for r in a.rows if r['role']=='dev']
    assert [(r['kind']=='Blast') for r in dev]==db.tolist()
    assert len({r['sha'] for r in rr+idx+dev})==421
    assert len({r['id'] for r in rr+idx+dev})==421
    savecsv(cache/'train.csv',rr+idx);savecsv(cache/'dev.csv',dev)
    y=store('targets',(391,512,512),np.uint8);y[:259]=Y[:,0].numpy();y[259:]=0;y.flush()
    neg=store('clear',(391,512,512),np.uint8);neg[:259]=N[:,0].numpy();neg[259:]=0;neg.flush()
    np.save(cache/'dev_y.npy',dy.numpy())
    return torch.cat([X,torch.stack(xx)]),dx
@torch.inference_mode()
def generate(enc,h,x,group):
    st=time.time();store_maps=[];p=store(group+'_teacher',(len(x),512,512))
    for i in range(0,len(x),8):
        batch=x[i:i+8]
        if batch.dtype==torch.uint8:batch=batch.float()/255
        z=maps(enc,batch)
        if not store_maps:store_maps=[store(group+str(k),(len(x),*v.shape[1:])) for k,v in enumerate(z)]
        for dest,v in zip(store_maps,z):dest[i:i+len(batch)]=v.numpy()
        p[i:i+len(batch)]=h(z).sigmoid()[:,0].numpy()
        if i%80==0:print(group,i,round(time.time()-st,1),flush=True)
    for m in store_maps+[p]:m.flush()
    jsonout(cache/(group+'_ready.json'),dict(count=len(x),encoder_sha=sha,dtype='float32'))
    print(group,len(x),round(time.time()-st,1),'ready',flush=True)
if __name__=='__main__':
    cache.mkdir(parents=True,exist_ok=True)
    enc,h=readmodel(weights)
    x,dx=data()
    generate(enc,h,dx,'dev')
    generate(enc,h,x,'train')

