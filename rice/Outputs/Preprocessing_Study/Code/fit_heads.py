from common import *
# Equal-capacity residual heads. Inputs are the current RGB logit, its 4x4 tile,
# RGB pixel and five standardized optional measurements. Absent channels are zero.
channels={'A':[],'B':[],'C':[0],'D':[1],'E':[2,3],'F':[4]}
class Residual(nn.Module):
    def __init__(self,active):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(25,16),nn.SiLU(),nn.Linear(16,1))
        self.register_buffer('mult',torch.tensor([.25]*17+[1.]*3+[float(j in active) for j in range(5)]))
        nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)
    def forward(self,x):
        return x[...,0]+self.net((x*self.mult).clamp(-4,4)).squeeze(-1)
def prob(f,model):
    return model(f).sigmoid().view(-1,128,128,4).mean(-1)
def detect(q,dy,db,thr):
    pr=q>=thr;hits=small=total=fp=regions=tp=union=0
    for pred,y in zip(pr[db],dy[db]):
        a=measures(y,pred)
        hits+=a['small_matched'];small+=a['small'];total+=a['matched'];regions+=a['regions']
        fp+=a['proposed']-a['matched'];tp+=a['tp'];union+=a['tp']+a['fp']+a['fn']
    brown=(pr[~db]&dy[~db]).sum()/dy[~db].sum()
    iou=tp/union;rec=hits/max(1,small);precision=total/max(1,total+fp)
    score=.40*rec+.30*precision+.30*iou-.5*brown
    return dict(threshold=thr,score=score,small_hits=hits,small_n=small,region_precision=precision,iou=iou,brown=brown,unmatched=fp)
def train(tag,s,active,trainset):
    x,y,w,dy,db=trainset
    assert x.shape==(240,1024,25)
    torch.manual_seed(123);m=Residual(active)
    opt=torch.optim.AdamW(m.parameters(),lr=.004,weight_decay=.01)
    gen=torch.Generator().manual_seed(144)
    losses=[]
    for ep in range(12):
        loss_epoch=[]
        for ids in torch.randperm(240,generator=gen).split(16):
            opt.zero_grad(set_to_none=True)
            z=m(x[ids]);lab=y[ids]
            loss=(F.binary_cross_entropy_with_logits(z,lab,reduction='none').mean(1)*w[ids]).mean()
            assert torch.isfinite(loss)
            loss.backward();opt.step();loss_epoch.append(loss.item())
        losses.append(float(np.mean(loss_epoch)))
    with torch.no_grad():
        m.eval()
        q=torch.cat([prob(torch.from_numpy(np.load(work/f'dev{s}_{i}.npy')),m) for i in range(30)]).numpy()
    curve=[detect(q,dy,db,t/100.) for t in range(10,100,5)]
    savecsv(results/f'dev_{tag}.csv',curve)
    best=max(curve,key=lambda a:a['score'])
    dst=models/(tag+'.safetensors')
    save_file(m.state_dict(),str(dst))
    source=O/'09_Reviewed'/'Training'/f'res{s}'/'model.safetensors'
    rec=dict(tag=tag,side=s,features=active,sha256=digest(dst.read_bytes()),rgb_model=digest(source.read_bytes()),epochs=12,loss=losses,**best)
    jsonout(models/(tag+'.json'),rec)
    print(tag,'dev',best,flush=True)
    return rec
def main():
    locked={}
    for s,tags in [(256,'A'),(512,'BCDEFG')]:
        z=np.load(work/f'sample{s}.npz')
        data=[torch.from_numpy(z[k]) for k in ['x','y','w']]+[z['dy'],z['db']]
        for tag in tags:
            if tag=='G':
                names=sorted('CDEF',key=lambda k:-locked[k]['score'])[:2]
                channels['G']=sorted(sum([channels[k] for k in names],[]))
                print('G',names,flush=True)
            locked[tag]=train(tag,s,channels[tag],data)
    jsonout(models/'locked.json',locked)
if __name__=='__main__':main()
