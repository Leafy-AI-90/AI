"""Fixed protocol. Evaluate one grouped fit, then train a separate full fit."""
from tap import *
import csv,json,hashlib,time,platform
from safetensors.torch import save_file
from collections import defaultdict
from PIL import ImageFilter
import torchvision
EPOCHS=40
SEED=37
torch.set_num_threads(4)
torch.use_deterministic_algorithms(True)
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def writecsv(path,records):
    with path.open('w',newline='',encoding='utf8') as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]))
        writer.writeheader();writer.writerows(records)
def metrics(tp,fp,fn):
    return dict(iou=tp/max(1,tp+fp+fn),dice=2*tp/max(1,2*tp+fp+fn),precision=tp/max(1,tp+fp),recall=tp/max(1,tp+fn))
def score(model,valid,ds,cache,run):
    pred_dir=run/'predictions';pred_dir.mkdir(exist_ok=True)
    model.eval();records=[]
    with torch.no_grad():
        for i in valid:
            r=ds.rows[i];k=r['photo'];idx=ds.index[k];truth=ds.original[i];im=ds.images[k]
            point=ds.clicks[i,0]
            logit=model([x[idx:idx+1] for x in cache],prompt(point[None]))
            # Resize probability directly to the reviewed grid, undoing the input letterbox.
            prob=Image.fromarray(logit.sigmoid()[0,0].numpy()).crop(letterbox(im))
            pred=np.asarray(prob.resize(truth.shape[::-1],Image.Resampling.BILINEAR))>=.5
            Image.fromarray(pred.astype('uint8')*255).save(pred_dir/(r['name']+'.png'))
            tp=int((pred&truth).sum());fp=int((pred&~truth).sum());fn=int((~pred&truth).sum())
            other=ds.all_masks[k]&~truth
            records.append(dict(name=r['name'],group=r['group'],tp=tp,fp=fp,fn=fn,**metrics(tp,fp,fn),
                hit=int(pred[int(r['ty']),int(r['tx'])]),on_other=int((pred&other).sum()),has_other=int(other.any())))
    writecsv(run/'counts.csv',records)
    t,f,n=[sum(r[k] for r in records) for k in ['tp','fp','fn']]
    summary=dict(leaf_mean={k:float(np.mean([r[k] for r in records])) for k in metrics(t,f,n)},
        pooled=metrics(t,f,n),tap_hits=sum(r['hit'] for r in records),leaves=len(records),
        empty=sum(r['tp']+r['fp']==0 for r in records),
        other_accepted_pixels=sum(r['on_other'] for r in records),predicted_pixels=t+f,
        groups={g:float(np.mean([r['iou'] for r in records if r['group']==g])) for g in sorted(set(r['group'] for r in records))})
    (run/'metrics.json').write_text(json.dumps(summary,indent=2))
    print(summary,flush=True)
class Data:
    def __init__(self):
        self.rows=list(csv.DictReader(open('data/manifest.csv',encoding='utf8')))
        self.images={};self.original=[];self.clicks=[];self.truth=[];self.all_masks={}
        rng=np.random.default_rng(SEED)
        for r in self.rows:
            k=r['photo']
            if k not in self.images:
                f=Path('../phase2/photos')/(k+'.jpg')
                assert digest(f)==r['sha']
                self.images[k]=ImageOps.exif_transpose(Image.open(f)).convert('RGB')
            im=self.images[k]
            mask=Image.open('data/masks/'+r['name']+'.png').convert('L')
            assert mask.size==(int(r['width']),int(r['height']))
            original=np.array(mask)>0;self.original.append(original)
            self.all_masks[k]=self.all_masks.get(k,False)|original
            x,y,u,v=letterbox(im)
            m=Image.new('L',(N,N));m.paste(mask.resize((u-x,v-y),Image.Resampling.NEAREST),(x,y))
            assert m.getbbox()
            self.truth.append(torch.from_numpy(np.array(m)>0))
            tx,ty=int(r['tx']),int(r['ty'])
            assert original[ty,tx]
            # Random additional positives from manual interiors during optimization only.
            inner=np.argwhere(np.array(mask.filter(ImageFilter.MinFilter(7)))>0)
            pts=[(tx,ty)]+[(int(xx),int(yy)) for yy,xx in inner[rng.integers(len(inner),size=5)]]
            self.clicks.append([[(x+(a+.5)*(u-x)/mask.width)/N,(y+(b+.5)*(v-y)/mask.height)/N] for a,b in pts])
        self.index={k:i for i,k in enumerate(self.images)}
        self.ids=torch.tensor([self.index[r['photo']] for r in self.rows])
        self.truth=torch.stack(self.truth)[:,None].float()
        self.clicks=torch.tensor(self.clicks,dtype=torch.float32)
        self.fit=[i for i,r in enumerate(self.rows) if r['split']=='train']
        self.valid=[i for i,r in enumerate(self.rows) if r['split']=='validation']
        assert (len(self.fit),len(self.valid))==(96,12)
        assert not set(self.rows[i]['group'] for i in self.fit)&set(self.rows[i]['group'] for i in self.valid)
    @torch.no_grad()
    def extract(self):
        enc=backbone()
        batches=[features(enc,x) for x in torch.stack([rgb(im) for im in self.images.values()]).split(6)]
        return [torch.cat(parts) for parts in zip(*batches)]
def train(ds,cache,run,indices):
    torch.manual_seed(SEED);start=time.perf_counter()
    model=TapPyramid(transfer=True).to(memory_format=torch.channels_last)
    opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.01)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,EPOCHS,6e-5)
    train_ids=torch.tensor(indices)
    info=dict(run=run.name,seed=SEED,epochs=EPOCHS,leaves=len(indices),photos=len({ds.rows[i]['photo'] for i in indices}),
        groups=len({ds.rows[i]['group'] for i in indices}),threshold=.5,weights='bok_v1/seed_0',torch=torch.__version__,torchvision=torchvision.__version__,
        python=platform.python_version(),manifest=digest('data/manifest.csv'),export=digest('data/review.json'),
        transfer_sha=digest('../runs/bok_v1/seed_0/decoder.safetensors'),code={f:digest('src/'+f) for f in ('tap.py','train.py')})
    print(info,flush=True)
    (run/'config.json').write_text(json.dumps(info,indent=2))
    (run/'fit.txt').write_text('\n'.join(ds.rows[i]['name'] for i in indices))
    log=[]
    for epoch in range(EPOCHS):
        losses=[]
        for batch in train_ids[torch.randperm(len(indices))].split(8):
            aug=torch.randint(8,()).item()
            maps=[turn(z[ds.ids[batch]],aug).contiguous(memory_format=torch.channels_last) for z in cache]
            pts=ds.clicks[batch,torch.randint(6,(len(batch),))]
            g=turn(prompt(pts),aug)
            t=turn(ds.truth[batch],aug)
            opt.zero_grad(set_to_none=True)
            logits=model(maps,g)
            bce=F.binary_cross_entropy_with_logits(logits,t,pos_weight=torch.tensor(3.))
            prob=logits.sigmoid()
            dice=1-(2*(prob*t).sum((1,2,3))+1)/((prob+t).sum((1,2,3))+1)
            loss=bce+dice.mean()
            assert torch.isfinite(loss)
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5)
            opt.step()
            losses.extend([loss.item()]*len(batch))
        sched.step()
        log.append(dict(epoch=epoch+1,loss=float(np.mean(losses)),seconds=round(time.perf_counter()-start,2)))
        writecsv(run/'history.csv',log)
        if epoch%5==0 or epoch==EPOCHS-1:print(run.name,log[-1],flush=True)
    save_file({k:v.contiguous() for k,v in model.state_dict().items()},run/'decoder.safetensors')
    return load_model(run/'decoder.safetensors')
if __name__=='__main__':
    print('Loading accepted examples',flush=True)
    ds=Data();cache=ds.extract()
    for name,ids in [('grouped96',ds.fit),('full108',list(range(108)))]:
        run=Path('runs')/name
        if (run/'decoder.safetensors').exists():
            if name=='grouped96' and '--resume-score' in sys.argv and not (run/'metrics.json').exists():
                assert json.loads((run/'config.json').read_text())['manifest']==digest('data/manifest.csv')
                score(load_model(run/'decoder.safetensors'),ds.valid,ds,cache,run)
                continue
            raise FileExistsError(run)
        run.mkdir(exist_ok=True)
        model=train(ds,cache,run,ids)
        if name=='grouped96':score(model,ds.valid,ds,cache,run)
    print('Finished both fits',flush=True)
