"""Replay different inputs using the 15_Boundaries opt-in predictor with the same 128 decision."""
from pathlib import Path
from collections import Counter
import csv,sys,time,os
HERE=Path(__file__).resolve().parent
OUT=HERE.parents[1]
STUDY=OUT/'15_Boundaries'
sys.path.insert(0,str(STUDY/'Independent'))
from candidate import weights,output,read_image,torch,Image,inp,forward,np
from torch.nn import functional as F
from PIL import ImageOps
torch.set_num_threads(2)
def read(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def save(p,rows):
    with (HERE/p).open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def assess():
    primary={r['id']:r for r in read(STUDY/'Benchmark/photos.csv') if r['model']=='A_filtered'}
    scored={(r['model'],r['id']):r for r in read(STUDY/'Independent/Results/photos.csv')}
    queue=[]
    for r in read(OUT/'09_Reviewed/Benchmark/res512_screen.csv'):
        k=r['id']
        base=primary[k]
        assert all(base[f]==scored['A_filtered',k][f] for f in ['label','largest','pixels','flag'])
        assert base['label']==r['source_label']
        comb=scored['combined',k]
        p=OUT/'02_Sources/JournalData'/r['path']
        with Image.open(p) as im:
            full=im.size
            exif=int(im.getexif().get(274) or 1)
            im.draft('RGB',(480,480))
            partial=im.size
        queue.append(dict(id=k,label=base['label'],path=r['path'],exif=exif,original=str(full),draft=str(partial),
            reduced=int(full!=partial),redone=int(full!=partial or exif!=1),a_size=int(base['largest']),a_screen=int(base['flag']),
            combined_size=int(comb['largest']),combined_screen=int(comb['flag'])))
    assert len(queue)==894
    print('JPEG checks',Counter((r['reduced'],r['exif']) for r in queue),flush=True)
    return queue

@torch.inference_mode()
def run():
    started=time.monotonic()
    rows=assess()
    save('decoder_inputs.csv',rows)
    (a,ha),ctx,(b,hb)=weights()
    assert all(torch.equal(v,b.state_dict()[k]) for k,v in a.state_dict().items())
    def process(ims):
        x=torch.stack([inp(im,512) for im in ims])
        xc=torch.stack([inp(im,256) for im in ims])
        x=(x-x.new_tensor([.485,.456,.406])[None,:,None,None])/x.new_tensor([.229,.224,.225])[None,:,None,None]
        enc=a(pixel_values=x,output_hidden_states=True).hidden_states
        feats=[F.pixel_unshuffle(F.avg_pool2d(x,2),2),*enc]
        return ha(feats).sigmoid()[:,0].numpy(),forward(*ctx[:2],xc)[:,0].numpy(),hb(feats).sigmoid()[:,0].numpy()
    def decisions(im,u,v,w):
        _,data=output(im,(u,v,w),'combined',128)
        return int(data['baselineAlert']),int(data['alert']),int(data['vetoApplied']),int(data['largestAt128'])
    def selected(r):
        return r['exif']!=1 or 5<=r['a_size']<=10 or r['a_screen']!=r['combined_screen']
    todo=sorted([r for r in rows if r['redone']],key=lambda r:not selected(r))
    for r in rows:
        r.update(a_native=r['a_screen'],combined_native=r['combined_screen'],veto_native=int(r['combined_screen']!=r['a_screen']),combined_native_size=r['combined_size'],done=1-r['redone'])
    # The check set contains all orientation cases, near-threshold cases and changed vetoes.
    checks=[r for r in rows if selected(r)]
    for phase,items in [('screen',checks),('native',todo)]:
        for j in range(0,len(items),8):
            batch=items[j:j+8]
            ims=[read_image(OUT/'02_Sources/JournalData'/r['path'],phase) for r in batch]
            for r,im,u,v,w in zip(batch,ims,*process(ims),strict=True):
                aa,cc,veto,size=decisions(im,u,v,w)
                if phase=='screen':
                    assert (aa,cc,size)==(r['a_screen'],r['combined_screen'],r['combined_size']),r['id']
                else:
                    r.update(a_native=aa,combined_native=cc,veto_native=veto,combined_native_size=size,done=1)
            if j%64==0 or j+8>=len(items):
                print(phase,min(j+8,len(items)),len(items),round(time.monotonic()-started,1),flush=True)
                if phase=='native':save('decoder_replay.csv',rows)
    assert all(r['done'] for r in rows)
    for k in ('a','combined'):
        for lab in ('Blast','Healthy'):
            print(k,lab,Counter((r[k+'_screen'],r[k+'_native']) for r in rows if r['label']==lab),flush=True)
if __name__=='__main__':
    run()

