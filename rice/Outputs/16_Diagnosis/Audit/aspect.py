"""Single exploratory resize ablation on 30 non-test positive photos. Raw A, side 512 only."""
import io,zipfile,json
from decode import Path,OUT,STUDY,torch,Image,np,F,save,read,inp,forward
from candidate import load_arm
from eval_fixed import metrics
torch.set_num_threads(2)
@torch.inference_mode()
def run():
    encoder,head=load_arm('A')
    rows=[r for r in read(OUT.parent/'RicePilot/Training/split.csv') if r['role'] in ('challenge','primary','external') and r['label']=='Blast']
    assert len(rows)==30
    ids=json.loads((STUDY/'Maps/A_benchmark.json').read_text(encoding='utf-8-sig'))['ids']
    raw=np.load(STUDY/'Maps/A_benchmark.npy',mmap_mode='r')
    result=[]; detail=[]
    with zipfile.ZipFile(Path.home()/'Downloads/Rice_handoff.zip') as archive:
        for row in rows:
            k=row['id']
            im=Image.open(io.BytesIO(archive.read('Rice_handoff/'+row['photo']))).convert('RGB')
            y=Image.open(io.BytesIO(archive.read('Rice_handoff/'+row['mask']))).convert('L')
            assert im.size==y.size
            gt=np.asarray(y.resize((512,512),Image.Resampling.NEAREST))>127
            stretch=max(im.size)/min(im.size)
            w,h=[round(v*512/max(im.size)) for v in im.size]
            x0,y0=(512-w)//2,(512-h)//2
            frame=Image.new('RGB',(512,512),(124,116,104))
            frame.paste(im.resize((w,h),Image.Resampling.BICUBIC),(x0,y0))
            out=forward(encoder,head,inp(frame,512)[None])
            crop=out[:,:,y0:y0+h,x0:x0+w]
            p=F.interpolate(crop,size=(512,512),mode='bilinear',align_corners=False)[0,0].numpy()
            a=raw[ids.index(k)]
            if im.width==im.height:assert np.array_equal(p>=.90,a>=.90)
            for name,q in [('square',a),('fit',p)]:
                info,small=metrics(gt,q>=.90,512)
                if name=='square':
                    old={s['region']:s['matched'] for s in small}
                else:
                    for s in small:
                        detail.append(dict(id=k,region=s['region'],area=s['area'],square=old[s['region']],fit=s['matched']))
                result.append(dict(id=k,method=name,stretch=stretch,peak=float(q.max()),**info))
    save('aspect.csv',result)
    save('aspect_small.csv',detail)
    print('small lost / gained',sum(s['square']>s['fit'] for s in detail),sum(s['square']<s['fit'] for s in detail))
    grouped=[]
    for group in ('all','narrow','other','square'):
        for method in ('square','fit'):
            subset=[r for r in result if r['method']==method and dict(all=True,narrow=r['stretch']>=3,other=r['stretch']<3,square=r['stretch']==1)[group]]
            s={key:sum(r[key] for r in subset) for key in ('tp','fp','fn','regions','matched','small','small_matched','tiny','tiny_matched')}
            grouped.append(dict(group=group,method=method,photos=len(subset),**s,iou=s['tp']/max(1,s['tp']+s['fp']+s['fn'])))
            print(grouped[-1])
    save('aspect_summary.csv',grouped)
    for row in result:
        if row['stretch']>=3: print(row['id'],row['method'],row['tp'],row['fp'],row['matched'],row['peak'])
if __name__=='__main__':run()
