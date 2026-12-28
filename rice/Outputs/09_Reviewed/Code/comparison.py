from approve import *
from PIL import ImageDraw,ImageFont
import sys,json
from scipy.ndimage import label,binary_erosion
from data import ds
dest=root/'Benchmark';tags=['encoder','all95','res256','res512']
def collect():
 allowed={r['id']:r for r in read(root/'approved.csv')}
 base={r['id'] for r in read(out/'04_Models/encoder/training.csv')}
 order=None;checks=[]
 for tag in tags[2:]:
  p=root/'Training'/tag
  lock=json.loads((p/'locked.json').read_text());h=json.loads((p/'settings.json').read_text())
  assert lock['hash']==sha(p/'model.safetensors') and h['source_sha']==sha(root/'approved.csv')
  fit=read(p/'training.csv');ex=read(p/'exposures.csv')
  ids={r['id'] for r in fit}
  assert ids==set(allowed)|base and len(ids)==240 and len(ex)==960
  assert min(int(r['mark_pixels']) for r in fit)>0
  assert all(r['sha']==allowed[r['id']]['image_sha256'] for r in fit if r['kind']=='approved')
  for ep in range(1,5):
   sub=[r['id'] for r in ex if int(r['epoch'])==ep]
   assert len(sub)==240 and set(sub)==ids
  if order is not None:assert ex==order
  order=ex
  checks.append(dict(method=tag,epoch=lock['epoch'],cutoff=lock['threshold'],fit=len(ids),approved=len(allowed),exposures=lock['exposures'],approved_exposures=lock['epoch']*76,hash=lock['hash']))
 save(dest/'checkpoint_checks.csv',checks)
 rows=[];regions={}
 for tag in tags:
  g=read(dest/(tag+'_results.csv'))
  regions[tag]=[r for r in read(dest/(tag+'_regions.csv')) if r['grid']=='128']
  for grid in ['128','512']:
   v={r['partition']:r for r in g if r['grid']==grid}
   a=v['all_Blast'];b=v['all_Brownspot']
   rows.append(dict(model=tag,grid=grid,threshold=a['threshold'],small=a['small_match'],total_small=a['small_count'],tiny=a['tiny_hit'],total_tiny=a['tiny'],matched=a['matched'],regions=a['regions'],unmatched=a['unmatched'],pooled_iou=a['IoU'],primary=v['primary_Blast']['IoU'],challenge=v['challenge_Blast']['IoU'],external=v['external_Blast']['IoU'],brown=b['brown_overlap']))
 save(dest/'comparison.csv',rows)
 comp=[]
 for i,entry in enumerate(regions['encoder']):
  r={k:entry[k] for k in ['id','region','area']}
  for tag in tags:
   s=regions[tag][i]
   assert all(r[k]==s[k] for k in ('id','region','area'))
   r[tag]=int(s['matched'])
  comp.append(r)
 assert len(comp)==116
 save(dest/'same_116.csv',comp)
 print('128 grid results')
 for a in rows:
  if a['grid']=='128':print(a['model'],a['small'],a['tiny'],a['matched'],a['unmatched'],*[round(float(a[k])*100,2) for k in ['pooled_iou','primary','challenge','external','brown']])
 for tag in tags[:-1]:print('vs',tag,collections.Counter((r[tag],r['res512']) for r in comp))
 return comp
def panel(comp):
 d=ds();rr=[r for r in d.rows if r['role'] in ('primary','challenge','external')]
 a={tag:np.load(dest/(tag+'_128.npz')) for tag in tags}
 for v in a.values():assert [r['id'] for r in rr]==list(v['ids'])
 by={tag:v['pred'] for tag,v in a.items()}
 w=100;h=130
 f=ImageFont.truetype('arialbd.ttf',13)
 canvas=Image.new('RGB',(3*(w*5+10),h*39+46),'#0d222b');dr=ImageDraw.Draw(canvas)
 for i in range(3):
  for j,txt in enumerate(['Reference','Encoder','All95','New 256','New 512']):dr.text((i*510+j*w+4,11),txt,font=f,fill='white')
 ix=0
 for j,r in enumerate(rr):
  if r['label']!='Blast':continue
  xx,y=d.pair(r);aa,_=label(np.asarray(y.resize((128,128),Image.Resampling.NEAREST))>127,np.ones((3,3)))
  for v in (item for item in comp if item['id']==r['id']):
   ref=aa==int(v['region']);u,b=np.where(ref);assert int(ref.sum())==int(v['area'])
   side=max(18,max(np.ptp(b),np.ptp(u))+9);x=max(0,min(128-side,int((b.min()+b.max()-side)/2)));t=max(0,min(128-side,int((u.min()+u.max()-side)/2)))
   patch=xx.crop((round(x*xx.width/128),round(t*xx.height/128),round((x+side)*xx.width/128),round((t+side)*xx.height/128))).resize((w-2,w-2))
   x0=ix%3*510+3;y0=ix//3*h+40
   dr.text((x0,y0),f"{ix+1:03}    {Path(r['id']).stem}    /    #{v['region']}    /    {v['area']} px",font=f,fill='white')
   for col,k in enumerate(['reference']+tags):
    z=ref if col==0 else by[k][j];im=np.array(patch)
    m=np.asarray(Image.fromarray(z[t:t+side,x:x+side]).resize((w-2,w-2),Image.Resampling.NEAREST))
    im[m^binary_erosion(m)]=([25,234,245] if col==0 else ([115,255,100] if v[k] else [255,57,132]))
    canvas.paste(Image.fromarray(im),(x0+col*w,y0+20))
   ix+=1
 assert ix==116
 canvas.save(dest/'same_116.jpg',quality=94,subsampling=0)
def secondary():
 orig=read(out/'05_Benchmark/photo_screen_details.csv')
 stats=[];ref={r['id']:r['source_label'] for r in orig if r['method']=='encoder'}
 for tag in tags:
  g=[r for r in orig if r['method']==tag] if tag in tags[:2] else read(dest/(tag+'_screen.csv'))
  assert {r['id']:r['source_label'] for r in g}==ref and len(g)==894
  for k in ['Blast','Healthy']:
   w=[r for r in g if r['source_label']==k];hit=sum(int(r['flag']) for r in w)
   stats.append(dict(method=tag,label=k,n=len(w),flagged=hit,frac=hit/len(w)))
 save(dest/'screen_summary.csv',stats);print([(r['method'],r['label'],r['flagged']) for r in stats])
if __name__=='__main__':
 if 'screen' in sys.argv:secondary()
 else:panel(collect())
