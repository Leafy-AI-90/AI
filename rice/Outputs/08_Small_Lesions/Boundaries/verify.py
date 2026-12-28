"""Lead check on target-only review masks. No model loading or training."""
from pathlib import Path
from PIL import Image,ImageDraw
from collections import Counter
from scipy.ndimage import label
import csv, hashlib, os, numpy as np
here=Path(__file__).resolve().parent
root=here.parents[1]
def read(p):
 with open(p,encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def save(p,rows):
 with open(p,'w',encoding='utf-8',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rel(p):return Path(os.path.relpath(p,here)).as_posix()
def embed(im,xy,size):
 out=Image.new('L',(1000,1000));out.paste(im,xy);return out.resize(size,Image.Resampling.NEAREST)
def run(streams,write=False):
 source={r['id']:r for r in read(root/'04_Models/all95/checkpoint_coverage.csv') if r['status']=='fit' and int(r['selected_exposures'])>0}
 assert len(source)==95
 results=[]
 for s in streams:
  path=here/s/'manifest.csv';rr=read(path);count=len(rr)
  expected={k for k,v in source.items() if v['source']==s}
  assert count==len(expected) and set(r['id'] for r in rr)==expected
  for r in rr:
   uid=r['id'];prior=source[uid]
   assert r['status'] in ('draft','hold')
   p=(path.parent/r['image']).resolve()
   assert p.is_relative_to(root.resolve())
   w,h=Image.open(p).size
   assert sha(p)==prior['hash'],(uid,'image checksum')
   q=dict(id=uid,stream=s,status=r['status'],note=r['note'],image=rel(p),mask='',width=w,height=h,area=0,bbox_width=0,bbox_height=0,image_sha256=sha(p),mask_sha256='')
   for sz in [128,256,512,768,1024]:q['px_'+str(sz)]=''
   if r['status']=='draft' or r['mask']:
    pm=(path.parent/r['mask']).resolve()
    assert pm.is_relative_to(here.resolve())
    m=Image.open(pm)
    assert m.mode=='L' and m.size==(w,h)
    mask=np.asarray(m)
    assert set(np.unique(mask))=={0,255}
    l,t,x,y=m.getbbox()
    assert 0<l<x<w and 0<t<y<h,(uid,'touches border')
    assert label(mask[t:y,l:x]>0,np.ones((3,3)))[1]==1,(uid,'split')
    old_mark=Image.open(root/prior['mark']).convert('L')
    scope=Image.open(root/prior['valid_or_ignore']).convert('L')
    if s=='Rifat':
     import ast
     originals=read(root/'03_Annotations/Rifat/manifest.csv')
     xx,yy=ast.literal_eval(next(z['crop_xy'] for z in originals if z['id']==uid))
     old_mark,scope=[embed(z,(xx,yy),(w,h)) for z in (old_mark,scope)]
    old=np.asarray(old_mark)>0
    ok=np.asarray(scope)>0
    if prior['invert']=='1':ok=~ok
    assert old.shape==mask.shape==ok.shape and np.all(old<=ok)
    q.update(prior_interior=int(old.sum()),prior_inside_fraction=round(float(np.sum(old & (mask>0))/old.sum()),5),prior_negative_overlap=int(np.sum((mask>0)&ok&~old)))
    q.update(mask=rel(pm),area=int(np.count_nonzero(mask)),bbox_width=x-l,bbox_height=y-t,mask_sha256=sha(pm))
    for sz in [128,256,512,768,1024]:
     q['px_'+str(sz)]=int(np.count_nonzero(m.resize((sz,sz),Image.Resampling.NEAREST)))
   results.append(q)
 assert len(set(r['image_sha256'] for r in results))==len(results)
 print('Overlap warnings',[(r['id'],r['prior_negative_overlap'],r['prior_inside_fraction']) for r in results if r['prior_inside_fraction']<.85 or r['prior_negative_overlap']])
 print(Counter((r['stream'],r['status']) for r in results))
 draft=[r for r in results if r['status']=='draft']
 summary=[]
 for s in streams+['all']:
  group=[r for r in draft if s=='all' or r['stream']==s]
  for sz in [128,256,512,768,1024]:
   n=np.array([r['px_'+str(sz)] for r in group])
   summary.append(dict(stream=s,side_px=sz,drafts=len(group),vanish=int(sum(n==0)),under_8_px=int(sum(n<8)),under_32_px=int(sum(n<32)),median_area=float(np.median(n))))
   if s=='all':print(summary[-1])
 if write:
  save(here/'verification.csv',results)
  save(here/'resize_counts.csv',summary)
if __name__=='__main__':run(['Photos','Boxes','Rifat'],True)
