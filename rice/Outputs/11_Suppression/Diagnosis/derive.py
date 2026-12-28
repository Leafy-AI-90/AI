from pathlib import Path
from collections import Counter
import csv,json,numpy as np,hashlib
from PIL import Image
from scipy.ndimage import label,binary_dilation
out=Path(__file__).resolve().parent;root=out.parents[1];src=root/'02_Sources/JournalData'
def read(path):return list(csv.DictReader(open(path,encoding='utf-8-sig')))
def save(file,rows):
 with open(out/file,'w',newline='',encoding='utf-8') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
classes={'E':'Margin','T':'Tip','L':'Longitudinal','S':'Focal spot','A':'Pale surface','O':'Object-like','W':'Faint patch'}
def run():
 rows=read(out/'gate.csv');notes=(out/'visual_notes.txt').read_text(encoding='utf-8-sig').splitlines();assert len(notes)==123
 registry={r['id']:r for r in read(src/'images.csv')}
 o=np.load(root/'10_Round2/Maps/res512_screen.npy',mmap_mode='r')
 feats=[]
 for j,r in enumerate(rows):
  srcfile=src/r['path'];item=registry[r['id']];assert r['path']==item['path']
  if r['number']:assert hashlib.sha256(srcfile.read_bytes()).hexdigest()==item['sha256']
  with Image.open(srcfile) as im:
   size=im.size
   im.draft('RGB',(256,256));im=im.convert('RGB')
   f=np.asarray(im.convert('L').resize((32,32)),np.float32);f-=f.mean();feats.append(f/max(np.linalg.norm(f),1e-5))
   a=np.array(im.resize((128,128)),np.int16)
  neutral=(np.ptp(a,axis=2)<=24)&(a.mean(axis=2)>128)
  b,_=label(o[j]>=.9,np.ones((3,3)))
  m=b==1+np.bincount(b.ravel())[1:].argmax() if b.max()>0 else b>0
  assert int(m.sum())==int(r['largest_px'])
  nr=float((binary_dilation(neutral,np.ones((3,3)),iterations=2)&m).sum()/max(1,m.sum()))
  k='';note=''
  if r['number']:k,note=notes[int(r['number'])-1].split(' ',1)
  r.update(width=size[0],height=size[1],sha256=item['sha256'],neutral_near_fraction=round(nr,5),neutral_near=int(nr>0),neutral_background_fraction=round(float(neutral.mean()),5),visual_group=classes.get(k,''),observed_cue=note)
  if j%200==0:print(j,flush=True)
 feats=np.array(feats)
 scores=np.maximum.reduce([np.rot90(f,k,axes=(1,2)).reshape(len(f),1024)@feats.reshape(len(f),1024).T for f in [feats,feats.transpose(0,2,1)] for k in range(4)])
 np.fill_diagonal(scores,-1)
 for j,r in enumerate(rows):
  ix=scores[j].argmax()
  r.update(nearest_id=rows[ix]['id'],nearest_r=round(float(scores[j,ix]),5),record_source='Rifat')
 save('all_screen_diagnostics.csv',rows)
 rr=[r for r in rows if r['number']]
 save('healthy_alerts.csv',rr)
 assert len(rr)==123
 print('raw hash distinct',len({r['sha256'] for r in rows}),'all',len(rows))
 for cl in ['Healthy','Blast']:
  a=[r for r in rows if r['source_label']==cl and r['flag']=='1']
  print(cl,'alert',len(a),'neutral',sum(r['neutral_near'] for r in a),'near corr .98',sum(r['nearest_r']>=.98 for r in a),'context not locally supported',sum(float(r['local_peak256'])<.5 for r in a),'override not local',sum(r['gate']=='override' and float(r['local_peak512'])<.99 for r in a))
 print(Counter(r['visual_group'] for r in rr))
 for cat in classes.values():
  a=[r for r in rr if r['visual_group']==cat]
  print(cat,Counter(r['gate'] for r in a),'neutral',sum(r['neutral_near'] for r in a))
if __name__=='__main__':run()

