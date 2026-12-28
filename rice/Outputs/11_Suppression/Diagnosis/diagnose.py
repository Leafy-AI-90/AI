from pathlib import Path
import numpy as np,csv,json,hashlib
from collections import Counter
from scipy.ndimage import label,binary_dilation
from PIL import Image,ImageDraw,ImageFont
out=Path(__file__).resolve().parent
root=out.parents[1];src=root/'02_Sources/JournalData';maps=root/'10_Round2/Maps'
def read(file):return list(csv.DictReader(open(file,encoding='utf-8-sig')))
def save(file,data):
 with open(out/file,'w',newline='',encoding='utf8') as f:
  w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
o,c=[np.load(maps/(k+'_screen.npy'),mmap_mode='r') for k in ['res512','res256']]
ids=json.loads((maps/'res512_screen.json').read_text())['ids']
assert ids==json.loads((maps/'res256_screen.json').read_text())['ids']
refs=[r for r in read(root/'10_Round2/Benchmark/guard_control.csv') if r['group']=='screen']
photos=[r for r in read(root/'05_Benchmark/photo_screen_details.csv') if r['method']=='encoder']
assert ids==[r['id'] for r in refs]==[r['id'] for r in photos] and len(ids)==894
allrows=[];rois=[]
for j,uid in enumerate(ids):
 q=o[j];s=c[j];a,n=label(q>=.90,np.ones((3,3)))
 areas=np.bincount(a.ravel(),minlength=n+1)[1:]
 largest=int(areas.max(initial=0));base=largest>=8
 region=a==areas.argmax()+1 if n else a>0
 sa=s.max()>=.50;sb=q.max()>=.99;fire=base and (sa or sb)
 assert int(fire)==int(refs[j]['without_new'])
 y,x=np.where(region);border=min(x.min(),y.min(),127-x.max(),127-y.max()) if n else -1
 row=dict(id=uid,source_label=photos[j]['source_label'],path=photos[j]['path'],raw=int(base),flag=int(fire),gate='both' if sa and sb else 'context' if sa else 'override' if sb else 'blocked',peak512=float(q.max()),peak256=float(s.max()),largest_px=largest,total_px=int(areas.sum()),components8=int((areas>=8).sum()),border_px=int(border),x=int(x.mean()) if n else -1,y=int(y.mean()) if n else -1,w=int(np.ptp(x)+1) if n else 0,h=int(np.ptp(y)+1) if n else 0,local_peak256=float(s[region].max(initial=0)),local_peak512=float(q[region].max(initial=0)),context_at_largest=int(region.flat[s.argmax()]),number='')
 if fire and row['source_label']=='Healthy':
  row['number']=len(rois)+1;rois.append((row,q))
 allrows.append(row)
assert len(rois)==123
save('gate.csv',allrows)
for cl in ['Healthy','Blast']:
 g=[r for r in allrows if r['flag'] and r['source_label']==cl]
 print(cl,len(g),Counter(r['gate'] for r in g),'no local',sum(r['local_peak256']<.5 for r in g),'border',sum(r['border_px']<=2 for r in g),'median size',np.median([r['largest_px'] for r in g]),'med peak',np.median([r['peak512'] for r in g]),flush=True)
for k in range(0,123,24):
 sheet=Image.new('RGB',(4*365,6*146),'#142232');dr=ImageDraw.Draw(sheet);ft=ImageFont.truetype('arialbd.ttf',13)
 for i,(r,q) in enumerate(rois[k:k+24]):
  ix=i%4*365;iy=i//4*146
  with Image.open(src/r['path']) as photo:
   photo.draft('RGB',(480,480));img=photo.convert('RGB').resize((640,640))
  side=max(20,min(128,int(max(r['w'],r['h'])*1.7)));x=max(0,min(128-side,r['x']-side//2));y=max(0,min(128-side,r['y']-side//2))
  crop=img.crop((x*5,y*5,(x+side)*5,(y+side)*5)).resize((120,120))
  target=np.asarray(Image.fromarray((q>=.90)[y:y+side,x:x+side]).resize((120,120),Image.Resampling.NEAREST))
  a=np.array(crop);a[binary_dilation(target)^target]=[0,255,252]
  sheet.paste(img.resize((120,120)),(ix,iy));sheet.paste(crop,(ix+120,iy));sheet.paste(Image.fromarray(a),(ix+240,iy))
  dr.rectangle([ix+x*120/128,iy+y*120/128,ix+(x+side)*120/128-1,iy+(y+side)*120/128-1],outline='#ff537a')
  dr.text((ix,iy+122),f"{r['number']:03}    {r['id']}    {r['largest_px']} px    {r['gate']}",font=ft)
 sheet.crop((0,0,1460,min(6,(123-k+3)//4)*146)).save(out/f'review_{k//24+1}.jpg',quality=94,subsampling=0)

