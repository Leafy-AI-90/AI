from derive import *
from scipy.ndimage import binary_closing
import sys
sys.path.insert(0,str(root/'10_Round2/Code'))
from policy import masks
rows=read(out/'all_screen_diagnostics.csv')
pairs=read(root/'11_Suppression/Benchmark/per_screen.csv')
for cl in ['Healthy','Blast']:
 a=[r for r in rows if r['source_label']==cl]
 g=[r for r in a if r['flag']=='1']
 print(cl,'total',len(a),'before',sum(int(r['raw']) for r in a),'after',len(g))
 for k in ['components8','largest_px','peak512','peak256','local_peak256','border_px','nearest_r']:
  print(k,np.round(np.percentile([float(r[k]) for r in g],[25,50,75]),4))
 print('same peak',sum(int(r['context_at_largest']) for r in g),'mult',sum(int(r['components8'])>1 for r in g),'8 to 15',sum(int(r['largest_px'])<=15 for r in g),'lower half',sum(int(r['y'])>=64 for r in g),'neardup',sum(float(r['nearest_r'])>=.98 for r in g))
print('Unique dimensions',len({(r['width'],r['height']) for r in rows if r['number']}))
maps=root/'10_Round2/Maps';o,c=[np.load(maps/(k+'_screen.npy'),mmap_mode='r') for k in ['res512','res256']]
details=[]
for j,row in enumerate(rows):
 if row['flag']!='1':continue
 guard=masks(o[j],o[j],c[j],128,['guard'])['guard']
 with Image.open(src/row['path']) as im:
  im.draft('RGB',(480,480));rgb=np.asarray(im.convert('RGB').resize((128,128),Image.Resampling.BICUBIC),dtype=np.int16)
 r,g,b=rgb.transpose(2,0,1)
 paper=(rgb.min(2)>=220)&(np.ptp(rgb,axis=2)<=24)
 obj=binary_closing(np.pad(~paper,1),np.ones((3,3)))[1:-1,1:-1]
 comp,n=label(obj,np.ones((3,3)))
 green=(g-b>=12)&(g>=r-10)&(g>25)&obj
 counts=np.bincount(comp[green],minlength=n+1)
 blade=(counts>=16)[comp]
 touches=binary_dilation(blade,np.ones((3,3)),iterations=2)
 pix=float((touches&guard).sum()/guard.sum())
 zz,_=label(guard,np.ones((3,3)));big=zz==(1+np.bincount(zz.ravel())[1:].argmax())
 details.append(dict(id=row['id'],label=row['source_label'],white_fraction=paper.mean(),blade_px=counts.max(initial=0),object_fraction=(obj&guard).sum()/guard.sum(),support_fraction=pix,largest_unsupported=int(not(touches&big).any()),largest_foreground=(obj&big).sum()/big.sum(),all_supported=int(bool(pix))))
save('object_diagnostics.csv',details)
for cl in ['Healthy','Blast']:
 g=[r for r in details if r['label']==cl]
 print(cl,'paper',len([r for r in g if r['white_fraction']>=.35]),'blade',len([r for r in g if r['white_fraction']>=.35 and r['blade_px']>=256]))
 print([r['id'] for r in g if r['white_fraction']>=.35 and r['blade_px']>=256 and r['largest_unsupported']][:20])
print([r for r in details if r['id'] in ('Healthy0134','Healthy0600')])

