from diagnose import *
from PIL import ImageDraw,ImageFont
from scipy.ndimage import binary_erosion
def render():
 d=ds()
 from expansion import extend
 extend(d)
 rows=read(out/'small116.csv')
 pool=[r for r in d.rows if r['role'] in ['primary','external','challenge','fit'] and r['label']=='Blast']
 sizes=[]
 for r in pool:
  x,y=d.pair(r)
  q=dict(id=r['id'],role=r['role'],source=r['source'],w=x.width,h=x.height)
  for w in [128,256,512]:
   a,n=label(np.array(y.resize((w,w),Image.Resampling.NEAREST))>127,np.ones((3,3)))
   area=np.bincount(a.ravel())[1:]
   q['all'+str(w)]=n;q['small'+str(w)]=int((area<32*(w/128)**2).sum());q['tiny'+str(w)]=int((area<=4*(w/128)**2).sum())
  sizes.append(q)
 savecsv(out/'reference_scale.csv',sizes)
 for k in ['fit','benchmark']:
  rs=[r for r in sizes if (r['role']=='fit')==(k=='fit')]
  print(k,len(rs),sum(r['small128']>0 for r in rs),{f:sum(r[f] for r in rs) for f in rs[0] if f.startswith(('tiny','small','all'))})
 rs=[r for r in pool if r['role']!='fit']
 grid=Image.new('RGB',(4*332,29*137),'#142133');draw=ImageDraw.Draw(grid);font=ImageFont.truetype('arial.ttf',14)
 z=[np.load(root.parent/'05_Benchmark'/(tag+'.npz')) for tag in ['encoder','all95']]
 loc=0
 for r in rs:
  xx,yy=d.pair(r);a,n=label(np.array(yy.resize((128,128),Image.Resampling.NEAREST))>127,np.ones((3,3)))
  pp=[m['probability'][list(m['ids']).index(r['id'])]>=m['threshold'] for m in z]
  for v in [v for v in rows if v['id']==r['id'] and v['model']=='encoder']:
   j=int(v['region']);ref=a==j;u,b=np.where(ref)
   cx=int((b.min()+b.max())//2);cy=int((u.min()+u.max())//2)
   w=max(18,int(max(b.max()-b.min(),u.max()-u.min())+8));l=max(0,min(128-w,cx-w//2));t=max(0,min(128-w,cy-w//2))
   ix=loc%4*332;iy=loc//4*137
   crop=xx.crop(tuple(round(val*side/128) for val,side in zip([l,t,l+w,t+w],[xx.width,xx.height]*2))).resize((108,108))
   def mask(z):return np.asarray(Image.fromarray(z[t:t+w,l:l+w]).resize((108,108),Image.Resampling.NEAREST))
   for col,m in enumerate([ref,*pp]):
    im=np.array(crop);mark=mask(m)
    im[mark^binary_erosion(mark)]=[25,255,245] if col==0 else [255,60,158]
    grid.paste(Image.fromarray(im),(ix+col*109,iy+23))
   other=next(x for x in rows if x['id']==r['id'] and x['model']=='all95' and x['region']==v['region'])
   def stat(x):return 'hit' if int(x['matched']) else 'partial' if int(x['overlap']) else 'miss'
   draw.text((ix+2,iy+4),f"{loc+1:03d}  {Path(r['id']).stem} #{j}    {v['area']} px   {stat(v)} / {stat(other)}",font=font)
   loc+=1
 assert loc==116
 grid.save(out/'116_regions.jpg',quality=95,subsampling=0)
 grid.crop((0,0,1328,4*137)).save(out/'sample.jpg',quality=94)
if __name__=='__main__':render()
