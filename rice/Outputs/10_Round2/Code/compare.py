from score import *
from PIL import ImageDraw,ImageFont
from scipy.ndimage import binary_erosion
H=R/'History'
names=dict(run01='B0 initial',previous='B0 expanded',head_only='Decoder only',encoder='Encoder + decoder',with_annotations='80 partial masks',all95='95 partial masks',res256='Reviewed 256',res512='Previous 512',update='Round 2 raw',clean='Round 2 cleaned',context='Context check',average='Mean of two 512s',verified='Verified regions',guard='Guard',old_filter='Previous + filter',mobile_generic='MobileNet generic')
def gather():
 def source(old,current):
  return read(H/(old+'.csv'))+read(H/('mobile_'+old+'.csv'))+read(B/(current+'.csv'))
 scores=source('comparison','new_scores');frags=source('fragments','new_fragments');screen=source('screen_summary','new_screen')
 assert len(scores)==len(frags)==len(screen)==32
 pairs=read(B/'paired_regions.csv');flags=read(B/'per_screen.csv')
 oldflags={r['id']:int(r['flag']) for r in flags if r['method']=='res512'}
 allrows=[];counts=[]
 for r in scores:
  if r['grid']!='128':continue
  k=r['model'];full=next(a for a in scores if a['model']==k and a['grid']=='512')
  s={v['label']:int(v['flagged']) for v in screen if v['method']==k}
  f=next(a for a in frags if a['tag']==k and a['grid']=='512')
  a=dict(model=k,small=int(r['small']),tiny=int(r['tiny']),healthy=s['Healthy'],blast=s['Blast'],native_small=int(full['small']),native_tiny=int(full['tiny']),native_unmatched=int(full['unmatched']),singletons=int(f['one']),unmatched_128=int(r['unmatched']),iou=float(r['pooled_iou']),brown=float(r['brown']),native_iou=float(full['pooled_iou']))
  for grid in ('128','512'):
   if k in variants:
    c=Counter((int(p['res512']),int(p[k])) for p in pairs if p['grid']==grid)
    assert c[1,1]+c[0,1]==a['small' if grid=='128' else 'native_small']
    counts.append(dict(model=k,group=grid+' small',retained=c[1,1],lost=c[1,0],gained=c[0,1],neither=c[0,0]))
    a['lost'+grid]=c[1,0]
   else:a['lost'+grid]=''
  if k in variants:
   for cl in ['Healthy','Blast']:
    c=Counter((oldflags[p['id']],int(p['flag'])) for p in flags if p['label']==cl and p['method']==k)
    counts.append(dict(model=k,group=cl,retained=c[1,1],lost=c[1,0],gained=c[0,1],neither=c[0,0]))
  a['eligible']=int(k in variants[:-1] and a['small']>=27 and a['tiny']>=2 and a['healthy']<136 and a['native_small']>=20 and a['native_unmatched']<1140)
  allrows.append(a)
 savecsv(B/'comparison.csv',allrows);savecsv(B/'paired_summary.csv',counts)
 savecsv(B/'both_grids.csv',scores);savecsv(B/'fragments_all.csv',frags);savecsv(B/'all_screen.csv',screen)
 for r in allrows:
  print(r['model'],*[r[k] for k in ('small','tiny','lost128','native_small','lost512','healthy','blast','native_unmatched','unmatched_128','eligible')])
 return allrows
def visual(tag):
 d=ds();rr=[r for r in d.rows if r['role'] in ('primary','external','challenge')]
 results={}
 for k in [tag,'res512','update']:
  for grid in (128,512):
   z=np.load((P if k=='res512' else B)/(k+'_'+str(grid)+'.npz'))
   assert [r['id'] for r in rr]==list(z['ids']);results[k,grid]=z['pred']
 rows=read(B/'paired_regions.csv')
 img=Image.new('RGB',(4*368,29*119+36),'#112733')
 dr=ImageDraw.Draw(img);ft=ImageFont.truetype('arialbd.ttf',13)
 for j in range(4):
  for n,txt in enumerate(['Reference','Prior 512','Updated','Selected']):dr.text((j*368+90*n+4,10),txt,font=ft,fill='#b9eccb')
 idx=0;demo=[]
 for j,r in enumerate(rr):
  if r['label']!='Blast':continue
  x,y=d.pair(r)
  ref=np.asarray(y.resize((128,128),Image.Resampling.NEAREST))>127
  a,_=label(ref,np.ones((3,3)))
  counts=[regions(results[k,512][j])[1] for k in ['res512','update',tag]]
  demo.append((len(counts[0])-len(counts[2]),j,x,y,[len(t)-1 for t in counts]))
  for s in [v for v in rows if v['grid']=='128' and v['id']==r['id']]:
   target=a==int(s['region']);yy,xx=np.where(target)
   side=int(max(18,max(np.ptp(xx),np.ptp(yy))+8));l=int(np.clip((max(xx)+min(xx)-side)//2,0,128-side));t=int(np.clip((max(yy)+min(yy)-side)//2,0,128-side))
   crop=x.crop(tuple(round(val*n/128) for val,n in zip((l,t,l+side,t+side),x.size*2))).resize((88,88))
   left=(idx%4)*368+4;top=(idx//4)*119+37
   dr.text((left,top),f"{idx+1:03d}   {Path(r['id']).stem}   #{s['region']}    {s['area']} px",font=ft,fill='white')
   for col,k in enumerate(['truth','res512','update',tag]):
    mask=target if col==0 else results[k,128][j]
    m=np.asarray(Image.fromarray(mask[t:t+side,l:l+side]).resize((88,88),Image.Resampling.NEAREST))
    im=np.array(crop);im[m^binary_erosion(m)]=[20,252,249] if col==0 else ([121,255,95] if int(s[k]) else [255,34,116])
    img.paste(Image.fromarray(im),(left+col*90,top+21))
   idx+=1
 assert idx==116
 img.save(B/'116.jpg',quality=94,subsampling=0)
 grid=Image.new('RGB',(1200,4*331),'#102532');dr=ImageDraw.Draw(grid)
 for n,(_,j,x,y,ns) in enumerate(sorted(demo,key=lambda v:-v[0])[:4]):
  for c,k in enumerate(['truth','res512','update',tag]):
   mask=np.asarray(y.resize((512,512),Image.Resampling.NEAREST))>127 if c==0 else results[k,512][j]
   im=np.array(x.resize((512,512)))
   im[mask^binary_erosion(mask)]=[40,253,252] if c==0 else [255,30,100]
   grid.paste(Image.fromarray(im).resize((298,298)),(c*300,n*331+29))
   title=Path(rr[j]['id']).stem+'    Reference' if c==0 else ['','Prior 512','Updated','Selected'][c]+f'    {ns[c-1]} components'
   dr.text((c*300+6,n*331+5),title,font=ft,fill='white')
 grid.save(B/'fragment_examples.jpg',quality=96,subsampling=0)
if __name__=='__main__':
 result=gather()
 if len(sys.argv)>1:visual(sys.argv[1])
