from additional21 import *
from scipy.ndimage import label
from PIL import ImageDraw,ImageFont
import html,base64,re
gallery=dest/'Review';gallery.mkdir(exist_ok=True)
def encode(img):
 f=io.BytesIO();img.save(f,format='PNG');return 'data:image/png;base64,'+base64.b64encode(f.getvalue()).decode()
def pack(mask):return base64.b64encode(np.packbits(mask.ravel(),bitorder='little')).decode()
def make():
 d=s.ds();rr=[r for r in d.rows if r['role'] in ('primary','challenge','external')]
 ids=[r['id'] for r in rr]
 stacks={(k,n):load_mask(k,n)[1] for k in arms for n in (128,512)}
 stats={(r['model'],r['id'],int(r['grid'])):r for r in read(dest/'per_image.csv')}
 changes=read(dest/'identities.csv')
 shots=[];data={}
 for j,row in enumerate(rr):
  uid=row['id'];im,y=d.pair(row)
  v=dict(photo=encode(im.convert('RGB').resize((512,512),Image.Resampling.BICUBIC)),label=row['label'],role=row['role'])
  for n in (128,512):
   gt=np.asarray(y.resize((n,n),Image.Resampling.NEAREST))>127
   refs,count=label(gt,np.ones((3,3)))
   centers={str(i):[float(axis.mean()+.5)/n for axis in np.where(refs==i)[::-1]] for i in range(1,count+1)}
   w=dict(gt=pack(gt),centers=centers)
   for k in arms:
    m=stats[k,uid,n]
    deltas=[q for q in changes if q['id']==uid and q['model']==k and int(q['grid'])==n]
    events=[('#'+q['region']+' '+q['band']+' '+q['change']) for q in deltas]
    p=stacks[k,n][j]
    w[k]=dict(mask=pack(p),changes=', '.join(events),stats=[int(m[x]) for x in ('matched','unmatched','splits','merges','holes','lost_pixels','new_pixels','extra_added')])
    if k in ('Both','Tile'):
     for q in deltas:
      shots.append((0 if k=='Both' else 1,0 if q['band']=='tiny' else 1,0 if q['change']=='gained' else 1,uid,k,n,q['region'],q['band']+' '+q['change']))
     if not deltas and (int(m['extra_added']) or int(m['new_pixels'])):
      yy,xx=np.where(p&~stacks[primary,n][j])
      if len(yy):centers['add']=[float(xx[0]+.5)/n,float(yy[0]+.5)/n]
      shots.append((0 if k=='Both' else 1,2,0,uid,k,n,'add','addition'))
   v[n]=w
  data[uid]=v
 template=(ref.study/'Benchmark/review_template.html').read_text(encoding='utf-8-sig')
 template=template.replace('Multiscale review','Supplementary challenge').replace('Where the candidate helped and failed','Review lesion matches').replace('Panels show the reference, A_filtered, combined and a selected rule. Changes are measured against A_filtered in the pixel view.', 'Compare the reference, joint_veto, Tile alone and a selected method. Pixel changes are measured against joint_veto.')
 template=template.replace('A_filtered','joint_veto').replace('Combined','Tile').replace("'combined'","'Tile'").replace('w.combined.','w.Tile.').replace("'Against combined · '+(w[k].other||'No changed matches')+'   |   Against joint_veto · '","'Against joint_veto · '").replace("+s[6]+' added'", "+s[6]+' added · '+s[7]+' added outside reference'")
 buttons=[];picked=set();first=None
 for _,__,___,uid,k,n,region,event in sorted(shots):
  if (uid,n,region) in picked or len(picked)>=24:continue
  picked.add((uid,n,region));js=f"choose('{uid}','{k}',{n},'{region}')"
  buttons.append(f'<button onclick="{js}">{html.escape(uid)} · {n} · {event} {region if region!="add" else ""}</button>')
  if not first:first=js
 template=re.sub('<div id="examples">.*?</div>',lambda m:'<div id="examples">'+''.join(buttons)+'</div>',template,flags=re.S)
 template=template.replace("choose('PS77','joint',512,'22')",first or "choose('PS77','Both',512,null)")
 template=template.replace('__PAYLOAD__',json.dumps(data,separators=(',',':'))).replace('__MODES__',json.dumps(['Both','Persistence','Tile']))
 assert template.count('data:image/png')==48 and 'combined' not in template and 'A_filtered' not in template and 'w[k].other' not in template
 for j,uid in enumerate(ids):
  for k in arms:
   for n in (128,512):
    p=np.unpackbits(np.frombuffer(base64.b64decode(data[uid][n][k]['mask']),dtype=np.uint8),bitorder='little').reshape(n,n)
    assert np.array_equal(stacks[k,n][j],p)
 (gallery/'Masks.html').write_text(template,encoding='utf8')
 print('Mask gallery checked',len(ids)*8,len(buttons),flush=True)
def images():
 d=read(dest/'photos.csv')+read(dest/'archive_photos.csv')
 targets=[r for r in d if int(r['veto'])]
 if not targets:
  seen=set()
  for r in d:
   key=(r['group'],r['label'],r['reason'])
   if r['flag']=='1' and key not in seen:targets.append(r);seen.add(key)
 tabs=[];screens={r['id']:i for i,r in enumerate(s.data('screen')[0])};cache={}
 archive={r['id']:r for r in read(prev.parent/'Data/manifest.csv')}
 for r in targets:
  uid=r['id'];g=r['group']
  if g=='archive':
   im=s.read_rgb(prev.parent/'Data'/archive[uid]['path'])
   a=np.load(prev/'Cache'/(uid+'.npz'))['a']
  else:
   if g not in cache:cache[g]=source(g)
   ids,load,_,arr,*_=cache[g];j=ids.index(uid)
   im=load(j);a=arr[j]
  thumb=im.copy();thumb.thumbnail((620,485),Image.Resampling.LANCZOS)
  board=Image.new('RGB',(1330,655),'#f4f6f2');draw=ImageDraw.Draw(board)
  def text(x,y,t,sz):draw.text((x,y),str(t),font=ImageFont.truetype(os.environ['WINDIR']+'/Fonts/segoeuib.ttf',sz),fill='#174035')
  text(22,15,uid+'   /   '+r['label']+'   /   '+g,24)
  text(22,55,'Full native frame',18);text(676,55,'Pink shows raw A response at 0.90, before cleanup',18)
  board.paste(thumb,(333-thumb.width//2,332-thumb.height//2))
  rgb=np.asarray(thumb).copy();hot=np.asarray(Image.fromarray((a>=.90).astype('uint8')).resize(thumb.size,Image.Resampling.NEAREST))>0
  rgb[hot]=(.2*rgb[hot]+.8*np.array([255,60,127])).astype('uint8');board.paste(Image.fromarray(rgb),(998-thumb.width//2,332-thumb.height//2))
  decision='Vetoed' if int(r['veto']) else 'Retained'
  desc=f"{decision}   /   {r['reason']}   /   score {r['score']}"
  text(22,593,desc,18)
  name='case_'+str(len(tabs)+1).zfill(3)+'.jpg';board.save(gallery/name,quality=95)
  tabs.append(f'<article><a href="{name}"><img loading="lazy" src="{name}" alt="{uid}"></a><p>{uid} · {html.escape(desc)}</p></article>')
 page='''<!doctype html><html><meta charset="utf-8"><title>Persistence review</title><style>body{background:#f4f6f2;color:#173830;font:16px/1.5 Segoe UI,sans-serif;max-width:1420px;margin:24px auto;padding:0 24px}section{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(530px,100%),1fr));gap:15px}article{padding:10px;background:white;border-radius:10px}img{width:100%}</style><h1>Persistence decisions</h1><p>Photo labels cannot establish the location or identity of any lesion. Select a picture for a larger view. Pink shows the first model's raw response.</p>'''
 page+=('<p>Every vetoed photo appears below.</p>' if any(int(r['veto']) for r in d) else '<p>No vetoes. One example per stopping rule, label and cohort is shown.</p>')
 (gallery/'Persistence.html').write_text(page+'<section>'+''.join(tabs)+'</section></html>',encoding='utf8')
 print('Photo review',len(tabs))
if __name__=='__main__':make();images()
