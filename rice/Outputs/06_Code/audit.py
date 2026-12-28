from data import *
from PIL import ImageDraw
from scipy.ndimage import binary_erosion
root=Path(__file__).resolve().parents[1]
out=root/'05_Benchmark'
mods=root/'04_Models'
def read(p):
 with open(p,encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def check():
 d=ds();rr=[r for r in d.rows if r['role'] in ('primary','challenge','external')]
 rows=read(out/'scores.csv');inputs=[];common=[];checks=[]
 y=np.stack([np.asarray(d.pair(r)[1].resize((128,128),Image.Resampling.NEAREST))>127 for r in rr])
 b=np.array([r['label']=='Blast' for r in rr])
 views={}
 for name in ['previous','head_only','encoder','with_annotations','all95']:
  p=mods/name;z=np.load(out/(name+'.npz'))
  assert list(z['ids'])==[r['id'] for r in rr]
  q=z['probability'];t=float(z['threshold'])
  lock=json.loads((p/'locked.json').read_text())
  if name=='previous':key=json.loads((p/'runtime.json').read_text())['sha256'];lock=lock['choice']
  else:key=lock['hash']
  assert digest((p/'model.safetensors').read_bytes())==key and t==lock['threshold']
  pred=q>=t;views[name]=pred
  rs=read(p/'training.csv') if name!='previous' else [r for r in read(p/'manifest.csv') if r['role']=='fit']
  inputs.append(set(r['id'] for r in rs));assert inputs[-1]==inputs[0] and len(inputs[-1])==164
  exposure=Counter()
  if (p/'exposures.csv').exists():
   exposure=Counter(r['id'] for r in read(p/'exposures.csv')[:int(lock['epoch'])*16])
   a=read(p/'additional.csv')
   for r in a:
    assert digest((root/r['mark']).read_bytes())==r['mask_sha']
    assert digest((root/r['valid_or_ignore']).read_bytes())==r['scope_sha']
    r['selected_exposures']=exposure[r['id']]
    if r['status']!='fit':assert exposure[r['id']]==0
   savecsv(p/'checkpoint_coverage.csv',a)
   assert len(exposure)==(95 if name=='all95' else 80)
  for thr in [t,.65,.8,.85]:
   pr=q>=thr
   for role in ['primary','challenge','external','all']:
    sub=b&np.array([r['role']==role or role=='all' for r in rr])
    j=(y[sub]&pr[sub]).sum()/(y[sub]|pr[sub]).sum()
    if thr==t:
     reported=float(next(r['IoU'] for r in rows if r['method']==name and r['partition']==role+'_Blast'))
     assert abs(reported-j)<1e-9
    common.append(dict(method=name,threshold=thr,partition=role,iou=j,brown_all=(pr[~b]&y[~b]).sum()/y[~b].sum()))
  checks.append(dict(method=name,sha256=key,epoch=lock['epoch'],threshold=t,partial_photos=len(exposure),fit=len(rs),dev_score=lock['score'],dev_iou=lock['iou'],dev_brown=lock['brown']))
 savecsv(out/'threshold_sensitivity.csv',list({(r['method'],r['threshold'],r['partition']):r for r in common}.values()))
 savecsv(out/'checks.csv',checks)
 print(checks[-1])
 # One complete contact sheet per partition. Same image repeated, no best-case selection.
 for role in ['primary','challenge','external']:
  ids=[i for i,r in enumerate(rr) if r['role']==role and b[i]]
  w=157;canvas=Image.new('RGB',(6*w,35+len(ids)*w),'#111827');draw=ImageDraw.Draw(canvas)
  for col,txt in enumerate(['Photo','Reference','Previous','Decoder only','Full fine-tune','All 95']):
   draw.text((col*w+7,9),txt,fill='#f3f5f8',font_size=15)
  for j,i in enumerate(ids):
   a=d.pair(rr[i])[0].resize((w-3,w-3));top=j*w+35
   for col,mask in enumerate([None,y[i],*[views[n][i] for n in ('previous','head_only','encoder','all95')]]):
    im=np.array(a)
    if mask is not None:
     m=np.asarray(Image.fromarray(mask).resize(a.size,Image.Resampling.NEAREST));c=np.array([0,255,255] if col==1 else [255,56,143])
     im[m]=im[m]*.67+c*.33;im[m^binary_erosion(m)]=c
    canvas.paste(Image.fromarray(im),(col*w,top))
   draw.rectangle((0,top,w-4,top+15),fill='#111827')
   draw.text((3,top),Path(rr[i]['id']).name,fill='white')
  canvas.save(root/'07_Previews'/(role+'_comparison.png'))
if __name__=='__main__':check()
