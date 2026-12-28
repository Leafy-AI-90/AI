"""Generate the local, interactive paired contour review. Never modifies source photos."""
from compare import here,results,predict,benchmark
import sys
from common15 import ds,np,Image,read,read_image,out,policy,label,maps
import json
sys.path[:0]=[str(here/'Healthy'),str(here/'Spatial')]
from PIL import Image
import io,base64
def url(im):
 f=io.BytesIO();im.save(f,format='PNG')
 return 'data:image/png;base64,'+base64.b64encode(f.getvalue()).decode()
def generate():
 d=ds();rows=[r for r in d.rows if r['role'] in ('primary','challenge','external')]
 ids=[r['id'] for r in rows]
 modes=['combined','spatial','suppress']
 masks={}
 for n in [128,512]:
  for name in ['A_filtered']+modes:
   z=np.load(results/'Masks'/f'{name}_{n}.npz')
   assert list(z['ids'])==ids
   masks[name,n]=z['pred']
 metrics={(r['model'],r['id'],int(r['grid'])):r for r in read(results/'per_image.csv')}
 pairs=read(results/'target_changes.csv')
 merges=read(results/'merge_pairs.csv')
 def centers(gt):
  comp,count=label(gt,np.ones((3,3)))
  return {str(i):[float(axis.mean()+.5)/len(gt) for axis in np.where(comp==i)[::-1]] for i in range(1,count+1)}
 def pack(mask):
  return base64.b64encode(np.packbits(mask.ravel(),bitorder='little').tobytes()).decode()
 data={}
 for j,r in enumerate(rows):
  uid=r['id'];im,t=d.pair(r)
  v=dict(photo=url(im.convert('RGB').resize((512,512),Image.Resampling.BICUBIC)),label=r['label'],role=r['role'])
  for n in (128,512):
   gt=np.asarray(t.resize((n,n),Image.Resampling.NEAREST))>127
   w=dict(gt=pack(gt),centers=centers(gt))
   for k in ['A_filtered']+modes:
    m=metrics[k,uid,n]
    changed=[('#'+r['region']+(' gained' if r['change']=='1' else ' lost')) for r in pairs if r['id']==uid and r['model']==k and r['grid']==str(n) and r['change']!='0']
    changed+=['new merge #'+r['first']+' and #'+r['second'] for r in merges if r['id']==uid and r['model']==k and r['grid']==str(n) and r['current']=='1' and r['previous']=='0']
    w[k]=dict(mask=pack(masks[k,n][j]),changes=', '.join(changed),stats=[int(m[q]) for q in ('matched','unmatched','splits','merges','holes','lost_pixels','new_pixels')])
   v[n]=w
  data[uid]=v
 rr=read(out/'09_Reviewed/Benchmark/res512_screen.csv')
 qq={(r['model'],r['id']):r for r in read(results/'photos.csv')}
 seq,a,c,b=maps('screen')
 assert seq==[r['id'] for r in rr]
 for uid in ('Healthy0058','Healthy0238'):
  j=seq.index(uid)
  im=read_image(out/'02_Sources/JournalData'/rr[j]['path'],'screen')
  v=dict(photo=url(im.convert('RGB').resize((512,512),Image.Resampling.BICUBIC)),label='Healthy',role='screen')
  for n in (128,512):
   pred=predict(im,a[j],c[j],b[j],n)
   nd,counts=policy.regions(pred['A_filtered'])
   coords=np.where(nd==(int(counts[1:].argmax())+1)) if len(counts)>1 else np.where(pred['A_filtered'])
   center=[float(axis.mean()+.5)/n if len(axis) else .5 for axis in coords[::-1]]
   w=dict(gt=pack(np.zeros((n,n),bool)),centers={'alert':center})
   for k,mask in pred.items():
    r=qq[k,uid];big=int(policy.regions(mask)[1][1:].max(initial=0))
    if n==128:assert big==int(r['largest']) and int(mask.sum())==int(r['pixels'])
    summary=('Alert' if r['flag']=='1' else 'No alert')+' · '+str(int(mask.sum()))+' predicted pixels at '+str(n)+' · largest at 128 = '+r['largest']
    w[k]=dict(mask=pack(mask),changes='',summary=summary,stats=[])
   v[n]=w
  data[uid]=v
 html=(here/'review_template.html').read_text(encoding='utf-8-sig')
 path=here/'Review';path.mkdir(exist_ok=True)
 text=html.replace('__PAYLOAD__',json.dumps(data,separators=(',',':'))).replace('__MODES__',json.dumps(modes))
 (path/'index.html').write_text(text,encoding='utf8')
 assert len(data)==50 and text.count('data:image/png')==50
 for n in [128,512]:
  for k in ['A_filtered']+modes:
   for j,uid in enumerate(ids):
    payload=base64.b64decode(data[uid][n][k]['mask'])
    assert np.packbits(masks[k,n][j].ravel(),bitorder='little').tobytes()==payload
 assert '7' in data['RB13'][512]['centers'] and '12' in data['PS79'][512]['centers']
 print('Review',len(data),len(text),flush=True)
if __name__=='__main__':generate()

