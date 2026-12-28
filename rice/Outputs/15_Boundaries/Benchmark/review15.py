"""Generate the local, interactive paired contour review. Never modifies source photos."""
from common15 import *
from PIL import Image
import io,base64
def url(im):
 f=io.BytesIO();im.save(f,format='PNG')
 return 'data:image/png;base64,'+base64.b64encode(f.getvalue()).decode()
def generate():
 d=ds();rows=[r for r in d.rows if r['role'] in ('primary','challenge','external')]
 ids=[r['id'] for r in rows]
 modes=['B_joint','A_full','B_filtered','A_recover','B_protected','B_bridge','B_edges','B_recover']
 masks={}
 for n in [128,512]:
  for name in ['A_filtered']+modes:
   z=np.load(here/'Masks'/f'{name}_{n}.npz')
   assert list(z['ids'])==ids
   masks[name,n]=z['pred']
 metrics={(r['model'],r['id'],int(r['grid'])):r for r in read(here/'per_image.csv')}
 pairs=read(here/'target_changes.csv')
 def pack(mask):
  return base64.b64encode(np.packbits(mask.ravel(),bitorder='little').tobytes()).decode()
 data={}
 for j,r in enumerate(rows):
  uid=r['id'];im,t=d.pair(r)
  v=dict(photo=url(im.convert('RGB').resize((512,512),Image.Resampling.BICUBIC)),label=r['label'],role=r['role'])
  for n in (128,512):
   gt=np.asarray(t.resize((n,n),Image.Resampling.NEAREST))>127
   w=dict(gt=pack(gt))
   for k in ['A_filtered']+modes:
    m=metrics[k,uid,n]
    changed=[('#'+r['region']+(' gained' if r['change']=='1' else ' lost')) for r in pairs if r['id']==uid and r['model']==k and r['grid']==str(n) and r['change']!='0']
    w[k]=dict(mask=pack(masks[k,n][j]),changes=', '.join(changed),stats=[int(m[q]) for q in ('matched','unmatched','splits','merges','holes','lost_pixels','new_pixels')])
   v[n]=w
  data[uid]=v
 html=(here/'review_template.html').read_text(encoding='utf-8-sig')
 path=here/'Review';path.mkdir(exist_ok=True)
 text=html.replace('__PAYLOAD__',json.dumps(data,separators=(',',':'))).replace('__MODES__',json.dumps(modes))
 (path/'index.html').write_text(text,encoding='utf8')
 assert len(data)==48 and text.count('data:image/png')==48
 print('Review',len(data),len(text),flush=True)
if __name__=='__main__':generate()

