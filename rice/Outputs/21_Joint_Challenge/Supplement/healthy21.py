"""All healthy-label alerts, using true 128 alert evidence and direct native paths."""
from additional21 import *
from PIL import ImageDraw,ImageFont
from urllib.parse import quote,unquote
from scipy import ndimage as nd
import html,re
def make():
 p=dest/'Review';folder=p/'Healthy';folder.mkdir(exist_ok=True)
 rr=read(dest/'photos.csv')
 rows=[r for r in rr if r['group']=='screen' and r['label']=='Healthy' and int(r['Both'])]
 assert len(rows)==108
 fusion,_=s.runner()
 ids,load,_,a,c,_,_=source('screen')
 inputs=s.data('screen')[0]
 def one(r):
  uid=r['id'];j=ids.index(uid);im=load(j)
  assert s.digest(im)==r['rgb_sha']
  base=fusion.candidate.filtered(a[j],c[j],im,128)[0]
  lab,count=label(base,conn);areas=np.bincount(lab.ravel())[1:]
  peak=int(areas.argmax()+1);assert areas[peak-1]>=8
  y,x=nd.center_of_mass(lab==peak)
  left=max(0,min(88,int(x)-20));top=max(0,min(88,int(y)-20))
  box=(4*left,4*top,4*(left+40),4*(top+40))
  frame=im.resize((512,512),Image.Resampling.LANCZOS)
  patch=frame.crop(box).resize((460,460),Image.Resampling.BICUBIC)
  orig=im.copy();orig.thumbnail((460,460),Image.Resampling.LANCZOS)
  draw=ImageDraw.Draw(orig)
  draw.rectangle(tuple(round(k*(orig.width if i%2==0 else orig.height)/512) for i,k in enumerate(box)),outline='#f8dd58',width=3)
  rgb=np.asarray(patch).astype('float32')
  core=np.asarray(Image.fromarray((a[j]>=.9)).crop(box).resize((460,460),Image.Resampling.NEAREST))
  trig=np.asarray(Image.fromarray(base).resize((512,512),Image.Resampling.NEAREST).crop(box).resize((460,460),Image.Resampling.NEAREST))
  marked=rgb*.73
  marked[core]=.20*marked[core]+.80*np.array([254,87,117])
  edge=trig&~nd.binary_erosion(trig,iterations=3)
  marked[edge]=[47,246,235]
  canvas=Image.new('RGB',(1400,460),'#e6ede5')
  canvas.paste(orig,((460-orig.width)//2,(460-orig.height)//2));canvas.paste(patch,(470,0));canvas.paste(Image.fromarray(marked.astype('uint8')),(940,0))
  fname='Healthy/'+uid+'.jpg';canvas.save(p/fname,quality=93)
  src=out/'02_Sources/JournalData'/inputs[j]['path'];assert src.is_file()
  href=quote(os.path.relpath(src,p).replace('\\','/'))
  rep=float(r['repeat_fraction']);both=float(r['both_fraction'])
  return f'''<article id="{uid}" data-repeat="{rep:.8f}" data-both="{both:.8f}"><header><strong>{uid}</strong><a href="{href}" target="_blank" rel="noopener">Open original</a></header><a href="{fname}" target="_blank"><img width="1400" height="460" loading="lazy" src="{fname}" alt="{uid}. Full frame, close-up and evidence."></a><footer>Largest region {areas[peak-1]} px · Either view {rep:.1%} · Both views {both:.1%}</footer></article>'''
 with ThreadPoolExecutor(3) as pool:cards=list(pool.map(one,rows))
 top='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>108 healthy-label alerts</title><style>
 *{box-sizing:border-box}body{background:#f1f5ef;color:#123e32;font:16px/1.55 'Segoe UI',sans-serif;margin:22px auto;max-width:1700px;padding:0 clamp(10px,3vw,45px)}h1{font-size:clamp(27px,3.2vw,44px);margin:4px 0 8px;letter-spacing:-.04em}p{max-width:86ch}a{color:#066253;text-decoration-thickness:1px;text-underline-offset:3px}nav,header,footer{display:flex;align-items:center;gap:12px;flex-wrap:wrap}nav{position:sticky;top:0;background:#f1f5ef;padding:12px 0}input,select{padding:9px;font:inherit;border:1px solid #b7cabe;border-radius:5px;background:white;color:#143d2f}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(640px,100%),1fr));gap:16px}article{background:white;padding:12px;border-radius:10px;scroll-margin-top:100px}header{justify-content:space-between;margin:0 0 10px}img{width:100%;height:auto}footer{font-size:14px;color:#3c544d}</style><small>RIFAT SCREEN · SUPPLEMENTARY CHECK</small><h1>108 healthy-label alerts</h1><p>All of these photographs still triggered a blast alert. The dataset provides a label for each photograph and no lesion outlines. Opening a photo does not change the model or the record.</p>
 <p>From left to right, the yellow box marks the inspected region, the middle panel shows the model crop and the last panel shows evidence. Pink marks raw A at 0.90. Cyan outlines the filtered 128-grid trigger before spatial refinement. The crop centers on the largest trigger region. Select the contact sheet to enlarge or open the complete original.</p>
 <p>Percentages show how much of the entire original response repeated nearby in either or both shifted views. The rule keeps a photo if any location repeats in either view. Repetition measures stability alone.</p>
 <nav><input id="search" aria-label="Filter by photo ID" placeholder="Filter by ID"><select id="sort" aria-label="Sort by"><option value="">Photo ID</option><option value="both">Least repeated in both</option><option value="repeat">Least repeated in either</option></select><b id="shown">108 / 108</b></nav><main>'''
 end='''</main><script>const box=document.querySelector('main'),items=[...box.children],query=document.getElementById('search'),pick=document.getElementById('sort');function update(){let n=0;const key=pick.value;items.sort((a,b)=>(key?Number(a.dataset[key])-Number(b.dataset[key]):0)||a.id.localeCompare(b.id));for(let x of items){x.hidden=!x.id.toLowerCase().includes(query.value.toLowerCase().trim());n+=!x.hidden;box.append(x)}document.getElementById('shown').textContent=n+' / 108'}query.oninput=pick.onchange=update;update()</script></html>'''
 doc=top+''.join(cards)+end
 for path in re.findall(r'(?:src|href)="([^"]+)"',doc):assert (p/unquote(path)).is_file(),path
 (p/'Healthy.html').write_text(doc,encoding='utf-8')
 print(len(cards),'full source links and evidence previews')
if __name__=='__main__':make()
