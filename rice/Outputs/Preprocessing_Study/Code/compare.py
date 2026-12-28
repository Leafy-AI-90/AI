from figures import *
import base64,io
def jpeg(im):
 b=io.BytesIO();im.save(b,format='JPEG',quality=94,subsampling=0)
 return 'data:image/jpeg;base64,'+base64.b64encode(b.getvalue()).decode()
def makegallery():
 d=ds();rs=[r for r in d.rows if r['role'] in ('primary','external','challenge')]
 src=[]
 for key in ['Blast/BLAST2_031.JPG','PS77','PS78','PS80','RB11']:
  im,m=d.pair(next(r for r in rs if r['id']==key))
  src.append(dict(name=Path(key).stem,images=[jpeg(a) for a in plates(im)]))
 im=Image.open(o/'02_Sources/JournalData/Rifat/Healthy/HL_5.jpg');im.draft('RGB',(480,480))
 src.append(dict(name='Healthy 005',images=[jpeg(a) for a in plates(im.convert('RGB'))]))
 page="""<!doctype html><html lang="en"><meta charset="utf-8"><title>Rice leaf feature comparison</title>
 <meta name="viewport" content="width=device-width,initial-scale=1">
 <style>body{max-width:1160px;margin:25px auto;padding:0 16px;font:16px/1.5 system-ui;background:#101d2a;color:#e5f3fa}small{color:#99dcd6}h1{font-size:28px;margin:0}select{margin:8px 0;padding:9px;background:#233748;color:white;font:inherit;border:1px solid #416374;border-radius:6px;width:100%}.two{display:grid;grid-template-columns:1fr 1fr;gap:12px}.holder{overflow:hidden;position:relative;aspect-ratio:1/1;background:black;cursor:crosshair}.holder img{width:100%;display:block}input{vertical-align:middle}p{margin:.6em 0}b{color:#a8ece4}a{color:#a8ece4}</style>
 <small>LEAFY AI &nbsp; / &nbsp; PREPROCESSING STUDY</small><h1>Compare the same leaf</h1>
 <select id="which" aria-label="Photo"></select>
 <div class="two"><section><select id="left" aria-label="Left view"></select><div class="holder"><img id="l" alt="First processing view"></div><p id="d1"></p></section>
 <section><select id="right" aria-label="Right view"></select><div class="holder"><img id="r" alt="Second processing view"></div><p id="d2"></p></section></div>
 <label>Zoom <input type="range" id="z" min="1" max="5" step=".25" value="1"></label> Move over either image to inspect the same area on both sides.
 <p>These are measurements of the input image. A bright line may be a vein or a leaf edge. All feature variants also use the original RGB photograph.</p>
 <script>const data=IMAGES_HERE, labels=['A · RGB 256','B · RGB 512','C · CLAHE','D · Scharr','E · Lab','F · Black-hat','G · Scharr and black-hat'];
 const desc=['Smaller input on the same display size.','Larger input, with no extra colour or edge channel.','Contrast-limited histogram equalization of local lightness.','Brighter means a steeper local brightness change.','Red–green and yellow–blue information shown at constant lightness.','Dark detail relative to a 15 × 15 neighbourhood.','Two independent channels displayed as cyan edges and red dark detail.'];
 const el=id=>document.getElementById(id);
 data.forEach((r,i)=>el('which').add(new Option(r.name,i)));
 for(const id of ['left','right'])labels.forEach((r,i)=>el(id).add(new Option(r,i)));
 el('left').value=1;el('right').value=4;
 function view(){let v=data[el('which').value];for(let [key,img,txt] of [['left','l','d1'],['right','r','d2']]){let i=el(key).value;el(img).src=v.images[i];el(txt).textContent=desc[i]}}
 for(const id of ['which','left','right'])el(id).onchange=view;
 function zoom(x,y){for(let i of ['l','r']){el(i).style.transformOrigin=(x*100)+'% '+(y*100)+'%';el(i).style.transform='scale('+el('z').value+')'}}
 document.querySelectorAll('.holder').forEach(node=>node.onpointermove=e=>{let r=node.getBoundingClientRect();zoom((e.clientX-r.x)/r.width,(e.clientY-r.y)/r.height)});
 el('z').oninput=()=>zoom(.5,.5);view()</script></html>"""
 (root/'Compare.html').write_text(page.replace('IMAGES_HERE',json.dumps(src)),encoding='utf8')
if __name__=='__main__':makegallery()
