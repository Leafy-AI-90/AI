"""Build one offline HTML page for people to accept, redraw or reject draft spot outlines."""

import argparse
import base64
import json
from pathlib import Path

import csv
import hashlib
import random

PAGE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Rice spot review</title>
<style>
body{font:16px/1.45 system-ui,sans-serif;margin:0;background:#f4f5f1;color:#1d2a20}
main{max-width:1060px;margin:auto;padding:16px}
h1{font-size:20px;margin:0 0 4px}p{margin:4px 0 12px}
.row{display:flex;gap:16px;flex-wrap:wrap}.row>div{flex:1 1 320px}
canvas{width:100%;border-radius:6px;background:#222;display:block;touch-action:manipulation}
button,input,select{font:inherit;padding:9px 13px;border-radius:6px;border:1px solid #8b998d;background:#fff;color:inherit}
button{cursor:pointer}button:focus-visible{outline:3px solid #1b6fd0}
.bar{display:flex;gap:8px;flex-wrap:wrap;margin:12px 0;align-items:center}
.on{background:#1f5c37;color:#fff;border-color:#1f5c37}
#save{background:#1f5c37;color:#fff}
</style></head><body><main>
<h1>Rice spot review</h1>
<p>Outline should cover dark spot and any pale centre, and leave out yellow ring. Left is zoomed spot, right is whole photo.</p>
<div class="bar"><label>Your name <input id="who" size="14"></label>
<label>Show <select id="show"><option value="all">all spots</option><option value="todo">not done yet</option><option value="extra">extra candidates</option><option value="uncertain">uncertain</option><option value="misplaced">misplaced</option><option value="redraw">needs redraw</option><option value="good">looks good</option></select></label>
<span id="info" aria-live="polite"></span></div>
<div class="row"><div><canvas id="z" width="640" height="640"></canvas></div><div><canvas id="f" width="640" height="640"></canvas></div></div>
<div class="bar" id="acts">
<button data-d="accept">Accept (A)</button><button data-d="reject">Not a spot (R)</button><button data-d="uncertain">Uncertain (U)</button>
<button id="draw">Redraw (D)</button><button id="undo">Undo point (Z)</button><button id="orig">Restore draft</button><button id="line">Hide outline (H)</button></div>
<div class="bar"><button id="prev">Back (&larr;)</button><button id="next">Next (&rarr;)</button><button id="save">Download results CSV</button></div>
<p id="tip"></p>
<p><small>Photos by Mohammad Mehedi Hasan Munna et al., RiceLeafDiseaseBD v3, doi.org/10.17632/86s4jzj2m4.3, CC BY 4.0, resized. Progress stays in this browser, so download CSV before closing.</small></p>
</main><script>
const S=__SPOTS__,P=__PHOTOS__,N=384,$=i=>document.getElementById(i);
let R={},i=0,drawing=false,pts=[],hide=false;
try{const o=JSON.parse(localStorage.riceReview__VERSION__||'{}');R=o.R||{};$('who').value=o.who||''}catch(e){}
const keep=()=>{try{localStorage.riceReview__VERSION__=JSON.stringify({R,who:$('who').value})}catch(e){}};
const key=s=>s.id+'_'+s.line,img={};for(const k in P){img[k]=new Image();img[k].onload=()=>paint();img[k].src='data:image/png;base64,'+P[k]}
const list=()=>{const v=$('show').value;return S.filter(s=>v=='all'||(v=='todo'?!R[key(s)]:s.check==v))};
const view=s=>{const[x,y,w,h]=s.box.map(t=>t*N),r=Math.max(w,h)*.5+10;return{x:x-r,y:y-r,k:640/(2*r)}};
const poly=s=>{const r=R[key(s)];return drawing?pts:(r&&r.poly)||s.poly};
function trace(c,p,v,shut,col){if(!p.length)return;c.beginPath();for(let j=0;j<p.length;j+=2)c.lineTo((p[j]+.5-v.x)*v.k,(p[j+1]+.5-v.y)*v.k);if(shut)c.closePath();c.strokeStyle=col;c.lineWidth=2;c.stroke()}
function paint(){const L=list(),z=$('z').getContext('2d'),f=$('f').getContext('2d');z.clearRect(0,0,640,640);f.clearRect(0,0,640,640);
if(!L.length){$('tip').textContent='Download results CSV to save progress.';$('info').textContent='No spots in this list';return}i=Math.min(Math.max(i,0),L.length-1);
const s=L[i],m=img[s.id],v=view(s),r=R[key(s)];z.imageSmoothingQuality='high';
if(m.complete){z.drawImage(m,-v.x*v.k,-v.y*v.k,N*v.k,N*v.k);f.drawImage(m,0,0,640,640)}
const p=poly(s);if(!hide){trace(z,p,v,!drawing,'#ff00e0');if(drawing)for(let j=0;j<p.length;j+=2){z.fillStyle='#fff';z.fillRect((p[j]+.5-v.x)*v.k-3,(p[j+1]+.5-v.y)*v.k-3,6,6)}}
const b=s.box.map(t=>t*640);f.strokeStyle='#ffe100';f.lineWidth=2;f.strokeRect(b[0]-b[2]/2-4,b[1]-b[3]/2-4,b[2]+8,b[3]+8);
$('info').textContent=`${i+1} of ${L.length}   ${s.id} spot ${s.line}   AI check: ${s.check}   Yours: ${r?r.d:'none'}   Done ${Object.keys(R).length} of ${S.length}`;
document.querySelectorAll('[data-d]').forEach(e=>e.className=r&&r.d==e.dataset.d?'on':'');$('draw').className=drawing?'on':'';$('draw').textContent=drawing?'Finish outline (D)':'Redraw (D)';
$('tip').textContent=drawing?'Click around edge of spot on left picture, then press Finish outline.':(s.note||'')}
function decide(d,po){const s=list()[i];if(!s)return;if(!$('who').value.trim()){$('tip').textContent='Enter your name first.';$('who').focus();return}
if(drawing&&!po){$('tip').textContent='Finish outline or restore draft first.';return}
if(d=='accept'&&s.check=='misplaced'){ $('tip').textContent='Box outside leaf. Reject or mark uncertain.';return}
const old=R[key(s)];R[key(s)]={d,poly:po||(old&&old.poly)||null};drawing=false;keep();if($('show').value!='todo')i++;paint()}
function move(n){drawing=false;i+=n;paint()}
function draw(){if(!drawing){if(!list()[i])return;drawing=true;pts=[];hide=false;paint();return}if(pts.length<6){$('tip').textContent='Add at least 3 points.';return}decide('redrawn',pts.slice())}
$('z').onclick=e=>{if(!drawing)return;const q=$('z').getBoundingClientRect(),v=view(list()[i]);const c=t=>Math.min(N-1,Math.max(0,Math.round(t*10)/10));pts.push(c((e.clientX-q.left)/q.width*640/v.k+v.x-.5),c((e.clientY-q.top)/q.height*640/v.k+v.y-.5));paint()};
const undo=()=>{pts.splice(-2);paint()},flip=()=>{hide=!hide;$('line').textContent=hide?'Show outline (H)':'Hide outline (H)';paint()};
document.querySelectorAll('[data-d]').forEach(e=>e.onclick=()=>decide(e.dataset.d));$('draw').onclick=draw;$('undo').onclick=undo;$('line').onclick=flip;$('orig').onclick=()=>{const s=list()[i];if(s){delete R[key(s)];drawing=false;keep();paint()}};
$('prev').onclick=()=>move(-1);$('next').onclick=()=>move(1);$('show').onchange=()=>{i=0;drawing=false;paint()};$('who').onchange=keep;
onkeydown=e=>{if(/INPUT|SELECT/.test(e.target.tagName)||e.ctrlKey||e.metaKey)return;const k=e.key.toLowerCase(),a={a:()=>decide('accept'),r:()=>decide('reject'),u:()=>decide('uncertain'),d:draw,z:undo,h:flip,arrowleft:()=>move(-1),arrowright:()=>move(1)}[k];if(a){e.preventDefault();a()}};
$('save').onclick=()=>{const q=t=>'"'+String(t).replace(/"/g,'""')+'"',o=['id,box_line,box,polygon,ai_check,decision,reviewer'];
for(const s of S){const r=R[key(s)];o.push([s.id,s.line,q(JSON.stringify(s.box)),q(JSON.stringify((r&&r.poly)||s.poly)),s.check,r?r.d:'pending',q(r?$('who').value:'')].join(','))}
const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([o.join('\n')],{type:'text/csv'}));a.download='__OUTPUT__.csv';a.click()};
paint();
</script></body></html>"""


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("spots", type=Path)
    p.add_argument("photos", type=Path, help="folder of ID.png photos")
    p.add_argument("out", type=Path)
    p.add_argument("--extras", type=Path, help="Append extra spots using line 1000 + spot")
    p.add_argument("--sample", type=int, help="Independent random subset without check labels")
    p.add_argument("--manifest", type=Path, help="Expected review PNG hashes")
    args = p.parse_args()
    with args.spots.open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    if any(r.get("decision", "pending") != "pending" for r in rows):
        p.error("Use original pending input only. Keep human exports separately.")
    spots = [dict(id=r["id"], line=int(r["box_line"]), box=json.loads(r["box"]),
                  poly=json.loads(r["polygon"]), check=r["ai_check"], note=r.get("note", ""))
             for r in rows]
    if args.sample:
        spots = random.Random(20261226).sample(
            [s for s in spots if s["check"] != "misplaced"], args.sample)
        for s in spots:
            s.update(check="independent", note="")
    if args.extras:
        with args.extras.open(encoding="utf8") as f:
            for r in csv.DictReader(f):
                poly = json.loads(r["polygon"])
                x, y = poly[::2], poly[1::2]
                box = [(min(x)+max(x)+1)/768, (min(y)+max(y)+1)/768,
                       (max(x)-min(x)+1)/384, (max(y)-min(y)+1)/384]
                spots.append(dict(id=r["id"], line=1000+int(r["spot"]), box=box,
                                  poly=poly, check="extra", note="Extra candidate"))
    if len({(s["id"], s["line"]) for s in spots}) != len(spots):
        p.error("Duplicate photo and line")
    if args.manifest:
        with args.manifest.open(encoding="utf8") as f:
            hashes = {r["id"]: r["png_sha256"] for r in csv.DictReader(f)}
    photos = {}
    for name in sorted({s["id"] for s in spots}):
        data = (args.photos / f"{name}.png").read_bytes()
        if args.manifest and hashlib.sha256(data).hexdigest() != hashes.get(name):
            p.error(f"Review photo mismatch for {name}")
        photos[name] = base64.b64encode(data).decode()
    payload = json.dumps(spots).replace("<", r"\u003c")
    version = hashlib.sha256(payload.encode()).hexdigest()[:16]
    output = "rice_independent" if args.sample else "rice_spot_review"
    html = PAGE.replace("__VERSION__", version).replace("__OUTPUT__", output)
    html = html.replace("__SPOTS__", payload).replace("__PHOTOS__", json.dumps(photos))
    args.out.write_text(html, encoding="utf8")
    print(len(spots), "spots", len(photos), "photos", f"{len(html) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
