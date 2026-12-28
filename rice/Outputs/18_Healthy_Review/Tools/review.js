'use strict';
const $=id=>document.getElementById(id), all=batch.photos, byId=new Map(all.map(q=>[q.id,q])), key='leafy.healthy.v1:'+batch.hash, pageSize=48;
let data={},current=all[0]?.id,visible=all,idx=0,sheet=false,proposed=null,blocked=false,dirty=false;
let scale=1,px=0,py=0,drag=null,expanded=false;
const reasons={prior:'Prior image similarity needs checking.',similar:'Similar framing within the collection.',exposure:'Check exposure.'};
const flags=q=>Object.keys(reasons).filter(k=>q.notes.includes(reasons[k]));
const statusText=d=>d.leaf_only?'Leaf only':d.status;
const blank=()=>({status:'Pending',leaf_only:false,reviewer_notes:''});
const get=id=>data[id]||blank();
const active=()=>byId.get(current);
const note=s=>$('warning').textContent=s;
function warn(s){note(s);$('warning').hidden=!s}
function valid(row){
 if(!row||!['Approved','Rejected','Hold','Pending'].includes(row.status)||typeof row.reviewer_notes!=='string'||typeof row.leaf_only!=='boolean'||(row.leaf_only&&row.status!=='Hold'))throw Error('Invalid decision or notes.');
 return {status:row.status,leaf_only:row.leaf_only,reviewer_notes:row.reviewer_notes}
}
function restore(){
 try{
  const raw=localStorage.getItem(key);
  if(raw){
   const x=JSON.parse(raw),tmp={};
   for(const [id,record] of Object.entries(x.data)){if(!byId.has(id))throw Error();tmp[id]=valid(record)}
   data=tmp;if(byId.has(x.current))current=x.current;
   $('save').textContent=batch.test?'Test workspace':'Restored local decisions';
  }else $('save').textContent='Local autosave on';
 }catch{
  blocked=true;$('save').textContent='Memory only';
  warn('Browser storage unavailable or unreadable. Export JSON before closing or refreshing.')
 }
}
function save(){
 dirty=true;
 if(blocked)return;
 try{localStorage.setItem(key,JSON.stringify({data,current}));dirty=false;$('save').textContent='Saved in this browser'}
 catch{blocked=true;warn('Local save failed. Export JSON before closing or refreshing.');$('save').textContent='Memory only'}
}
window.addEventListener('beforeunload',e=>{if(dirty){e.preventDefault();e.returnValue=''}});
function totals(source=data){
 const t={Pending:0,Approved:0,Rejected:0,Hold:0,leaf:0};
 for(const q of all){const d=source[q.id]||blank();t[d.status]++;if(d.leaf_only)t.leaf++}
 return t
}
const report=t=>[t.Pending+' pending',t.Approved+' approved',t.Rejected+' rejected',t.Hold+' held ('+t.leaf+' leaf only)'].join(' · ');
function progress(){
 const t=totals();$('counts').textContent=report(t);
 $('progress').max=Math.max(all.length,1);$('progress').value=all.length-t.Pending;
 $('progressText').textContent=(all.length-t.Pending)+' of '+all.length+' reviewed'
}
function mark(id,state){
 const d=get(id);d.leaf_only=state==='leaf';d.status=d.leaf_only?'Hold':state;data[id]=d;
}
function decide(state){
 if(!current)return;
 const old=current,i=idx;
 mark(old,state);
 const next=$('advance').checked&&state!=='Pending'?visible[i+1]?.id:null;
 if(next)current=next;
 refresh(i);save()
}
function clearZoom(){
 scale=1;px=py=0;renderZoom()
}
function renderZoom(){
 const img=$('photo'),stage=$('stage'),w=stage.clientWidth,h=stage.clientHeight;
 const f=Math.min(w/(img.naturalWidth||1),h/(img.naturalHeight||1));
 const dx=Math.max(0,(scale*(img.naturalWidth||1)*f-w)/2),dy=Math.max(0,(scale*(img.naturalHeight||1)*f-h)/2);
 px=Math.max(-dx,Math.min(dx,px));py=Math.max(-dy,Math.min(dy,py));
 img.style.transform='translate('+px+'px,'+py+'px) scale('+scale+')';img.style.cursor=scale>1?'grab':'zoom-in';
 $('fit').textContent=scale===1?'Fit':Number(scale.toFixed(1))+'×';$('minus').disabled=scale===1;$('plus').disabled=scale===12;
}
function zoom(mult,x=0,y=0){
 const next=Math.min(12,Math.max(1,scale*mult));px=x+(px-x)*next/scale;py=y+(py-y)*next/scale;scale=next;renderZoom()
}
function expand(){
 expanded=!expanded;$('stage').classList.toggle('large',expanded);$('expand').textContent=expanded?'Close':'Expand';clearZoom();
}
function offset(e){let r=$('stage').getBoundingClientRect();return [e.clientX-r.left-r.width/2,e.clientY-r.top-r.height/2]}
$('photo').onwheel=e=>{e.preventDefault();zoom(e.deltaY<0?1.3:1/1.3,...offset(e))};
$('photo').onpointerdown=e=>{if(e.button!==0)return;drag=[e.clientX,e.clientY,px,py,e.pointerId];e.target.setPointerCapture(e.pointerId)};
$('photo').onpointermove=e=>{if(!drag||drag[4]!==e.pointerId)return;px=drag[2]+e.clientX-drag[0];py=drag[3]+e.clientY-drag[1];renderZoom()};
$('photo').onpointerup=e=>{if(!drag)return;const moved=Math.hypot(e.clientX-drag[0],e.clientY-drag[1]);drag=null;if(moved<4){if(scale>1)clearZoom();else zoom(2.5,...offset(e))}};
$('photo').onpointercancel=()=>drag=null;
$('photo').onload=()=>{renderZoom();$('loadError').hidden=true};
$('photo').onerror=()=>{$('loadError').hidden=false};
$('expand').onclick=expand;$('fit').onclick=clearZoom;$('minus').onclick=()=>zoom(1/1.5);$('plus').onclick=()=>zoom(1.5);
window.addEventListener('resize',renderZoom);
function tile(q){
 let d=get(q.id),btn=document.createElement('button'),pic=new Image(),box=document.createElement('div'),b=document.createElement('b'),sub=document.createElement('small');
 pic.loading='lazy';pic.alt='';pic.src=q.thumb;btn.className='tile'+(q.id===current?' current':'');btn.dataset.id=q.id;btn.title=q.id+' · '+q.source;
 b.textContent=q.id;sub.className=d.status;sub.textContent=statusText(d);box.append(b,sub);btn.append(pic,box);
 btn.onclick=()=>{current=q.id;sheet=false;refresh();save()};return btn
}
function show(){
 const q=active();if(!q)return;
 const d=get(q.id);
 $('name').textContent=q.id;$('badge').textContent=statusText(d);$('badge').className='pill '+d.status;
 const tags=flags(q);$('attention').hidden=!tags.length;$('attention').textContent=tags.map(x=>reasons[x]).join(' ');
 $('original').href=q.original;
 if($('photo').dataset.id!==q.id){$('loadError').hidden=true;$('photo').dataset.id=q.id;$('photo').alt='Rice photograph '+q.id;$('photo').src=q.display;clearZoom()}
 $('pos').textContent=(idx+1)+' / '+visible.length;
 $('prev').disabled=idx===0;$('next').disabled=idx===visible.length-1;
 for(const b of document.querySelectorAll('[data-status]'))b.setAttribute('aria-pressed',String(b.dataset.status===(d.leaf_only?'leaf':d.status)));
 $('statusInfo').textContent=d.leaf_only?'Held for outlining only':d.status==='Pending'?'Unreviewed':d.status;
 $('resetDecision').disabled=d.status==='Pending';
 $('notes').value=d.reviewer_notes;
 for(const [id,field] of Object.entries({dataset:'source',label:'label',license:'license',sourceNotes:'notes',file:'path',sha:'sha256'}))$(id).textContent=q[field]||'Unspecified';
 $('dimensions').textContent=q.width+' × '+q.height+' px · '+q.path.split('.').pop().toUpperCase()+' · source file';
 $('url').hidden=!/^https?:\/\//i.test(q.source_url);if(!$('url').hidden)$('url').href=q.source_url;
}
function refresh(preferred=0){
 const text=$('search').value.toLowerCase().trim(),source=$('source').value,state=$('state').value;
 visible=all.filter(q=>{
   const d=get(q.id);return (!source||q.source===source)&&(!state||(state==='attention'?flags(q).length:state in reasons?flags(q).includes(state):state==='leaf'?d.leaf_only:d.status===state))&&(!text||[q.id,q.path,q.label,q.notes,q.source,d.reviewer_notes].join(' ').toLowerCase().includes(text))
 });
 idx=visible.findIndex(q=>q.id===current);if(idx<0)idx=Math.max(0,Math.min(preferred,visible.length-1));current=visible[idx]?.id;
 const start=Math.floor(idx/pageSize)*pageSize,end=Math.min(start+pageSize,visible.length),portion=visible.slice(start,end);
 $('count').textContent=visible.length;$('empty').hidden=!!visible.length;$('contact').hidden=!visible.length||!sheet;$('one').hidden=!visible.length||sheet;
 $('pg').textContent=visible.length?'Page '+(1+start/pageSize)+' / '+Math.ceil(visible.length/pageSize):'0 results';
 $('range').textContent=(start+1)+'–'+end+' of '+visible.length;$('backPage').disabled=start===0;$('nextPage').disabled=end===visible.length;
 $('single').setAttribute('aria-pressed',String(!sheet));$('grid').setAttribute('aria-pressed',String(sheet));
 $('list').replaceChildren(...portion.map(tile));
 if(sheet){$('tiles').replaceChildren(...portion.map(tile));$('tiles').scrollTop=0}
 else if(current)show();
 const cur=$('list').querySelector('.current');if(cur)cur.scrollIntoView({block:'nearest',inline:'nearest'});
 progress()
}
function move(amount){
 const q=visible[idx+amount];if(q){current=q.id;refresh();save()}
}
for(const q of [...new Set(all.map(r=>r.source))])$('source').add(new Option(q,q));
$('search').oninput=$('state').onchange=$('source').onchange=()=>refresh();
$('clear').onclick=$('clearEmpty').onclick=()=>{$('state').value=$('search').value=$('source').value='';refresh()};
$('prev').onclick=()=>move(-1);$('next').onclick=()=>move(1);
$('single').onclick=$('return').onclick=()=>{sheet=false;refresh()};$('grid').onclick=()=>{sheet=true;refresh()};
$('backPage').onclick=()=>move(-idx%pageSize-pageSize);$('nextPage').onclick=()=>move(pageSize-idx%pageSize);
for(const b of document.querySelectorAll('[data-status]'))b.onclick=()=>decide(b.dataset.status);
$('resetDecision').onclick=()=>decide('Pending');
$('notes').oninput=()=>{if(!current)return;const d=get(current);d.reviewer_notes=$('notes').value;data[current]=d;save()};
function snapshot(){
 return {schema:'leafy.healthy.v1',manifest_sha256:batch.hash,records:all.map(q=>({id:q.id,sha256:q.sha256,path:q.path,source:q.source,source_url:q.source_url,license:q.license,source_label:q.label,...get(q.id)}))}
}
function decode(raw){
 const x=JSON.parse(raw.replace(/^\uFEFF/,''));
 if(x.schema!=='leafy.healthy.v1'||x.manifest_sha256!==batch.hash||!Array.isArray(x.records)||x.records.length!==all.length)throw Error('File is not a complete export for this batch.');
 const tmp={};for(const q of x.records){
  if(!byId.has(q.id)||byId.get(q.id).sha256!==q.sha256||Object.hasOwn(tmp,q.id))throw Error('An ID or image hash is missing, duplicated or different.');
  tmp[q.id]=valid(q)
 }
 return tmp
}
function csvText(){
 const rows=snapshot().records;
 const keys=Object.keys(rows[0]);
 function safe(v){let s=String(v);if(/^[\s]*[=+\-@\t\r]/.test(s))s="'"+s;return '"'+s.replaceAll('"','""')+'"'}
 return '\uFEFF'+keys.join(',')+'\r\n'+rows.map(row=>keys.map(k=>safe(row[k])).join(',')).join('\r\n')+'\r\n'
}
function download(ext){
 const txt=ext==='json'?JSON.stringify(snapshot(),null,2):csvText(),url=URL.createObjectURL(new Blob([txt],{type:ext==='json'?'application/json':'text/csv;charset=utf-8'}));
 const a=document.createElement('a');a.href=url;a.download='Healthy_review_'+batch.hash.slice(0,10)+'.'+ext;document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(url),30000)
}
function modal(id,title){
 for(const name of ['how','send','receive'])$(name).hidden=name!==id;
 $('dialogTitle').textContent=title;
 if(id==='send')$('backup').value=JSON.stringify(snapshot(),null,2);
 if(id==='receive'){$('paste').value='';$('upload').value='';$('importSummary').textContent='';$('commit').disabled=true;proposed=null}
 $('modal').showModal()
}
function check(s){
 proposed=null;$('commit').disabled=true;
 try{proposed=decode(s);$('importSummary').textContent=report(totals(proposed));$('commit').disabled=false}
 catch(e){$('importSummary').textContent='Cannot import. '+e.message}
}
$('guide').onclick=$('shortcuts').onclick=()=>modal('how','Review guide');
$('exportBtn').onclick=()=>modal('send','Export decisions');$('importBtn').onclick=()=>modal('receive','Restore a review');
$('close').onclick=()=>$('modal').close();$('json').onclick=()=>download('json');$('csv').onclick=()=>download('csv');
$('copy').onclick=()=>{$('backup').focus();$('backup').select()};
$('upload').onchange=async e=>{try{const file=e.target.files[0];if(file)check(await file.text())}catch{$('commit').disabled=true;proposed=null;$('importSummary').textContent='Could not read the selected file.'}};
$('paste').oninput=()=>{$('commit').disabled=true;proposed=null;$('importSummary').textContent=''};
$('checkData').onclick=()=>check($('paste').value);
$('commit').onclick=()=>{if(!proposed)return;data=proposed;proposed=null;save();$('modal').close();refresh()};
window.addEventListener('keydown',e=>{
 if(e.ctrlKey||e.metaKey||e.altKey||$('modal').open||['INPUT','TEXTAREA','SELECT'].includes(e.target.tagName)||e.repeat)return;
 const k=e.key.toLowerCase(),choices={a:'Approved',r:'Rejected',h:'Hold',l:'leaf',u:'Pending'};
 if(expanded&&k==='escape'){expand();return}
 if(sheet||!current)return;
 if(choices[k]&&!expanded)decide(choices[k]);
 else if(k==='arrowleft')move(-1);
 else if(k==='arrowright')move(1);
 else if(k==='+'||k==='=')zoom(1.5);
 else if(k==='-')zoom(1/1.5);
 else if(k==='0')clearZoom();
 else if(k==='f')expand();
 else return;
 e.preventDefault()
});
restore();
const jump=new URLSearchParams(location.hash.slice(1)).get('id');
if(jump&&byId.has(jump))current=jump;
if(batch.test)warn('Interaction test · decisions in this copy cannot be imported into the real review.');
refresh();
