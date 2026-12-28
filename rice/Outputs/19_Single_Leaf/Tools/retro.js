'use strict';
const $=id=>document.getElementById(id),rows=batch.photos,schema='leafy.historical.19.v1',key=schema+'.'+batch.hash;
const labels={retain:'Retain',exclude:'Exclude',hold:'Hold',pending:'Pending'};
let data=rows.map(q=>({id:q.id,sha256:q.sha256,decision:'pending',framing:'',notes:''})),idx=0,enabled=true,proposed=null;
function backup(){
 return JSON.stringify({schema,manifest_sha256:batch.hash,purpose:'Retrospective review only',training_authorized:false,records:data},null,2)
}
function decode(raw){
 const value=JSON.parse(raw.replace(/^\uFEFF/,''));
 if(value.schema!==schema||value.manifest_sha256!==batch.hash||value.training_authorized!==false||!Array.isArray(value.records)||value.records.length!==rows.length)throw Error('Batch mismatch.');
 return value.records.map((d,i)=>{
  const q=rows[i];if(d.id!==q.id||d.sha256!==q.sha256||!['','Single blade close-up','One focal blade with background leaves','Multiple blades or canopy','Too distant or unclear'].includes(d.framing)||typeof d.notes!=='string'||typeof d.decision!=='string'||!Object.hasOwn(labels,d.decision))throw Error('Invalid image ID, hash, decision or notes.');
  return {id:q.id,sha256:q.sha256,decision:d.decision,framing:d.framing,notes:d.notes}
 })
}
function warn(){$('warning').hidden=false;$('warning').textContent='Browser storage unavailable or unreadable. Export JSON before closing or refreshing.';enabled=false;$('save').textContent='Memory only'}
function save(){if(enabled){try{localStorage.setItem(key,backup());$('save').textContent='Saved in this browser'}catch{warn()}}}
try{const raw=localStorage.getItem(key);if(raw){data=decode(raw);idx=Math.max(0,data.findIndex(d=>d.decision==='pending'))}$('save').textContent=raw?'Restored local decisions':'Local autosave on'}catch{warn()}
function score(arr){return arr.filter(x=>x.style!=='pending').length+' / '+rows.length+' checked'}
let list=[],pos=0;
const filterIds=['kind','sourceFilter','model','state','zen','audit','query'];
function show(){
 const old=pos;
 list=rows.map((q,i)=>i).filter(i=>{
 const q=rows[i];
 const z=$('zen').value;
 return (!z||(z==='both'?!!q.zen:z===q.zen))&&(!$('audit').value||q.composition===$('audit').value)&&q.id.toLowerCase().includes($('query').value.trim().toLowerCase())&&(!$('kind').value||$('kind').value===q.kind)&&(!$('sourceFilter').value||$('sourceFilter').value===q.source)&&(!$('model').value||q.models.split(', ').includes($('model').value))&&(!$('state').value||labels[data[i].decision]===$('state').value)
 });
 pos=list.indexOf(idx);if(pos<0)pos=Math.max(0,Math.min(old,list.length-1));
 idx=list[pos]??-1;
 $('empty').hidden=idx>=0;$('history').hidden=idx<0;$('progress').textContent=score(data);
 $('prev').disabled=pos===0;$('next').disabled=pos>=list.length-1;$('position').textContent=(idx<0?0:pos+1)+' / '+list.length;
 $('thumbs').replaceChildren(...list.slice(Math.floor(pos/30)*30,Math.floor(pos/30)*30+30).map(i=>{
 const q=rows[i],b=document.createElement('button'),img=new Image(),name=document.createElement('b'),s=document.createElement('span');
 b.className='tile';b.title=name.textContent=q.id;img.src=q.thumb;img.alt='';s.textContent=labels[data[i].decision];b.append(img,name,s);b.onclick=()=>{idx=i;show()};b.setAttribute('aria-pressed',String(i===idx));return b
 }));
 if(idx<0)return;
 const q=rows[idx],d=data[idx];$('name').textContent=q.id;$('status').textContent=labels[d.decision];$('notes').value=d.notes;$('framing').value=d.framing;
 $('original').href=$('photo').src=q.link;
 $('source').textContent=q.kind+' · '+q.source+' · '+q.width+' × '+q.height+' px original · uncropped preview';
 $('models').textContent='Fit in '+q.models;
 $('split').textContent='Multiscale M split · '+(q.M_role==='fit'?'training':'development only in M')+' · '+(q.A_fit==='1'?'in the Round 9 A512 fit':'outside the Round 9 A512 fit');
 $('annotation').textContent=q.kind==='Partial annotation'?(q.round1_fit==='1'?'One of 76 partials already in Round 1. ':'One of 19 new partials in Round 2. ')+'Annotation decision '+q.annotation+'. Framing is reviewed separately.':'No decision for this image in the two partial-annotation approval lists.';
 $('flag').hidden=$('evidence').hidden=!q.zen;
 if(q.zen){$('flag').textContent='Zenodo 21140529 · '+(q.zen==='full'?'High visual similarity':'Partial variant with corner differences')+' · '+q.zen_names.join(', ')+'. No direct archive use established.';$('evidence').href=q.zen==='full'?'../Exposure/matches.csv':'../Exposure/shifted.jpg'}
 $('path').textContent=q.path;$('hash').textContent=q.sha256;
 for(const id of ['retain','exclude','hold'])$(id).setAttribute('aria-pressed',String(d.decision===id));$('clear').disabled=d.decision==='pending'
}
function change(s){if(idx<0)return;data[idx].decision=s;save();show()}
function move(j){if(j>=0&&j<list.length){idx=list[j];show()}}
for(const x of [...new Set(rows.map(q=>q.source))].sort())$('sourceFilter').add(new Option(x,x));
for(const x of ['A512','C256','R10','E','HN','FT','FTplus','B','M'])$('model').add(new Option(x+' · fit',x));
for(const k of filterIds)$(k).onchange=()=>{idx=-1;pos=0;show()};
$('reset').onclick=()=>{for(const k of filterIds)$(k).value='';idx=-1;pos=0;show()};
$('framing').onchange=()=>{if(idx>=0){data[idx].framing=$('framing').value;save()}};
$('query').oninput=$('query').onchange;
if(location.hash==='#counterparts')$('zen').value='both';
if(location.hash==='#healthy')$('kind').value='Healthy label';
for(const id of ['retain','exclude','hold'])$(id).onclick=()=>change(id);
$('clear').onclick=()=>change('pending');$('prev').onclick=()=>move(pos-1);$('next').onclick=()=>move(pos+1);
$('notes').oninput=()=>{data[idx].notes=$('notes').value;save()};
function modal(send){
 $('title').textContent=send?'Export retrospective review':'Import retrospective review';$('send').hidden=!send;$('receive').hidden=send;
 $('backup').value=send?backup():'';proposed=null;$('replace').disabled=true;$('upload').value=$('paste').value=$('msg').textContent='';$('modal').showModal();
}
$('select').onclick=()=>{$('backup').focus();$('backup').select()};$('close').onclick=()=>$('modal').close();
$('export').onclick=()=>modal(true);$('restore').onclick=()=>modal(false);
$('download').onclick=()=>{
 const url=URL.createObjectURL(new Blob([backup()],{type:'application/json'})),a=document.createElement('a');
 a.href=url;a.download='Historical_framing_'+batch.hash.slice(0,10)+'.json';document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(url),30000)
};
function check(s){
 proposed=null;$('replace').disabled=true;
 try{proposed=decode(s);$('msg').textContent=score(proposed);$('replace').disabled=false}catch{$('msg').textContent='Invalid JSON or incompatible batch. No changes made.'}
}
$('upload').onchange=async e=>{const file=e.target.files[0];if(file){try{check(await file.text())}catch{check('')}}};
$('paste').oninput=()=>{proposed=null;$('replace').disabled=true;$('msg').textContent=''};
$('check').onclick=()=>check($('paste').value);
$('replace').onclick=()=>{if(!proposed)return;data=proposed;proposed=null;save();show();$('modal').close()};
window.addEventListener('keydown',e=>{
 if($('modal').open||e.ctrlKey||e.metaKey||e.altKey||e.repeat||['TEXTAREA','INPUT','SELECT'].includes(e.target.tagName))return;
 const k=e.key.toLowerCase(),choices={r:'retain',x:'exclude',h:'hold',p:'pending'};
 if(k==='arrowleft')move(pos-1);else if(k==='arrowright')move(pos+1);else if(Object.hasOwn(choices,k))change(choices[k]);else return;
 e.preventDefault()
});
show();
