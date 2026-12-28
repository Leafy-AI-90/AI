'use strict';
const $=id=>document.getElementById(id),rows=batch.photos,schema='leafy.style.19.v1',key=schema+'.'+batch.hash;
const labels={match:'Style match',bad:'Mismatch',unsure:'Unsure',pending:'Pending'};
let data=rows.map(q=>({id:q.id,sha256:q.sha256,style:'pending',notes:''})),idx=0,enabled=true,proposed=null;
function backup(){
 return JSON.stringify({schema,manifest_sha256:batch.hash,purpose:'Framing only',training_authorized:false,records:data},null,2)
}
function decode(raw){
 const value=JSON.parse(raw.replace(/^\uFEFF/,''));
 if(value.schema!==schema||value.manifest_sha256!==batch.hash||value.training_authorized!==false||!Array.isArray(value.records)||value.records.length!==rows.length)throw Error('Batch mismatch.');
 return value.records.map((d,i)=>{
  const q=rows[i];if(d.id!==q.id||d.sha256!==q.sha256||typeof d.notes!=='string'||typeof d.style!=='string'||!Object.hasOwn(labels,d.style))throw Error('Invalid image ID, hash, decision or notes.');
  return {id:q.id,sha256:q.sha256,style:d.style,notes:d.notes}
 })
}
function warn(){$('warning').hidden=false;$('warning').textContent='Browser storage unavailable or unreadable. Export JSON before closing or refreshing.';enabled=false;$('save').textContent='Memory only'}
function save(){if(enabled){try{localStorage.setItem(key,backup());$('save').textContent='Saved in this browser'}catch{warn()}}}
try{const raw=localStorage.getItem(key);if(raw){data=decode(raw);idx=Math.max(0,data.findIndex(d=>d.style==='pending'))}$('save').textContent=raw?'Restored local decisions':'Local autosave on'}catch{warn()}
function score(arr){return arr.filter(x=>x.style!=='pending').length+' / '+rows.length+' checked'}
function show(){
 const q=rows[idx],d=data[idx];$('name').textContent=q.id;$('status').textContent=labels[d.style];$('progress').textContent=score(data);
 $('position').textContent=(idx+1)+' / '+rows.length;$('prev').disabled=!idx;$('next').disabled=idx===rows.length-1;
 $('notes').value=d.notes;$('photo').src=$('imageLink').href=$('original').href=q.link;$('photo').alt='Candidate '+q.id;
 $('source').textContent=q.source+' · '+q.width+' × '+q.height+' px';$('metadata').textContent=q.notes;
 $('credits').textContent='Source label “'+q.label+'” · '+q.license;
 $('url').hidden=!/^https?:\/\//i.test(q.source_url);if(!$('url').hidden)$('url').href=q.source_url;
 $('hash').textContent=q.path+' · SHA-256 '+q.sha256;
 for(const id of ['match','bad','unsure'])$(id).setAttribute('aria-pressed',String(d.style===id));
 $('clear').disabled=d.style==='pending';
 items.forEach((v,i)=>{v.b.setAttribute('aria-pressed',String(i===idx));v.s.textContent=labels[data[i].style]});
 const strip=$('thumbnails'),button=items[idx].b,left=button.offsetLeft-strip.offsetLeft;
 if(left<strip.scrollLeft)strip.scrollLeft=left;
 else if(left+button.offsetWidth>strip.scrollLeft+strip.clientWidth)strip.scrollLeft=left+button.offsetWidth-strip.clientWidth
}
function change(s){data[idx].style=s;save();show()}
function move(j){if(j>=0&&j<rows.length){idx=j;show()}}
function ref(){
 const r=batch.refs[Number($('ref').value)];$('reference').src=$('trainingLink').href=r.path;
 $('refName').textContent=r.id+' · '+r.source+' · '+r.group
}
const items=rows.map((q,i)=>{
 const b=document.createElement('button'),img=new Image(),s=document.createElement('span');
 b.className='tile';img.src=q.thumb;img.alt='';b.append(img,q.id,s);b.onclick=()=>move(i);$('thumbnails').append(b);
 return {b,s}
});
batch.refs.forEach((q,i)=>$('ref').add(new Option(q.title,i)));$('ref').value='0';$('ref').onchange=ref;ref();
for(const id of ['match','bad','unsure'])$(id).onclick=()=>change(id);
$('clear').onclick=()=>change('pending');$('prev').onclick=()=>move(idx-1);$('next').onclick=()=>move(idx+1);
$('notes').oninput=()=>{data[idx].notes=$('notes').value;save()};
function modal(send){
 $('title').textContent=send?'Export style review':'Import style review';$('send').hidden=!send;$('receive').hidden=send;
 $('backup').value=send?backup():'';proposed=null;$('replace').disabled=true;$('upload').value=$('paste').value=$('msg').textContent='';$('modal').showModal();
}
$('select').onclick=()=>{$('backup').focus();$('backup').select()};$('close').onclick=()=>$('modal').close();
$('export').onclick=()=>modal(true);$('restore').onclick=()=>modal(false);
$('download').onclick=()=>{
 const url=URL.createObjectURL(new Blob([backup()],{type:'application/json'})),a=document.createElement('a');
 a.href=url;a.download='Single_leaf_style_'+batch.hash.slice(0,10)+'.json';document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(url),30000)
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
 const k=e.key.toLowerCase(),choices={m:'match',x:'bad',u:'unsure',p:'pending'};
 if(k==='arrowleft')move(idx-1);else if(k==='arrowright')move(idx+1);else if(Object.hasOwn(choices,k))change(choices[k]);else return;
 e.preventDefault()
});
show();
