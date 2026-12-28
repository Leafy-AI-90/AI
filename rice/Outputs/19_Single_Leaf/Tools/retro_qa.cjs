// Offline unit test of the exact embedded script, without touching a browser profile or any actual decisions.
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
const app=fs.readFileSync(process.argv[2]||'../Historical/Review.html','utf8'),scripts=Array.from(app.matchAll(/<script>([\s\S]*?)<\/script>/g),m=>m[1]).join('\n');
const ids=Array.from(app.matchAll(/\sid="([^"]+)"/g),m=>m[1]);
assert.equal(ids.length,new Set(ids).size);
class Node{
 constructor(){Object.assign(this,{value:'',dataset:{},style:{},classList:{toggle(){}},clientWidth:600,clientHeight:800,naturalWidth:1200,naturalHeight:800})}
 add(){} setAttribute(k,v){this[k]=v} append(){} replaceChildren(...nodes){this.children=nodes}
 querySelector(){return null} showModal(){this.open=true} close(){this.open=false}
}
let memory=new Map();
function start(ref='',block=false){
 let elements=Object.fromEntries(ids.map(x=>[x,new Node()]));
 let choices=Array.from(app.matchAll(/data-status="([^"]+)"/g),m=>Object.assign(new Node(),{dataset:{status:m[1]}}));
 const env={assert,URLSearchParams,location:{hash:ref},localStorage:{getItem:key=>{if(block)throw Error();return memory.get(key)},setItem:(key,value)=>memory.set(key,value)},window:{addEventListener(k,f){this[k]=f}},document:{getElementById(id){assert.ok(id in elements,id);return elements[id]},createElement(){return new Node()},querySelectorAll(){return choices}},Option:Node,Image:Node,console};
 vm.createContext(env);vm.runInContext(scripts,env);
 return s=>vm.runInContext(s,env)
}

const t=start('#healthy');t("assert.equal(data.length,477);assert.equal(list.length,218);assert.ok(data.every(d=>d.decision==='pending'));$('framing').value='Single blade close-up';$('framing').onchange();$('retain').onclick();assert.equal(data[0].decision,'retain');$('next').onclick();assert.equal(idx,1);$('notes').value='Check, original';$('notes').oninput();window.keydown({key:'x',target:{},preventDefault(){}});assert.equal(data[1].decision,'exclude');$('prev').onclick();assert.equal($('framing').value,'Single blade close-up');$('reset').onclick();assert.equal(list.length,477);for(const [key,n] of Object.entries({A512:240,C256:240,R10:259,E:391,HN:391,FT:445,FTplus:477,B:477,M:439})){$('model').value=key;$('model').onchange();assert.equal(list.length,n)};$('reset').onclick();$('kind').value='Partial annotation';$('kind').onchange();assert.equal(list.length,95);assert.equal(list.filter(i=>rows[i].round1_fit==='1').length,76)");
const u=start();u("assert.equal(data[0].decision,'retain');assert.equal(data[1].notes,'Check, original');$('export').onclick();const saved=$('backup').value;assert.equal(JSON.parse(saved).training_authorized,false);$('close').onclick();$('hold').onclick();$('restore').onclick();$('paste').value=saved;$('check').onclick();assert.equal($('replace').disabled,false);$('replace').onclick();assert.equal(backup(),saved);for(const fn of [x=>x.manifest_sha256='wrong',x=>x.records[0].id='',x=>x.records[0].sha256='',x=>x.records[0].decision='approved',x=>x.training_authorized=true,x=>x.records.pop()]){const x=JSON.parse(saved);fn(x);check(JSON.stringify(x));assert.equal($('replace').disabled,true);assert.equal(backup(),saved)}");
console.log('Historical QA passed. 477 total, 218 healthy, 76 + 19 partials, 9 model filters, notes, framing, export/import and 6 invalid imports.');
const v=start('#counterparts');v("assert.equal(list.length,41);for(const [key,n] of Object.entries({full:39,partial:2})){$('zen').value=key;$('zen').onchange();assert.equal(list.length,n);assert.equal($('flag').hidden,false)};$('query').value='BROWNSPOT2_071';$('query').oninput();assert.equal(list.length,1);$('reset').onclick();$('kind').value='Healthy label';$('kind').onchange();for(const [key,n] of Object.entries({single:10,multiple:191,dominant_with_vegetation:17})){$('audit').value=key;$('audit').onchange();assert.equal(list.length,n)}");console.log("ID, composition and disjoint visual match tests passed.")

