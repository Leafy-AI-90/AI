// Offline unit test of the exact embedded script, without touching a browser profile or any actual decisions.
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
function fixture(){
 const batch={hash:'only-test',photos:Array.from({length:3},(_,i)=>({id:'test'+i,sha256:'d'+i,link:'test.jpg',thumb:'test.jpg'})),refs:Array.from({length:9},(_,i)=>({path:'test'+i+'.jpg'}))};
 return fs.readFileSync('template.html','utf8').replace('__DATA__',JSON.stringify(batch)).replace('__APP__',fs.readFileSync('style.js','utf8'))
}
const app=process.argv[2]==='--fixture'?fixture():fs.readFileSync('../Review.html','utf8'),scripts=Array.from(app.matchAll(/<script>([\s\S]*?)<\/script>/g),m=>m[1]).join('\n');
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

const t=start();
const n=t('rows.length');assert.ok(n>=1);
t("assert.equal(batch.refs.length,9);assert.equal(data.every(d=>d.style==='pending'),true);assert.equal($('original').href,rows[0].link);assert.equal($('reference').src,batch.refs[0].path);$('ref').value='4';$('ref').onchange();assert.equal($('reference').src,batch.refs[4].path);$('match').onclick();assert.equal(data[0].style,'match');$('notes').value='Corner ± detail';$('notes').oninput();assert.equal(data[0].notes,'Corner ± detail')");
if(n>=2)t("$('next').onclick();assert.equal(idx,1);window.keydown({target:{},key:'x',preventDefault(){}});assert.equal(data[1].style,'bad');$('prev').onclick();assert.equal(idx,0);assert.equal($('notes').value,'Corner ± detail')");
let z=start();
z("assert.equal(data[0].style,'match');assert.equal(data[0].notes,'Corner ± detail');$('export').onclick();const saved=$('backup').value;assert.equal(JSON.parse(saved).training_authorized,false);$('close').onclick();items[0].b.onclick();$('unsure').onclick();assert.equal(data[0].style,'unsure');$('clear').onclick();assert.equal(data[0].style,'pending');$('restore').onclick();$('paste').value=saved;$('check').onclick();assert.equal($('replace').disabled,false);$('replace').onclick();assert.equal(backup(),saved);for(const fn of [x=>x.manifest_sha256='wrong',x=>x.records[0].id='',x=>x.records[0].sha256='',x=>x.records[0].style='approved',x=>x.training_authorized=true,x=>x.records.pop()]){const x=JSON.parse(saved);fn(x);check(JSON.stringify(x));assert.equal($('replace').disabled,true);assert.equal(backup(),saved)}");
z=start('',true);z("assert.equal(enabled,false);assert.equal(data[0].style,'pending');change('match');assert.equal(JSON.parse(backup()).records[0].style,'match')");
console.log('PASS – '+n+' pending. Isolated tests of references, navigation, notes, keyboard, restoration, JSON round trip, six invalid inputs and blocked storage.');
