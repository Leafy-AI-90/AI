// Offline unit test of the exact embedded script, without touching a browser profile or any actual decisions.
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
const app=fs.readFileSync(process.argv[2]||'../Review.html','utf8'),scripts=Array.from(app.matchAll(/<script>([\s\S]*?)<\/script>/g),m=>m[1]).join('\n');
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
let t=start();
let n=t('all.length');assert.ok(n>=4);
t("assert.equal(totals().Pending,all.length);assert.equal($('name').textContent,all[0].id);assert.equal($('original').href,all[0].original);assert.equal($('photo').src,all[0].display);assert.equal(document.querySelectorAll().length,4);document.querySelectorAll()[0].onclick();assert.equal(totals().Approved,1);$('next').onclick();$('notes').value='@table, 長 \\n \"leaf\"';$('notes').oninput();window.keydown({key:'L',target:{},preventDefault(){}});assert.equal(totals().leaf,1);assert.equal(totals().Hold,1);$('grid').onclick();assert.equal($('tiles').children.length,Math.min(48,all.length));$('tiles').children[2].onclick();assert.equal(current,all[2].id);decide('Rejected');assert.equal(totals().Rejected,1);$('plus').onclick();assert.ok(scale>1);$('fit').onclick();assert.equal(scale,1);$('expand').onclick();assert.ok(expanded);$('expand').onclick()");
t=start();
t("assert.equal(current,all[2].id);assert.equal(totals().Pending,all.length-3);assert.ok(get(all[1].id).reviewer_notes.includes('長'));$('state').value='leaf';$('state').onchange();assert.equal(visible.length,1);assert.equal(current,all[1].id);$('clear').onclick();$('source').value=all[0].source;$('source').onchange();assert.ok(visible.every(q=>q.source===all[0].source));$('clear').onclick();$('search').value='長';$('search').oninput();assert.equal(visible.length,1);$('clear').onclick();$('exportBtn').onclick();const backup=$('backup').value;assert.ok(csvText().includes(\"'@table\"));assert.deepEqual(decode(backup),Object.fromEntries(all.map(q=>[q.id,get(q.id)])));$('close').onclick();$('resetDecision').onclick();assert.equal(totals().Hold,0);$('importBtn').onclick();$('paste').value=backup;$('checkData').onclick();assert.equal($('commit').disabled,false);$('commit').onclick();assert.equal(totals().Hold,1);assert.equal(JSON.stringify(snapshot()),JSON.stringify(JSON.parse(backup)));for(const mutate of [x=>x.manifest_sha256='wrong',x=>x.records[0].sha256='wrong',x=>x.records.pop(),x=>x.records[0]=x.records[1],x=>x.records[1].status='Approved',x=>x.records[0].status='invalid']){const x=snapshot();mutate(x);check(JSON.stringify(x));assert.ok($('commit').disabled);assert.equal(totals().Approved,1)}");
if(n>48)t("$('grid').onclick();$('nextPage').onclick();assert.equal(current,all[48].id);$('backPage').onclick();assert.equal(current,all[0].id)");
if(n===402)t("$('single').onclick();for(const [key,n] of Object.entries({prior:13,similar:10,exposure:2,attention:17})){$('state').value=key;$('state').onchange();assert.equal(visible.length,n);assert.equal($('attention').hidden,false)};$('clear').onclick()");
const id=t("all.at(-1).id");
assert.equal(start('#id='+encodeURIComponent(id))('current'),id);
const z=start('',true);
z("assert.equal(blocked,true);assert.equal(totals().Approved,0);assert.equal(totals().Hold,0);decide('Hold');assert.equal(totals().Hold,1);assert.ok(dirty);assert.equal(decode(JSON.stringify(snapshot()))[current].status,'Hold')");
console.log('PASS • '+n+' photos • isolated JS tests • initial state, navigation, filters, zoom, keyboard, notes, local restoration, backup round trip, six invalid imports, storage failure and deep link.');

