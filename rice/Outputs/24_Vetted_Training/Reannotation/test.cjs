// Node only. In-memory DOM, canvas, storage and export. No user profile or browser.
const fs=require('node:fs'), path=require('node:path'), vm=require('node:vm'), assert=require('node:assert/strict');
const html=fs.readFileSync(path.join(__dirname,'Review.html'),'utf8');
const payload=html.match(/id="data">([\s\S]*?)<\/script>/)[1];
const code=new vm.Script(html.match(/<script>([\s\S]*?)<\/script>/)[1]);
const {rows}=JSON.parse(payload);
assert.equal(rows.length,92);
assert.equal(new Set(rows.map(r=>r.region_id)).size,92);
assert.equal(new Set(rows.map(r=>r.image_id)).size,70);
rows.forEach((r,i)=>{
 assert.equal(r.decision,i<8?'hold':'reject_fp');
 for(const k of ['clean_crop','original','trigger_sheet','trigger_mask'])assert.ok(fs.existsSync(path.resolve(__dirname,r[k])));
 assert.ok(r.edge.length>0);
});
for(const [,link] of html.matchAll(/href="([^"]+)"/g))if(!link.startsWith('#'))assert.ok(fs.existsSync(path.resolve(__dirname,link)));
let local=new Map(),backup;
function page(hash='',broken=false){
 const ctx=new Proxy({},{get:()=>()=>{}});
 class Element{
  constructor(){this.children=[];this.classList={toggle(){}};this.value='';this.width=1100}
  append(...args){this.children.push(...args)}
  replaceChildren(){this.children=[]}
  get childElementCount(){return this.children.length}
  setAttribute(k,v){this[k]=v}
  getContext(){return ctx}
  getBoundingClientRect(){return {left:10,top:40,width:500,height:500}}
  click(){if(!this.disabled)this.onclick?.()}
 }
 const ids=Object.fromEntries([...html.matchAll(/\sid="([^"]+)"/g)].map(([,id])=>[id,new Element()]));
 ids.data.textContent=payload;ids.filter.value='all';
 const c=vm.createContext({
  document:{getElementById:id=>ids[id],createElement:()=>new Element()},
  window:{addEventListener(){},scrollTo(){}},history:{replaceState(){}},location:{hash},
  URL:{createObjectURL:b=>{backup=b;return 'blob'},revokeObjectURL(){}},Blob,setTimeout(){},
  Image:class{set src(v){assert.ok(fs.existsSync(path.resolve(__dirname,v)));this.onload()}},
  localStorage:{getItem:k=>local.get(k),setItem:(k,v)=>{if(broken)throw Error();local.set(k,v)}},confirm:()=>true
 });
 code.runInContext(c);
 return {ids,run:q=>vm.runInContext(q,c),click:id=>ids[id].click(),point:(x,y)=>ids.canvas.onclick({clientX:x+10,clientY:y+40})};
}
async function test(){
 const {click,ids,point,run}=page();
 assert.equal(ids.grid.children.length,92);
 assert.equal(ids.title.textContent,rows[0].region_id);
 assert.equal(run('states.every(s=>s.status==="pending"&&!s.polygons.length&&!s.draft.length)'),true);
 assert.ok(ids.finish.disabled);click('outline');assert.equal(run('showAlert'),false);
 point(125,125);point(250,125);assert.ok(ids.close.disabled);point(250,375);click('close');
 assert.equal(run('states[0].polygons[0][0][0]'),rows[0].crop_x+rows[0].crop_size/4);
 assert.equal(run('states[0].polygons[0][2][1]'),rows[0].crop_y+rows[0].crop_size*0.75);
 point(300,300);point(375,300);point(375,375);click('close');click('finish');
 assert.equal(run('states[0].polygons.length'),2);
 assert.equal(run('states[0].status'),'traced');
 click('clear');assert.equal(run('states[0].status'),'pending');click('undo');
 assert.equal(run('states[0].status'),'traced');
 click('pending');click('none');click('next');click('unsure');click('prev');
 assert.equal(run('states[index].status'),'no_lesion');click('pending');assert.equal(run('index'),3);
 point(50,100);assert.equal(run('describe(states[index])'),'Draft');
 ids.filter.value='finished';ids.filter.onchange();assert.equal(ids.shown.textContent,'3 shown');
 ids.filter.value='hold';ids.filter.onchange();assert.equal(ids.shown.textContent,'8 shown');
 click('download');const text=await backup.text(), doc=JSON.parse(text);
 assert.equal(doc.regions.length,92);assert.equal(doc.regions[3].draft.length,1);
 const rest=page('#'+rows[2].region_id);
 assert.equal(rest.run('index'),2);assert.equal(rest.run('states[index].status'),'unsure');
 rest.click('none');
 async function load(content){rest.ids.picker.files=[{text:async()=>content}];await rest.ids.picker.onchange()}
 for(const corruption of ['dataset','id','image','bounds','status']){
  const bad=JSON.parse(text);
  if(corruption==='dataset')bad.dataset='invalid';
  if(corruption==='id')bad.regions[0]=bad.regions[1];
  if(corruption==='image')bad.regions[1].image_sha256='invalid';
  if(corruption==='bounds')bad.regions[0].polygons[0][0][1]=-10;
  if(corruption==='status')bad.regions[1].status='traced';
  await load(JSON.stringify(bad));assert.equal(rest.run('states[2].status'),'no_lesion');
  assert.match(rest.ids.message.textContent,/Invalid/);
 }
 await load(text);assert.equal(rest.run('states[2].status'),'unsure');
 assert.equal(rest.run('index'),3);
 const j=rows.findIndex((r,i)=>rows.some((q,k)=>q.image_id===r.image_id&&i!==k));
 rest.ids.grid.children[j].children[0].click();
 assert.ok(rest.ids.siblings.childElementCount);rest.ids.siblings.children[0].click();
 assert.equal(rest.run('rows[index].image_id'),rows[j].image_id);assert.notEqual(rest.run('index'),j);
 const fail=page('',true);fail.click('none');assert.match(fail.ids.save.textContent,/Export JSON/);
 for(let i=0;i<92;i++){rest.ids.grid.children[i].children[0].click();assert.equal(rest.ids.title.textContent,rows[i].region_id);rest.click('unsure')}
 assert.ok(rest.ids.pending.disabled);
 console.log('Passed 92 IDs and paths, gallery, siblings, draft and polygon edits, save/undo, filters, export/import, invalid backups, local storage recovery and completion.');
}
test().catch(err=>{console.error(err);process.exitCode=1});

