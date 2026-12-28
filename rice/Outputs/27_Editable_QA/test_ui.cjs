'use strict';
// Invoked by check.py for a trusted, locally built package. DOM and
// geometry checks adapted from ../26_Teammate_QA/test_ui.cjs.
const fs = require('node:fs');
const path = require('node:path');
const {pathToFileURL} = require('node:url');
const vm = require('node:vm');
const assert = require('node:assert/strict');
const {createHash} = require('node:crypto');
const digest = bytes => createHash('sha256').update(bytes).digest('hex');
const clone = obj => JSON.parse(JSON.stringify(obj));
const read = file => fs.readFileSync(path.resolve(__dirname, file),'utf8');
const reference = path.resolve(__dirname, '../27_Editable_Review/Review.html');
const canonical = read(reference), v1 = read('../25_Draft_Review/Review.html');
const input = fs.readFileSync(0,'utf8');
const firstLine = input.indexOf('\n');
const sizes = JSON.parse(input.slice(0,firstLine));
const portable = input.slice(firstLine+1);
const prefix = 'data:image/';
const markup = portable.replace(/data:image\/(?:jpeg|png);base64,[A-Za-z0-9+/=]+/g,'inline');
assert.match(markup, /default-src 'none'/);
assert.match(markup, /img-src data:[;"]/);
assert.doesNotMatch(markup, /<(?:script|img|iframe|link)\b[^>]*\b(?:src|href)=|\b(?:fetch|XMLHttpRequest|WebSocket|sendBeacon|Worker|importScripts)\s*\(/i);
assert.equal((markup.match(/<script>/g) || []).length, 1);

// Mimic only the DOM operations used by this page. Capture canvas geometry and
// download payloads so the checks exercise actual event handlers in the HTML.
function openPage(html, { hash = '', storage = new Map(), confirm = true, badImage = false } = {}) {
  const ids = {}, downloads = [];
  class Element {
    constructor(tag, attrs = '') {
      this.tagName = tag.toUpperCase();
      this.children = [];
      this.style = {};
      this.dataset = {};
      this.value = this.textContent = '';
      this.checked = /\bchecked\b/.test(attrs);
      this.disabled = /\bdisabled\b/.test(attrs);
      this.hidden = /\bhidden\b/.test(attrs);
      this.width = Number(attrs.match(/width="(\d+)"/)?.[1] || 300);
      this.height = Number(attrs.match(/height="(\d+)"/)?.[1] || 150);
    }
    get clientWidth() { return this.id === 'full' ? 410 : 760; }
    get clientHeight() { return 365; }
    getBoundingClientRect() { return {left: 47, top: 73, width:this.clientWidth, height:this.clientHeight}; }
    setPointerCapture(id){ this.capture=id; }
    hasPointerCapture(id){return this.capture===id;}
    releasePointerCapture(){ this.capture=undefined; }
    addEventListener(key,handler) { this['on'+key] = handler; }
    append(...nodes) { this.children.push(...nodes); }
    appendChild(node) { this.append(node); return node; }
    replaceChildren(...nodes) { this.children = [...nodes]; }
    setAttribute(key,val) { this[key] = String(val); }
    click() {
      assert(!this.disabled && (!this.hidden || this.id === 'file'), 'Unavailable button ' + this.id);
      if (this.tagName === 'A' && this.download) {
        assert.match(this.download, /\.json$/i);
        downloads.push(this.href);
      }
      return this.onclick?.({ target: this });
    }
    change(v) {
      assert(!this.disabled && !this.hidden, 'Unavailable input ' + this.id);
      if (typeof v === 'boolean') this.checked = v;
      else this.value = String(v);
      return this.onchange({target:this});
    }
    getContext() {
      return this.ctx ??= {
        canvas: this, paths: [],
        clearRect() { this.paths = []; this.image = null; },
        drawImage(image, ...args) { this.image = image.src; this.args = args; this.paths = []; },
        beginPath() { this.points = []; },
        moveTo(x,y) { this.points.push([x,y]); },
        lineTo(x,y) { this.points.push([x,y]); },
        stroke() { this.paths.push({color:this.strokeStyle, points:this.points}); },
        fill() {}, closePath() {}, setLineDash() {}, save() {}, restore() {},
        rect() {}, arc() {}, setTransform() {}, translate() {}, scale() {},
        fillRect() {}, strokeRect() {}, fillText() {}
      };
    }
  }
  for (const [,tag,attrs,id] of html.slice(0,html.indexOf('<script>')).matchAll(/<(\w+)([^>]*?\sid="([^"]+)"[^>]*)>/g)) {
    assert(!ids[id], 'Duplicate element ' + id);
    ids[id] = Object.assign(new Element(tag,attrs), {id});
  }
  const document = {
    getElementById(id) { assert(ids[id], 'Missing ' + id); return ids[id]; },
    createElement(tag) { return new Element(tag); },
    body: new Element('body'),
  };
  const location = {hash, href: pathToFileURL(html === portable ? path.resolve(__dirname,'Isolated copy','Moved file.html') : reference).href};
  const env = {
    document, location, devicePixelRatio: 1.75, addEventListener(key,f) { env["on"+key] = f; },
    history: { replaceState(_,__,url) { location.hash = url; } },
    localStorage: {
      getItem(key) { return storage.get(key) ?? null; },
      setItem(key,v) { storage.set(key,String(v)); },
    },
    Option: class extends Element {
      constructor(name,value) { super('option'); this.textContent = name; this.value = String(value); }
    },
    Image: class { set src(url) { this.url = url;
      const c = run('current');
      if (html === portable) {
        assert(url.startsWith(prefix), 'Expected embedded image for ' + c.id);
        assert.equal(digest(Buffer.from(url.slice(url.indexOf(",")+1), 'base64')), c.image_sha256, c.id);
      }
      const [w,h] = sizes[c.image_sha256];
      this.naturalWidth = badImage ? w+1 : w; this.naturalHeight = h; this.onload?.(); } get src() {return this.url;} },
    Blob, URL: { createObjectURL: blob => blob, revokeObjectURL() {} },
    setTimeout: f => f(), confirm: () => confirm,
  };
  env.window = env;
  const context = vm.createContext(env);
  const run = js => vm.runInContext(js,context,{filename:'Review.html'});
  run(html.match(/<script>([\s\S]*?)<\/script>/)[1]);
  return {ids, run, storage, downloads, env,
          current: () => run('current.id'), backup: () => clone(run('backup()'))};
}

function checkZoom(c, el, run) {
  function containsPoints(points) {
    const {image,args} = el.detail.getContext();
    assert(image === full.image, 'Detail image differs from full photo');
    assert.deepEqual(args,[0,0,c.width,c.height]);
    const box = run('view');
    const w = el.detail.clientWidth/box.s, h = el.detail.clientHeight/box.s;
    const x = box.x-w/2, y = box.y-h/2;
    assert(w > 0 && h > 0);
    for (const [u,v] of points)
      assert(u >= x-1e-6 && u <= x+w+1e-6 && v >= y-1e-6 && v <= y+h+1e-6,
             c.id + ' clipped at ' + [u,v] + ' view ' + [x,y,w,h]);
  }
  function zoom(key, points) {
    assert(el.mark.children.some(o => o.value === String(key)), 'Zoom option ' + key + ' for ' + c.id);
    el.mark.change(key);
    containsPoints(points);
  }
  const full = el.full.getContext();
  assert(full.image?.startsWith(prefix), c.id);
  for (const [i,poly] of c.draft.polygons.entries()) {
    zoom(i+1,poly);
    const code = 'P'+String(i+1).padStart(2,'0');
    const label=code+(c.visual_status[i]?' · '+c.visual_status[i]:'');
    assert.equal(el.mark.children.find(o=>o.value===String(i+1)).textContent,label,c.id);
    assert.equal(el.detailTitle.textContent,'Detail · '+label,c.id);
  }
  for (const [i,a] of c.alerts.entries())
    zoom(-i-1,a.edge.flatMap(([x,y,u,v]) => [[x*c.width/128,y*c.height/128],[u*c.width/128,v*c.height/128]]));
  if (c.draft.polygons.length > 1) {
    zoom(0,c.draft.polygons.flat());
    el.step.click();
    assert.equal(el.mark.value,'1');
  }
  const ref = clone(run('view'));
  el.plus.click();
  assert(run('view.s') > ref.s);
  el.minus.click();
  el.fit.click();
  assert.deepEqual(clone(run('view')),ref);
  const polys = c.draft.polygons;
  if (polys.length) el.outline.change(false);
  const layers = color => full.paths.filter(p => p.color === color).map(p => p.points);
  const outlines = () => layers('#20eafa');
  const alerts = () => layers('#ffaf36');
  el.alert.change(false);
  assert.deepEqual([outlines(), alerts()], [[],[]]);
  el.alert.change(true);
  assert.deepEqual(alerts(), c.alerts.map(a => a.edge.flatMap(([x,y,u,v]) =>
    [[x*c.width/128,y*c.height/128],[u*c.width/128,v*c.height/128]])));
  assert.deepEqual(outlines(),[]);
  el.alert.change(false);
  if (polys.length) el.outline.change(true);
  assert.deepEqual(outlines(),polys);
  assert.deepEqual(alerts(),[]);
  el.alert.change(true);
  assert.equal(alerts().length,c.alerts.length);
  assert.deepEqual(outlines(),polys);
}


function select(page, c) {
  if (page.run('current.group') !== c.group) page.ids[c.group].click();
  assert(page.ids.jump.children.some(o => o.value === c.id));
  page.ids.jump.change(c.id);
  assert.equal(page.current(), c.id);
}
function writeNote(page, note) {
  const input = page.ids.notes;
  input.value = note;
  input.oninput({target:input});
}
async function download(page) {
  const n = page.downloads.length;
  page.ids.export.click();
  assert.equal(page.downloads.length, n+1);
  const file = page.downloads[n];
  assert.equal(file.type,'application/json');
  const text = await file.text();
  assert(!text.includes(prefix));
  assert.deepEqual(JSON.parse(text), page.backup());
  assert.match(text, /"schema":\s*"leafy-outline-review\/v[12]"/);
  return file;
}
async function upload(page, file, expected = /imported/i) {
  page.ids.import.click();
  page.ids.file.files = [file];
  await page.ids.file.onchange({target:page.ids.file});
  assert.match(page.ids.notice.textContent, expected);
}

// Convert full-resolution targets into viewport coordinates independently of
// the page's event conversion. Use real canvas offsets and a non-unit DPR.
function eventAt(page, target, id='detail') {
  const canvas = page.ids[id], rect = canvas.getBoundingClientRect();
  const box = page.run(id === 'detail' ? 'view' : 'overview');
  const offsetX=rect.width/2 + (target[0]-box.x)*box.s;
  const offsetY=rect.height/2 + (target[1]-box.y)*box.s;
  assert(offsetX>=0 && offsetX<=rect.width && offsetY>=0 && offsetY<=rect.height,
         'Off-canvas target '+target+' in '+JSON.stringify(box));
  return {offsetX,offsetY,clientX:offsetX+rect.left, clientY:offsetY+rect.top,
          pointerId:7,isPrimary:true,pointerType:'mouse',button:0,buttons:1,
          preventDefault(){},target:canvas};
}
function gesture(page,start,end) {
  const canvas=page.ids.detail, a=eventAt(page,start), b=end?eventAt(page,end):a;
  canvas.onpointerdown(a);
  if (end) canvas.onpointermove(b);
  canvas.onpointerup({...b,buttons:0});
  if (canvas.hasPointerCapture(7)) {
    canvas.releasePointerCapture(7);
    canvas.onlostpointercapture?.({...b,buttons:0});
  }
}
function centre(page,x,y) {
  page.ids.full.onclick(eventAt(page,[x,y],'full'));
}
function geometry(page) {return clone(page.run('polygons()'));}
function currentAnswer(page) {return page.backup().cases.find(c=>c.id===page.current());}
function enter(page) {
  page.ids.edit.click();
  for (const key of ['accept','changes','none','unsure','next','import','export'])
    assert(page.ids[key].disabled||page.ids[key].hidden,key+' available during edits');
}
function addPolygon(page,points) {
  const el=page.ids;
  el.newPolygon.click();
  for (const point of points) gesture(page,point);
  el.closePolygon.click();
  assert.deepEqual(geometry(page).at(-1),points);
}
function layer(page,polygons) {
  for (const key of ['full','detail'])
    assert.deepEqual(page.ids[key].getContext().paths.filter(p=>p.color==='#20eafa'&&p.points.length).map(p=>p.points),polygons);
}
async function main() {
  const storage = new Map();
  const legacy = openPage(v1);
  const original = openPage(canonical,{storage});
  const clean = original.backup(), expected = clone(clean);
  const page = openPage(portable,{storage}), el = page.ids;
  const localKey = original.run('storageKey'), portableKey = page.run('storageKey');
  assert.notEqual(localKey,portableKey);
  assert.deepEqual([...storage.keys()],[localKey, portableKey]);
  const untouched = storage.get(localKey);
  assert.deepEqual(page.backup(),clean);
  assert.equal(clean.schema,'leafy-outline-review/v2');
  const {cases} = expected;
  const migrated = legacy.backup();
  assert.equal(migrated.schema,'leafy-outline-review/v1');
  migrated.schema=clean.schema;
  for (const c of migrated.cases) c.edited_polygons=null;
  assert.deepEqual(migrated, clean);
  const regions = cases.filter(c=>c.group === 'regions');
  const blast = cases.filter(c=>c.group === 'blast');
  assert.deepEqual([cases.length,regions.length,blast.length],[107,92,15]);
  assert.equal(new Set(cases.map(c=>c.id)).size,107);
  assert.equal(new Set(cases.map(c=>c.image_sha256)).size,85);
  assert.equal(cases.flatMap(c=>c.draft.polygons).length,133);
  assert.equal(cases.flatMap(c=>c.alerts).length,111);
  for (const c of cases) {
    assert.equal(c.decision,null);
    assert.equal(c.notes,'');
    assert.deepEqual(c.alert_decisions,c.group==='regions' ? {} :
      Object.fromEntries(c.alerts.map(a=>[a.region_id,null])));
    assert.deepEqual(sizes[c.image_sha256],[c.width,c.height]);
    assert.equal(digest(fs.readFileSync(path.resolve(path.dirname(reference),c.original))),c.image_sha256);
    select(page,c);
    assert.equal(el.load.textContent,'');
    assert.equal(el.accept.hidden,!c.draft.polygons.length);
    checkZoom(c,el,page.run);
  }
  assert.deepEqual(page.backup(),clean);
  console.log('PASS isolated HTML, 85 original hashes and sizes, identical v1 drafts, 107 pending cases, 133 polygons, 111 alerts, zoom and layer controls');

  el.auto.checked = false;
  const region=cases[0], blank=cases.find(c=>c.id==='Healthy0600-R01');
  const photo=cases.find(c=>c.id==='Rifat0218');
  const empty=regions.find(c=>c!==region && c.draft.polygons.length===1);
  select(page,region);
  writeNote(page,region.notes='VM only "Δ" with newline\n<text> & commas, 7');
  el.accept.click();
  region.decision='accept';
  enter(page);
  const draft=clone(region.draft.polygons);
  const moved=clone(draft), inserted=clone(draft);
  moved[0][4]=[820.80,451.32];
  inserted[0]=clone(moved[0]);
  inserted[0].splice(4,0,[818,428]);
  centre(page,812,437);
  el.plus.click();
  el.plus.click();
  const initial=clone(page.run('view'));
  el.detail.onwheel({...eventAt(page,[812,437]),deltaY:-120});
  assert(page.run('view.s')>initial.s);
  gesture(page,[865,440],[852,443]);
  const box=page.run('view');
  assert(Math.abs(box.x-825)<1e-6 && Math.abs(box.y-434)<1e-6);
  assert.deepEqual(geometry(page), draft);
  gesture(page,draft[0][4],moved[0][4]);
  assert.deepEqual(geometry(page),moved);
  el.undoEdit.click();
  assert.deepEqual(geometry(page),draft);
  gesture(page,draft[0][4],moved[0][4]);
  gesture(page,inserted[0][4]);
  assert.deepEqual(geometry(page),inserted);
  gesture(page,inserted[0][4]);
  el.removePoint.click();
  assert.deepEqual(geometry(page),moved);
  el.undoEdit.click();
  assert.deepEqual(geometry(page),inserted);
  el.saveEdits.click();
  region.edited_polygons=inserted;
  region.decision=null;
  assert.deepEqual(currentAnswer(page),region);
  layer(page,inserted);
  enter(page);
  el.restoreDraft.click();
  assert.deepEqual(geometry(page),draft);
  el.cancelEdits.click();
  assert.deepEqual(currentAnswer(page),region);
  el.accept.click();
  region.decision='accept';
  assert.deepEqual(currentAnswer(page),region);
  console.log('PASS zoom, wheel, full-photo centering, pan, subpixel vertex movement, edge insertion, point removal, undo, save, decision reset, restore and cancel');

  select(page,blank);
  writeNote(page,blank.notes='New shapes on a previously blank case');
  el.none.click();
  enter(page);
  centre(page,1800,1900);
  const first=[[1783.5,1891],[1797,1891],[1797,1909],[1784,1909]];
  const second=[[1804,1891],[1817,1895],[1810,1908]];
  addPolygon(page,first);
  addPolygon(page,second);
  blank.edited_polygons=[first,second];
  el.saveEdits.click();
  assert.deepEqual(currentAnswer(page),blank);
  layer(page,blank.edited_polygons);
  assert(!el.accept.hidden);
  el.mark.change(2);
  el.accept.click();
  blank.decision='accept';
  el.undo.click();
  blank.decision=null;
  assert.deepEqual(currentAnswer(page),blank);
  el.accept.click();
  blank.decision='accept';
  assert.deepEqual(currentAnswer(page),blank);
  select(page,empty);
  writeNote(page,empty.notes='Pending note after clearing all outlines');
  enter(page);
  gesture(page,empty.draft.polygons[0][0]);
  el.deletePolygon.click();
  assert.deepEqual(geometry(page),[]);
  el.undoEdit.click();
  assert.deepEqual(geometry(page),empty.draft.polygons);
  gesture(page,empty.draft.polygons[0][0]);
  el.deletePolygon.click();
  el.saveEdits.click();
  empty.edited_polygons=[];
  assert.deepEqual(currentAnswer(page),empty);
  assert(el.accept.hidden||el.accept.disabled);
  layer(page,[]);
  console.log('PASS two polygons added to a blank 3472 px image, accept, undo decision, delete last outline, undo edit, save empty pending case');

  select(page,photo);
  writeNote(page,photo.notes='Photo test\nSecond line');
  el.triggers.children[0].children[0].click();
  assert.equal(el.mark.value,'-1');
  el.triggers.children[0].children[2].change('partial');
  photo.alert_decisions[photo.alerts[0].region_id]='partial';
  el.mark.change(2);
  enter(page);
  gesture(page,photo.draft.polygons[1][3]);
  el.deletePolygon.click();
  photo.edited_polygons=[clone(photo.draft.polygons[0])];
  assert.deepEqual(geometry(page),photo.edited_polygons);
  el.saveEdits.click();
  layer(page,photo.edited_polygons);
  el.changes.click();
  photo.decision='changes';
  assert.deepEqual(page.backup(),expected);
  assert.equal(cases.filter(c=>c.decision===null).length,104);
  assert.equal(storage.get(localKey),untouched);
  const file = await download(page);
  const reloaded=openPage(portable,{storage});
  assert.deepEqual(reloaded.backup(),expected);
  assert.equal(reloaded.current(),photo.id);
  assert.equal(reloaded.ids.regions.textContent,'Regions 2/92');
  assert.equal(reloaded.ids.blast.textContent,'Blast photos 1/15');
  assert.equal(reloaded.ids.progress.textContent,'3 of 107 reviewed');
  assert.equal(reloaded.ids.triggers.children[0].children[2].value,'partial');
  for (const c of [photo,region,blank,empty]) {
    select(reloaded,c);
    assert.equal(reloaded.ids.notes.value,c.notes);
    layer(reloaded,c.edited_polygons);
  }
  assert.equal(reloaded.ids.status.textContent,'Pending');
  console.log('PASS selective deletion in blast photo, independent alert answer, Unicode notes, progress, 104 pending after reload and independent storage');
  const savedPortable=storage.get(portableKey);
  await upload(original,file);
  assert.deepEqual(original.backup(),expected);
  assert.equal(storage.get(portableKey),savedPortable);
  assert.deepEqual(openPage(canonical,{storage}).backup(),expected);
  original.ids.auto.checked=false;
  for(const c of [region,blank,photo,empty]){
    select(original,c);
    layer(original,c.edited_polygons);
    assert.deepEqual(geometry(original),c.edited_polygons);
  }
  original.ids.unsure.click();
  empty.decision='unsure';
  select(original,region);
  enter(original);
  original.ids.restoreDraft.click();
  original.ids.saveEdits.click();
  region.decision=null;
  region.edited_polygons=null;
  assert.deepEqual(original.backup(),expected);
  const returned=await download(original);
  const recipient=openPage(portable);
  await upload(recipient,returned);
  assert.deepEqual(recipient.backup(),expected);
  assert.deepEqual(openPage(portable,{storage:recipient.storage}).backup(),expected);
  console.log('PASS portable v2 JSON import into local v2, exact original coordinates on both canvases, restore draft, return to fresh portable page and reload');
  const invalidExamples=[
    obj=>obj.schema='unknown',
    obj=>obj.dataset='other',
    obj=>obj.cases[0].image_sha256='bad',
    obj=>obj.cases.at(-1).draft.polygons[0][0][0]+=1,
    obj=>obj.cases.pop(),
    obj=>obj.cases[0].notes=1,
    obj=>obj.cases.at(-1).alert_decisions={},
    obj=>obj.cases[0].decision='ok',
    obj=>{delete obj.cases[0].edited_polygons;},
    obj=>obj.cases[0].edited_polygons={},
    ...[
      [],[[1,2],[3,4]],[[1,2],[3,4],[5,6]],[[1,2],[3,4],[3,4],[4,1]],
      [[1,2],[3,4],[2,4],[3,2]],[[1,2],[3,4],[5,-2]],[[1,2],[3,4],[1945,3]],
      [[1,2],[3,4],['5',2]],[[1,2],[3,4],[5,null]],[[1,2],[3,4],[5,2,3]],
    ].map(poly=>obj=>obj.cases[0].edited_polygons=[poly]),
    obj=>Object.assign(obj.cases[0],{decision:'accept',edited_polygons:[]}),
  ];
  for(const target of [recipient,original]){
    const before=[...target.storage.entries()];
    for(const [i,mutate] of invalidExamples.entries()){
      const invalid=clone(clean);
      mutate(invalid);
      try { await upload(target,new Blob([JSON.stringify(invalid)]),/rejected/i); }
      catch(e) { console.error('Validation example '+i,invalid.cases[0].edited_polygons);throw e; }
      assert.deepEqual(target.backup(),expected);
      assert.deepEqual([...target.storage.entries()],before);
    }
    await upload(target,new Blob(['{"schema":']),/rejected/i);
    assert.deepEqual(target.backup(),expected);
    assert.deepEqual([...target.storage.entries()],before);
  }
  console.log('PASS both pages reject '+(invalidExamples.length+1)+' malformed files apiece without overwriting work');
  legacy.ids.auto.checked=false;
  select(legacy,region);
  writeNote(legacy,'Old “v1” review');
  legacy.ids.accept.click();
  select(legacy,blank);
  writeNote(legacy,'Pending legacy note');
  select(legacy,photo);
  legacy.ids.triggers.children[0].children[2].change('partial');
  legacy.ids.unsure.click();
  const oldFile=await download(legacy), oldExpected=legacy.backup();
  oldExpected.schema=clean.schema;
  for(const c of oldExpected.cases)c.edited_polygons=null;
  for(const target of [recipient,original]){
    await upload(target,oldFile);
    assert.deepEqual(target.backup(),oldExpected);
    select(target,blank);
    assert.equal(target.ids.notes.value,'Pending legacy note');
    select(target,photo);
    assert.equal(target.ids.triggers.children[0].children[2].value,'partial');
  }
  console.log('PASS authentic v1 JSON from predecessor page imported into both v2 pages with decisions, pending notes and alert ratings intact');

  const guards=openPage(portable), g=guards.ids;
  select(guards,blank);
  enter(guards);
  centre(guards,1800,1900);
  g.newPolygon.click();
  gesture(guards,first[0]);
  gesture(guards,first[1]);
  assert(g.closePolygon.disabled&&g.saveEdits.disabled);
  let warned=false;
  guards.env.onbeforeunload({preventDefault(){warned=true;}});
  assert(warned);
  gesture(guards,first[1]);
  assert.equal(g.hint.dataset.error,'yes');
  gesture(guards,first[3]);
  gesture(guards,first[2]);
  g.closePolygon.click();
  assert.equal(g.hint.dataset.error,'yes');
  assert.deepEqual(geometry(guards),[]);
  g.undoEdit.click();
  g.undoEdit.click();
  gesture(guards,first[2]);
  gesture(guards,first[3]);
  gesture(guards,first[0]);
  assert.deepEqual(geometry(guards),[first]);
  gesture(guards,first[0],first[2]);
  assert.deepEqual(geometry(guards),[first]);
  assert.equal(g.hint.dataset.error,'yes');
  g.detail.onpointerdown(eventAt(guards,first[0]));
  g.detail.onpointermove(eventAt(guards,[1781,1891]));
  g.detail.onpointercancel(eventAt(guards,[1781,1891]));
  assert.deepEqual(geometry(guards),[first]);
  g.newPolygon.click();
  gesture(guards,first[0]);
  g.cancelPolygon.click();
  g.saveEdits.click();
  const guardsFile=await download(guards);
  warned=false;
  guards.env.onbeforeunload({preventDefault(){warned=true;}});
  assert(!warned);
  const decline=openPage(canonical,{confirm:false});
  writeNote(decline,'Keep my work');
  const earlier=decline.backup();
  decline.ids.file.files=[guardsFile];
  await decline.ids.file.onchange();
  assert.deepEqual(decline.backup(),earlier);
  console.log('PASS unfinished, duplicate or crossing points, click-to-close, pointer cancellation, unload warning, declined import');

  const all=openPage(portable), fullExpected=clone(clean);
  all.ids.auto.checked=false;
  for(const c of fullExpected.cases){
    select(all,c);
    enter(all);
    const x=c.width/2,y=c.height/2;
    for(let i=0;i<15 && all.run('view.s')<2;i++) all.ids.plus.click();
    for(let i=0;i<15 && all.run('view.s')>5;i++) all.ids.minus.click();
    centre(all,x,y);
    const triangle=[[x-15.25,y-15],[x+15,y],[x-15,y+15.5]];
    addPolygon(all,triangle);
    all.ids.saveEdits.click();
    assert(all.ids.editor.hidden,'Failed to save '+c.id+' '+all.ids.hint.textContent);
    c.edited_polygons=[...clone(c.draft.polygons),triangle];
    layer(all,c.edited_polygons);
    all.ids.accept.click();
    c.decision='accept';
  }
  assert.equal(all.ids.progress.textContent,'107 of 107 reviewed');
  assert(all.ids.pending.disabled);
  assert.deepEqual(all.backup(),fullExpected);
  const complete=await download(all);
  const received=openPage(canonical);
  await upload(received,complete);
  assert.deepEqual(received.backup(),fullExpected);
  const opened=openPage(canonical,{storage:received.storage});
  assert.deepEqual(opened.backup(),fullExpected);
  for(const c of fullExpected.cases){
    select(opened,c);
    assert.equal(opened.ids.status.textContent,'Accepted');
    layer(opened,c.edited_polygons);
  }
  console.log('PASS new triangle and acceptance on each of 107 cases, import all 240 polygons into local v2, reload and check canvas geometry');
  const broken = openPage(portable,{badImage:true});
  for (const key of ['accept','changes','none','unsure','edit']) assert(broken.ids[key].disabled);
  for (const get of [()=>null,()=>{throw Error('read denied');}]) {
    const offline = openPage(portable,{storage:{get,set(){throw Error('write denied');}}});
    offline.ids.unsure.click();
    assert.match(offline.ids.saved.textContent,/unavailable/i);
    assert.match(markup, /Export before closing.*?id="saved"/i);
    const rescue = JSON.parse(await (await download(offline)).text());
    assert.equal(rescue.cases[0].decision,'unsure');
  }
  console.log('PASS wrong dimensions block decisions, read and write storage failures warn and still permit JSON export');
}
main().catch(error=>{console.error(error);process.exitCode=1;});
