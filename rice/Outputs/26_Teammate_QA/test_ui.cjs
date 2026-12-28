'use strict';
// Invoked by check.py for a trusted, locally built package. DOM and
// geometry checks adapted from ../25_Draft_Review/QA/test_ui.cjs.
const fs = require('node:fs');
const path = require('node:path');
const {pathToFileURL} = require('node:url');
const vm = require('node:vm');
const assert = require('node:assert/strict');
const {createHash} = require('node:crypto');
const digest = bytes => createHash('sha256').update(bytes).digest('hex');
const clone = obj => JSON.parse(JSON.stringify(obj));
const sizes = JSON.parse(fs.readFileSync(0, 'utf8'));
const reference = path.resolve(__dirname, '../25_Draft_Review/Review.html');
const canonical = fs.readFileSync(reference,'utf8');
const portable = fs.readFileSync(process.argv[2],'utf8');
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
        rect() {}, setTransform() {}, translate() {}, scale() {},
        fillRect() {}, strokeRect() {}, fillText() {}
      };
    }
  }
  for (const [,tag,attrs,id] of html.matchAll(/<(\w+)([^>]*?\sid="([^"]+)"[^>]*)>/g)) {
    assert(!ids[id], 'Duplicate element ' + id);
    ids[id] = Object.assign(new Element(tag,attrs), {id});
  }
  const document = {
    getElementById(id) { assert(ids[id], 'Missing ' + id); return ids[id]; },
    createElement(tag) { return new Element(tag); },
    body: new Element('body'),
  };
  const location = {hash, href: pathToFileURL(html === portable ? process.argv[2] : reference).href};
  const env = {
    document, location, addEventListener() {},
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
  return {ids, run, storage, downloads,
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
  for (const [i,poly] of c.draft.polygons.entries()) zoom(i+1,poly);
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
  return file;
}
async function upload(page, file, expected = /imported/i) {
  page.ids.import.click();
  page.ids.file.files = [file];
  await page.ids.file.onchange({target:page.ids.file});
  assert.match(page.ids.notice.textContent, expected);
}
async function main() {
  const storage = new Map();
  const original = openPage(canonical,{storage});
  const clean = original.backup(), expected = clone(clean);
  const page = openPage(portable,{storage}), el = page.ids;
  const localKey = original.run('storageKey'), portableKey = page.run('storageKey');
  assert.notEqual(localKey,portableKey);
  assert.deepEqual([...storage.keys()],[localKey, portableKey]);
  const untouched = storage.get(localKey);
  assert.deepEqual(page.backup(),clean);
  const {cases} = expected;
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
  console.log('PASS isolated HTML, 85 original hashes and sizes, 107 pending cases, 133 polygons, 111 alerts, zoom and layer controls');

  el.auto.checked = false;
  const region = regions.find(c=>c.draft.polygons.length);
  const unmarked = regions.find(c=>!c.draft.polygons.length);
  const photo = blast.find(c=>c.alerts.length > 1);
  select(page,region);
  writeNote(page,region.notes='VM only "Δ" with newline\n<text> & commas, 7');
  el.accept.click();
  region.decision='accept';
  select(page,unmarked);
  writeNote(page,unmarked.notes='Pending note only');
  select(page,photo);
  writeNote(page,photo.notes='Photo test\nSecond line');
  el.triggers.children[0].children[0].click();
  assert.equal(el.mark.value,'-1');
  el.triggers.children[0].children[2].change('partial');
  photo.alert_decisions[photo.alerts[0].region_id]='partial';
  el.changes.click();
  photo.decision='changes';
  assert.deepEqual(page.backup(),expected);
  assert.equal(cases.filter(c=>c.decision === null).length,105);
  assert.equal(storage.get(localKey),untouched);
  const file = await download(page);
  const reloaded = openPage(portable,{storage});
  assert.deepEqual(reloaded.backup(),expected);
  assert.equal(reloaded.current(),photo.id);
  assert.equal(reloaded.ids.regions.textContent,'Regions 1/92');
  assert.equal(reloaded.ids.blast.textContent,'Blast photos 1/15');
  assert.equal(reloaded.ids.progress.textContent,'2 of 107 reviewed');
  assert.equal(reloaded.ids.notes.value,photo.notes);
  assert.equal(reloaded.ids.triggers.children[0].children[2].value,'partial');
  for (const c of [region,unmarked]) {
    select(reloaded,c);
    assert.equal(reloaded.ids.notes.value,c.notes);
  }
  assert.equal(reloaded.ids.status.textContent,'Pending');
  console.log('PASS both tabs, Unicode notes including pending note, independent alert answer, 105 pending after reload and separate storage keys');

  const savedPortable = storage.get(portableKey);
  await upload(original,file);
  assert.deepEqual(original.backup(),expected);
  assert.equal(storage.get(portableKey),savedPortable);
  assert.deepEqual(openPage(canonical,{storage}).backup(),expected);
  original.ids.auto.checked=false;
  select(original,unmarked);
  original.ids.unsure.click();
  unmarked.decision='unsure';
  const returned = await download(original);
  const recipient = openPage(portable);
  await upload(recipient,returned);
  assert.deepEqual(recipient.backup(),expected);
  assert.deepEqual(openPage(portable,{storage:recipient.storage}).backup(),expected);
  console.log('PASS portable JSON download to canonical import, canonical edit and download to fresh portable import, both reloads');
  for (const target of [recipient,original]) {
    const before = [...target.storage.entries()];
    for (const mutate of [
      obj=>obj.dataset='other',
      obj=>obj.cases[0].image_sha256='bad',
      obj=>obj.cases.at(-1).draft.polygons[0][0][0] += 1,
      obj=>obj.cases.pop(),
    ]) {
      const invalid = clone(clean);
      mutate(invalid);
      await upload(target,new Blob([JSON.stringify(invalid)]),/rejected/i);
      assert.deepEqual(target.backup(),expected);
      assert.deepEqual([...target.storage.entries()],before);
    }
  }
  console.log('PASS both versions reject mismatched dataset, image, coordinates and missing case without state loss');

  const broken = openPage(portable,{badImage:true});
  for (const key of ['accept','changes','none','unsure']) assert(broken.ids[key].disabled);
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

