'use strict';
// Run with Node from any directory. No npm, browser, real storage, or file writes.
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const assert = require('node:assert/strict');
const { createHash } = require('node:crypto');
const root = path.join(__dirname, '..');
const read = file => fs.readFileSync(path.resolve(root, file), 'utf8').replace(/^\uFEFF/, '');
const digest = file => createHash('sha256').update(fs.readFileSync(path.resolve(root, file))).digest('hex');
const html = read('Review.html');
const clone = x => JSON.parse(JSON.stringify(x));

assert.match(html, /default-src 'none'/);
assert.match(html, /Training stays paused/);
assert.doesNotMatch(html, /<(?:script|img)\b[^>]*\bsrc=|\b(?:fetch|XMLHttpRequest|WebSocket|sendBeacon|Worker|importScripts)\s*\(/);

// All three source CSVs have plain, unquoted fields. Fail closed on format changes.
function rows(file) {
  const csv = read('../24_Vetted_Training/' + file + '.csv').trim();
  assert(!csv.includes('"'), 'Quoted CSV requires a CSV reader');
  const [header, ...lines] = csv.split(/\r?\n/).map(line => line.split(','));
  return lines.map(cells => {
    assert.equal(cells.length, header.length);
    return Object.fromEntries(header.map((key, i) => [key, cells[i]]));
  });
}
const regions = rows('Reannotation/regions').sort((a,b) => a.order - b.order);
const photos = rows('Blast_Check/photos').sort((a,b) => a.rank - b.rank);
const triggers = rows('Blast_Check/regions');
const drafts = ['A', 'B', 'Blast'].flatMap(dir => JSON.parse(read(dir + '/drafts.json')));
assert.deepEqual([regions.length, photos.length, triggers.length, drafts.length], [92,15,19,107]);
const beyond = new Set();
function checkCases(cases) {
  assert.equal(cases.length, 107);
  assert.equal(new Set(cases.map(c => c.id)).size, 107);
  for (const [i, row] of [...regions, ...photos].entries()) {
    const c = cases[i];
    const dir = '../24_Vetted_Training/' + (row.region_id ? 'Reannotation/' : 'Blast_Check/');
    assert.equal(c.id, row.region_id || row.image_id);
    assert.equal(c.order, Number(row.order || row.rank));
    assert.equal(c.group, row.region_id ? 'regions' : 'blast');
    assert.equal(c.width, Number(row.width));
    assert.equal(c.height, Number(row.height));
    assert.equal(path.resolve(root, c.original), path.resolve(root, dir, row.original));
    assert.equal(digest(c.original), row.image_sha256);
    assert.equal(c.image_sha256, row.image_sha256);
    assert.match(c.draft_sha256, /^[a-f0-9]{64}$/);
    assert.deepEqual(c.draft, drafts.find(d => (d.region_id || d.image_id) === c.id));
    const alerts = row.region_id ? [row] : triggers.filter(t => t.image_id === row.image_id);
    assert.deepEqual(c.alerts.map(a => a.region_id), alerts.map(a => a.region_id));
    for (const [j,a] of alerts.entries()) {
      const alert = c.alerts[j];
      assert.equal(alert.mask_sha256, digest(dir + (a.trigger_mask || a.mask)));
      assert(alert.edge.length && alert.edge.flat().every(n => n >= 0 && n <= 128));
    }
    if (row.region_id) {
      const x = +row.crop_x, y = +row.crop_y, side = +row.crop_size;
      if (c.draft.polygons.flat().some(([u,v]) => u < x || v < y || u >= x+side || v >= y+side))
        beyond.add(c.id);
    }
  }
  assert.equal(beyond.size, 4);
  console.log('PASS source IDs, queue order, image and mask hashes, and draft contents');
}

function checkLinks(cases) {
  for (const name of ['regions','blast']) {
    const csv = read(name + '.csv');
    const targets = [...csv.matchAll(/Review\.html#([\w-]+)/g)].map(m => m[1]);
    const group = cases.filter(c => c.group === name);
    assert.deepEqual(targets,group.flatMap(c => c.alerts.map(() => c.id)));
    for (const c of group) {
      assert.equal(openPage({hash:'#' + c.id}).current(), c.id);
      if (name === 'blast') {
        const qc = 'Blast/QC/' + c.id + '.png';
        assert(csv.includes(qc));
        assert(fs.existsSync(path.resolve(root,qc)));
      }
    }
  }
  console.log('PASS CSV links, 107 direct case opens, and 15 Blast closeups');
}


// Mimic only the DOM operations used by this page. Capture canvas geometry and
// download payloads so the checks exercise actual event handlers in the HTML.
function openPage({ hash = '', storage = new Map(), confirm = true, badImage = false } = {}) {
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
      assert(!this.disabled && !this.hidden, 'Unavailable button ' + this.id);
      if (this.tagName === 'A' && this.download) downloads.push(this.href);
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
  const location = {hash};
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
      this.naturalWidth = badImage ? c.width+1 : c.width; this.naturalHeight = c.height; this.onload?.(); } get src() {return this.url;} },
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
    assert.equal(image, c.original);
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
  assert.equal(full.image,c.original);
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


async function main() {
  const page = openPage(), el = page.ids;
  const {cases, dataset} = clone(page.run('data'));
  checkCases(cases);
  checkLinks(cases);
  const broken = openPage({badImage:true});
  assert(broken.ids.accept.disabled && broken.ids.changes.disabled && broken.ids.none.disabled && broken.ids.unsure.disabled);
  assert.match(broken.ids.load.textContent,/unavailable/i);
  const partial = openPage({storage:{get: () => {throw Error('blocked');}}});
  assert.match(partial.ids.saved.textContent,/unavailable/i);
  partial.ids.accept.onclick({detail:1,isTrusted:true});
  assert.equal(partial.current(),cases[1].id);
  partial.ids.accept.onclick({detail:2,isTrusted:true});
  assert.equal(partial.backup().cases[1].decision,null);
  partial.ids.auto.checked = false;
  partial.ids.changes.click();
  assert.equal(partial.current(),cases[1].id);
  partial.ids.pending.click();
  assert.equal(partial.current(),cases[2].id);
  const initial = page.backup();
  assert.equal(initial.dataset, dataset);
  assert.equal(initial.cases.length, cases.length);
  for (const [i,record] of initial.cases.entries()) {
    const c = cases[i];
    assert.equal(record.id, c.id);
    assert.equal(record.draft_sha256, c.draft_sha256);
    assert.equal(record.image_sha256, c.image_sha256);
    assert.equal(record.decision, null);
    assert.equal(record.notes, '');
    assert.deepEqual(record.alert_decisions,
      c.group === 'regions' ? {} : Object.fromEntries(c.alerts.map(a => [a.region_id,null])));
  }
  const select = c => {
    if (page.run('current.group') !== c.group) el[c.group].click();
    assert(el.jump.children.some(o => o.value === c.id));
    el.jump.change(c.id);
    assert.equal(page.current(), c.id);
  };
  assert.equal(page.current(), cases[0].id);
  el.next.click();
  assert.equal(page.current(), cases[1].id);
  el.back.click();
  assert.equal(page.current(), cases[0].id);
  for (const c of cases) {
    select(c);
    assert.equal(el.alert.checked,!c.draft.polygons.length);
    assert.equal(el.outline.checked,!!c.draft.polygons.length);
    assert.equal(el.changes.textContent,c.draft.polygons.length ? 'Needs changes' : 'Needs tracing');
    assert.equal(el.accept.hidden, !c.draft.polygons.length);
    assert.equal(el.none.textContent,c.draft.status === 'no_lesion' ? 'Agree, no lesion' : 'No lesion');
    checkZoom(c,el,page.run);
  }
  assert.deepEqual(page.backup().cases, initial.cases);
  console.log('PASS all pending, navigation, zoom and overlays, including ' + beyond.size + ' cases beyond prior crops');
  const record = c => page.backup().cases.find(r => r.id === c.id);
  const note = 'A "quoted" note\nΔ <plain text> & 7';
  select(cases[0]);
  el.notes.value = note;
  el.notes.oninput({target:el.notes});
  el.blast.click();
  assert.equal(el.notes.value, '');
  select(cases[0]);
  assert.equal(el.notes.value, note);
  assert.equal(record(cases[0]).decision, null);
  el.accept.click();
  assert.equal(record(cases[0]).decision, 'accept');
  el.undo.click();
  assert.equal(record(cases[0]).decision, null);
  assert.equal(record(cases[0]).notes, note);
  const buttons = {accept:'accept', changes:'changes', none:'no_lesion', unsure:'unsure'};
  let numAlert = 0;
  for (const [i,c] of cases.entries()) {
    select(c);
    const button = c.draft.polygons.length ? Object.keys(buttons)[i%4] :
                   c.draft.status === 'no_lesion' ? 'none' : 'unsure';
    el[button].click();
    assert.equal(record(c).decision, buttons[button]);
    if (c.group === 'blast') {
      select(c);
      for (const [j,a] of c.alerts.entries()) {
        const [btn,,sel] = el.triggers.children[j].children;
        assert.equal(sel.value,'');
        btn.click();
        assert.equal(el.mark.value,String(-j-1));
        const value = ['overlap','partial','miss','unsure'][numAlert++%4];
        sel.change(value);
        assert.equal(record(c).alert_decisions[a.region_id],value);
        assert.equal(record(c).decision, buttons[button]);
      }
    }
  }
  assert.equal(numAlert,19);
  for (const [id,n] of [['regions',92],['blast',15]]) {
    el[id].click();
    assert(el.pending.disabled);
    assert.equal(el.progress.textContent,n+' of '+n+' reviewed');
  }
  console.log('PASS independent decisions, notes, undo, and completion');
  el.export.click();
  const exported = JSON.parse(await page.downloads.at(-1).text());
  assert.deepEqual(exported.cases,page.backup().cases);
  assert.deepEqual(openPage({storage: page.storage}).backup().cases, exported.cases);
  const declined = openPage({storage:page.storage,confirm:false});
  declined.run('restore('+JSON.stringify(initial)+')');
  assert.deepEqual(declined.backup().cases,exported.cases);
  const restored = openPage();
  async function upload(payload) {
    const file = restored.ids.file;
    file.files = [{text: async () => JSON.stringify(payload)}];
    await file.onchange({target:file});
  }
  await upload(exported);
  assert.deepEqual(restored.backup().cases, exported.cases);
  for (const alter of [
    f => f.schema = 'wrong',
    f => f.cases[0].draft.polygons[0][0][0] += 1,
    f => f.cases[0].id = 'unknown',
    f => f.cases.at(-1).alert_decisions[cases.at(-1).alerts[0].region_id] = ['overlap'],
    f => f.dataset = 'other',
    f => f.cases.pop(),
    f => f.cases[1] = f.cases[0],
    f => f.cases[0].image_sha256 = 'bad',
    f => f.cases[1].draft_sha256 = 'bad',
    f => f.cases[2].decision = 'yes',
    f => f.cases[3].notes = {},
    f => f.cases[cases.findIndex(c => !c.draft.polygons.length)].decision = 'accept',
    f => f.cases.at(-1).alert_decisions = {},
  ]) {
    const invalid = clone(initial);
    alter(invalid);
    await upload(invalid);
    assert.match(restored.ids.notice.textContent,/rejected/i,String(alter));
    assert.deepEqual(restored.backup().cases, exported.cases, String(alter));
  }
  console.log('PASS export, reload, restore, and atomic rejection of invalid backups');
}
main().catch(e => { console.error(e); process.exitCode = 1; });

