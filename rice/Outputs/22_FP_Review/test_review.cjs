// Run with node test_review.cjs. No package installs, browser profile, or writes.
'use strict';
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const html = fs.readFileSync(path.join(__dirname, 'Review.html'), 'utf8');
const script = new vm.Script(html.match(/<script>\s*([\s\S]*?)<\/script>/)[1], {filename: 'Review.html'});
const payload = html.match(/id="data">([\s\S]*?)<\/script>/)[1];
const {rows, cats, hash} = JSON.parse(payload);
const byID = row => row.region_id;
const key = 'Leafy_FP_' + hash;
assert.equal(hash, 'c8640083b13dc0054d68fc0ed7bf7184d7f12895855a54067aa04ee945695110');
assert.equal(rows.length, 194);
assert.equal(new Set(rows.map(byID)).size, 194);
assert.equal(new Set(rows.map(r => r.image_id)).size, 108);

// Build the previous UI's v1 payload independently of the current snapshot code.
function legacy() {
  return {
    schema: 'leafy-region-review/v1', dataset: hash, exported_at: '2026-01-01T00:00:00.000Z',
    training_authorized: false,
    regions: rows.map(({image_id, region_id, image_sha256, mask_sha256, category, second_category, priority}) =>
      ({image_id, region_id, image_sha256, mask_sha256, proposed_category: category, second_category,
        priority, category, decision: 'pending', notes: ''}))
  };
}
const old = legacy();
Object.assign(old.regions[0], {decision: 'approve_fp', category: 'damage', notes: 'old note\n<test> \u2713'});
old.regions[2].decision = 'reject_fp';
old.regions[3].decision = 'hold';

class Element {
  constructor(tag = 'div') {
    Object.assign(this, {tag, value: '', textContent: '', className: '', children: [], style: {}, dataset: {},
      listeners: {}, clientWidth: 360, clientHeight: 340, hidden: false, open: false, disabled: false});
    this.classList = {
      toggle: (name, on) => {
        const classes = new Set(this.className.split(/\s+/).filter(Boolean));
        if (on ?? !classes.has(name)) classes.add(name); else classes.delete(name);
        this.className = [...classes].join(' ');
      },
      add: name => this.classList.toggle(name, true),
      remove: name => this.classList.toggle(name, false)
    };
  }
  getAttribute(name) { return this[name] ?? null; }
  setAttribute(name, value) { this[name] = String(value); }
  matches(selector) {
    return selector.split(',').some(s => s.trim() === this.tag || (s[0] === '.' && this.className.split(' ').includes(s.slice(1))));
  }
  querySelectorAll(selector) { return this.children.filter(c => c.matches(selector)); }
  querySelector(selector) { return this.querySelectorAll(selector)[0]; }
  append(...children) { for (const c of children) { c.parentNode = this; this.children.push(c); } }
  add(c) { this.append(c); }
  replaceChildren(...children) { this.children = []; this.append(...children); }
  remove() { this.parentNode.children = this.parentNode.children.filter(c => c !== this); }
  addEventListener(type, fn) { (this.listeners[type] ??= []).push(fn); }
  fire(type, attrs = {}) {
    const event = {target: this, preventDefault() {}, ...attrs};
    for (const fn of this.listeners[type] ?? []) fn.call(this, event);
    return this['on' + type]?.(event);
  }
  click(detail = 1) { if (!this.disabled) return this.fire('click', {detail}); }
  focus() {}
}

function start(store = new Map(), hash = '', cached = true) {
  const elements = {};
  for (const [,tag,attrs,id] of html.matchAll(/<(\w+)([^>]*\bid="([^"]+)"[^>]*)>/g)) {
    const el = elements[id] = new Element(tag);
    for (const attr of ['hidden','open','disabled']) el[attr] = new RegExp('\\s' + attr + '\\b').test(attrs);
    for (const [,name,value] of attrs.matchAll(/([\w-]+)="([^"]*)"/g)) el.setAttribute(name, value);
  }
  const get = id => { assert.ok(elements[id], 'Missing #' + id); return elements[id]; };
  get('data').textContent = payload;
  const createElement = tag => {
    const el = new Element(tag);
    if (tag === 'img') Object.assign(el, {complete: cached, naturalWidth: cached ? 512 : 0});
    return el;
  };
  const document = Object.assign(new Element(), {getElementById: get, createElement,
    createElementNS: (_,tag) => new Element(tag), title: 'Review'});
  const location = {hash};
  let download, consent = true;
  const env = vm.createContext({
    document, location, window: new Element(), history: {replaceState: (_,title,h) => location.hash = h},
    localStorage: {getItem: k => store.get(k) ?? null, setItem: (k,v) => store.set(k,v)},
    Option: class extends Element { constructor(label, value) { super('option'); this.value = value; this.textContent = label; } },
    Blob, URL: {createObjectURL(blob) { download = blob; return 'blob:test'; }, revokeObjectURL() {}},
    setTimeout: fn => fn(), confirm: () => consent
  });
  script.runInContext(env);
  const read = expression => vm.runInContext(expression, env);
  return {
    get, store, read, current: () => read('current?.region_id'), snapshot: () => JSON.parse(read('JSON.stringify(snapshot())')),
    click: (id,detail) => { assert.ok(!get(id).disabled, id + ' disabled'); get(id).click(detail); },
    edit(id, value) { const el = get(id); el.value = value; el.fire('input'); el.fire('change'); },
    async export(id = 'export') { download = null; get(id).click(); return JSON.parse(await download.text()); },
    async import(text, allow = true) {
      consent = allow;
      get('import').click();
      get('picker').files = [{text: async () => text}];
      await get('picker').fire('change');
    }
  };
}

function checkV1(file, expected) {
  assert.equal(file.schema, 'leafy-region-review/v1');
  assert.equal(file.dataset, hash);
  assert.equal(file.training_authorized, false);
  assert.ok(Number.isFinite(Date.parse(file.exported_at)));
  assert.deepEqual(file.regions, expected.regions);
}

const choices = [
  ['approve', 'No lesion', 'approve_fp'],
  ['reject', 'Possible lesion', 'reject_fp'],
  ['hold', 'Unsure', 'hold']
];

async function backups() {
  const restored = start(new Map([[key, JSON.stringify(old)]]));
  checkV1(restored.snapshot(), old);
  checkV1(await restored.export(), old);
  assert.equal(restored.current(), byID(rows[1]));
  restored.click('pending');
  assert.equal(restored.current(), byID(rows[4]));
  const ui = start();
  checkV1(ui.snapshot(), legacy());
  await ui.import(JSON.stringify(old), false);
  checkV1(ui.snapshot(), legacy());
  ui.click('hold');
  await ui.import(JSON.stringify(old));
  assert.ok(ui.get('undo').disabled);
  checkV1(ui.snapshot(), old);
  checkV1(JSON.parse(ui.store.get(key)), old);
  ui.edit('search', 'Healthy0196');
  checkV1(await ui.export(), old);

  const malformed = ['{', 'null'];
  for (const mutate of [
    x => x.schema = 'v2', x => x.dataset = 'other', x => x.regions.pop(),
    x => x.regions[1] = x.regions[0], x => x.regions[7].notes = 12, x => x.regions[7].decision = ['approve_fp'],
    ...['image_sha256','mask_sha256','image_id','region_id','category','decision'].map(k => x => x.regions[7][k] = 'invalid')
  ]) {
    const test = legacy();
    mutate(test);
    malformed.push(JSON.stringify(test));
  }
  for (const text of malformed) {
    await ui.import(text);
    assert.equal(ui.get('notice').hidden, false);
    checkV1(ui.snapshot(), old);
    checkV1(JSON.parse(ui.store.get(key)), old);
  }

  const damaged = start(new Map([[key, '{']]));
  damaged.get('detail').querySelector('img').fire('load');
  assert.equal(damaged.get('notice').hidden, false);
  damaged.edit('notes', 'rescue');
  assert.equal(damaged.store.get(key), '{');
  assert.equal((await damaged.export()).regions[0].notes, 'rescue');
  await damaged.import(JSON.stringify(old));
  checkV1(JSON.parse(damaged.store.get(key)), old);
}

function imageLoading() {
  const ui = start(new Map(), '', false);
  const picture = ui.get('detail').querySelector('img');
  const locked = expected => {
    for (const [id] of choices) assert.equal(ui.get(id).disabled, expected);
  };
  locked(true);
  const lateLoad = picture.onload, lateError = picture.onerror;
  ui.click('next');
  lateLoad();
  lateError();
  assert.equal(ui.get('notice').hidden, true);
  locked(true);
  picture.fire('error');
  locked(true);
  assert.equal(ui.get('notice').hidden, false);
  ui.get('approve').click();
  assert.equal(+ui.get('meter').value, 0);
  ui.click('next');
  picture.fire('load');
  assert.equal(ui.get('notice').hidden, true);
  locked(false);
  ui.click('reject');
  assert.equal(+ui.get('meter').value, 1);
  locked(true);
}

function edits() {
  const ui = start(new Map([[key, JSON.stringify(old)]]), '#' + byID(rows[0]));
  assert.equal(ui.get('notes').value, old.regions[0].notes);
  assert.equal(ui.get('cat').value, 'damage');
  assert.equal(ui.get('decision').textContent, 'No lesion');
  ui.click('reject');
  assert.equal(ui.current(), byID(rows[1]));
  assert.equal(ui.snapshot().regions[0].decision, 'reject_fp');
  ui.click('reject', 2);
  assert.equal(ui.current(), byID(rows[1]));
  ui.click('undo');
  assert.equal(ui.current(), byID(rows[0]));
  checkV1(ui.snapshot(), old);
  ui.click('clearDecision');
  assert.equal(ui.current(), byID(rows[0]));
  ui.edit('notes', 'revised\ntext & \u03bb');
  ui.edit('cat', 'edge');
  const expected = structuredClone(old);
  Object.assign(expected.regions[0], {notes: 'revised\ntext & \u03bb', category: 'edge', decision: 'pending'});
  checkV1(start(ui.store).snapshot(), expected);
  ui.click('hold');
  assert.equal(ui.current(), byID(rows[1]));
  ui.click('prev');
  assert.equal(ui.get('decision').textContent, 'Unsure');
  assert.equal(ui.get('notes').value, expected.regions[0].notes);
  assert.equal(ui.get('cat').value, 'edge');
  ui.click('next');
  assert.equal(ui.get('notes').value, '');
  ui.click('undo');
  checkV1(start(ui.store).snapshot(), expected);

  const siblings = start(new Map(), '#Healthy0250-R03');
  assert.equal(siblings.get('siblings').children.length, 5);
  siblings.get('siblings').children[3].click();
  assert.equal(siblings.current(), 'Healthy0250-R04');
  siblings.click('outline');
  assert.equal(siblings.get('outline').getAttribute('aria-pressed'), 'false');
  assert.equal(siblings.get('detail').querySelector('svg').children.length, 0);
  assert.ok(siblings.get('original').querySelector('svg').children.length);
  siblings.click('prev');
  assert.equal(siblings.get('outline').getAttribute('aria-pressed'), 'false');
  siblings.click('outline');
  assert.equal(siblings.get('outline').getAttribute('aria-pressed'), 'true');
}

function filters() {
  const ui = start(new Map([[key, JSON.stringify(old)]]));
  const filter = (id, value, include) => {
    ui.click('clear');
    ui.edit(id, value);
    const expected = rows.filter((r,i) => include(r, old.regions[i])).map(byID);
    assert.deepEqual(Array.from(ui.read('filtered.map(rID)')), expected, id + ' ' + value);
    assert.equal(ui.get('list').children.length, expected.length);
  };
  for (const flag of ['label_check','uncertain','routine']) filter('flag',flag,r => r.priority === flag);
  filter('flag','disagreement',r => r.category !== r.second_category);
  for (const cat of cats) filter('filterCat',cat,(_,s) => s.category === cat);
  for (const status of ['pending','approve_fp','reject_fp','hold']) filter('filterStatus',status,(_,s) => s.decision === status);
  for (const conf of ['low','medium','high']) filter('confidence',conf,r => [r.confidence,r.second_confidence].includes(conf));
  filter('search','missing',() => false);
  assert.equal(ui.get('empty').hidden, false);
  filter('search',' healthy0196 ',r => r.image_id === 'Healthy0196');
  ui.click('next');
  assert.equal(ui.current(), 'Healthy0196-R02');
  ui.click('approve');
  assert.equal(ui.current(), 'Healthy0196-R03');
  ui.click('reject');
  assert.equal(ui.current(), 'Healthy0196-R01');
  ui.click('hold');
  assert.equal(ui.get('summary').hidden, false);
  assert.equal(+ui.get('meter').value, 6);
  assert.equal(ui.get('remaining').hidden, false);
  ui.click('remaining');
  assert.equal(ui.current(), byID(rows[1]));
  assert.equal(ui.read('filtered.length'), 194);
  assert.equal(ui.snapshot().regions.filter(r => r.decision === 'pending').length, 188);
  ui.edit('filterStatus', 'pending');
  ui.click('hold');
  assert.equal(ui.current(), byID(rows[4]));
  assert.equal(ui.read('filtered.length'), 187);
  ui.click('undo');
  assert.equal(ui.read('filtered.length'), 188);
}

async function completeReview() {
  const ui = start(), expected = legacy();
  for (const [id,label] of choices) {
    const content = html.split('id="' + id + '"')[1].split('</button>')[0];
    assert.ok(content.includes(label), id + ' label');
  }
  for (const [i,r] of rows.entries()) {
    assert.equal(ui.current(), r.region_id);
    assert.equal(ui.get('title').textContent, r.region_id);
    assert.equal(ui.get('source').href, r.image);
    assert.equal(ui.get('mask').href, 'Core/Regions/' + r.region_id + '.png');
    assert.equal(ui.get('case').hidden, false);
    assert.equal(ui.get('summary').hidden, true);
    assert.equal(ui.get('outline').getAttribute('aria-pressed'), 'true');
    for (const pane of ['original', 'detail']) {
      assert.equal(ui.get(pane).querySelector('img').src, r.image);
      assert.equal(ui.get(pane).querySelector('svg').querySelector('path').getAttribute('d'), r.edge);
    }
    assert.equal(ui.get('secondWrap').hidden, false);
    assert.equal(ui.get('decision').textContent, 'Pending');
    assert.ok(r.second_category && r.second_observation);
    const flags = {label_check:'Check source label', uncertain:'Uncertain', routine:'Routine'};
    assert.ok(ui.get('priority').textContent.includes(flags[r.priority]));
    assert.equal(ui.get('priority').textContent.includes('Disagreement'), !!r.disagreement);
    assert.equal(ui.get('observation').textContent, r.observation);
    assert.equal(ui.get('secondText').textContent, r.second_observation);
    assert.ok(ui.get('proposed').textContent.toLowerCase().includes(r.category));
    assert.ok(ui.get('second').textContent.toLowerCase().includes(r.second_category));
    assert.equal(r.disagreement, Number(r.category !== r.second_category));
    assert.equal(ui.get('cat').value, r.category);
    assert.equal(+ui.get('meter').value, i);
    const [id,,decision] = choices[i % choices.length];
    ui.click(id);
    expected.regions[i].decision = decision;
  }
  assert.equal(+ui.get('meter').value, 194);
  assert.equal(ui.get('summary').hidden, false);
  assert.equal(ui.get('remaining').hidden, true);
  assert.deepEqual(['yesTotal','noTotal','holdTotal'].map(id => +ui.get(id).textContent), [65,65,64]);
  checkV1(await ui.export('download'), expected);
  const reopened = start(ui.store);
  checkV1(reopened.snapshot(), expected);
  assert.equal(reopened.get('summary').hidden, false);
  assert.ok(reopened.get('summaryUndo').disabled);
  ui.click('summaryUndo');
  assert.equal(ui.current(), byID(rows.at(-1)));
  assert.equal(+ui.get('meter').value, 193);
  ui.click('reject');
  assert.equal(ui.get('summary').hidden, false);
  ui.click('resume');
  assert.equal(ui.get('summary').hidden, true);
  assert.equal(ui.get('decision').textContent, 'Possible lesion');
  assert.ok(ui.get('pending').disabled);
}

(async () => {
  await backups();
  imageLoading();
  edits();
  filters();
  await completeReview();
  console.log('Passed 194 region views and choices, filters, undo, completion, v1 recovery and exports.');
})();
