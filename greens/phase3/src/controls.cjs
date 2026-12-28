// Exercise standalone gallery interaction logic with an in-memory DOM stub.
const fs=require('node:fs'),assert=require('node:assert/strict')
class Node {
 constructor(){this.className='';this.dataset={};this.children=[];this.value='';this.checked=false;this.style={};this.classList={contains:c=>this.className.split(' ').includes(c),toggle:(c,on)=>{let s=new Set(this.className.split(' '));on?s.add(c):s.delete(c);this.className=[...s].join(' ').trim()}}}
 append(b){this.children.push(b)}
 replaceChildren(){this.children=[]}
 getScreenCTM(){return {a:1}}
 setAttribute(k,v){this[k]=v}
 querySelector(){return null}
 click(){if(!this.disabled)this.onclick()}
 add(b){this.append(b)}
}
const nodes={},doc={getElementById:k=>nodes[k]??=new Node(),addEventListener:()=>{},createElement:()=>new Node()};
const ids=k=>doc.getElementById(k)
for(const c of ['accept','flag','reject']){let el=new Node();el.className=c;Object.assign(el.classList,{0:c});ids('actions').append(el)}
let memory={};const local={getItem:k=>memory[k],setItem:(k,v)=>memory[k]=v}
const script=name=>fs.readFileSync('review/'+name+'.html','utf8').split('<script>')[1].split('</script>')[0]
const gallery=new Function('document','window','localStorage',script('Review')+';return {pack,go,leaf,commit,clone,check,rows}')
let view=gallery(doc,{},local)
assert.match(ids('verdict').textContent,/Revision/)
assert.match(ids('marks').innerHTML,/stroke-dasharray/)
ids('ref').click();assert(!ids('marks').innerHTML.includes('stroke-dasharray'));ids('ref').click()
ids('actions').children[0].click();assert.equal(view.leaf().state,'accept')
view.commit(view.clone(view.leaf()));assert.equal(view.leaf().state,'pending')
ids('undo').click();assert.equal(view.leaf().state,'accept')
ids('undo').click();assert.equal(view.leaf().state,'pending')
const dense=view.rows.findIndex(r=>r.leaves.length>=30);assert(dense>=0)
view.go(dense,0);ids('solo').click();ids('ref').click();assert.equal(ids('marks').innerHTML.match(/<polygon/g).length,1)
ids('autozoom').checked=true;ids('advance').checked=true
ids('actions').children[1].click();assert.equal(view.leaf().id,2)
assert.equal(view.rows[dense].leaves[0].state,'flag')
const restored=gallery(doc,{},local);assert.equal(restored.rows[dense].leaves[0].state,'flag')
assert.doesNotThrow(()=>restored.check(restored.pack()))
console.log('Review checks passed for reference visibility, approval, edit, undo, dense photo, zoom, auto-next, restore')
new Function('document','Option',script('Validation'))(doc,Node)
assert.equal(ids('pick').children.length,12);let first=ids('label').textContent;ids('next').click()
assert.notEqual(ids('label').textContent,first);ids('toggle').click();assert(ids('mask').hidden)
console.log('Validation controls passed')
