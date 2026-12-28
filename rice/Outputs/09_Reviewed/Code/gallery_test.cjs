const fs=require("fs"),vm=require("vm"),assert=require("assert");
const src=fs.readFileSync("Review/Review_round2.html","utf8").split("<script>")[1].split("</script>")[0];
class El{
constructor(){this.value='';this.dataset={};this.els={};this.children=[];this.classList={toggle:(k,v)=>this.hidden=v}}
querySelector(s){return this.els[s]??=new El()}
querySelectorAll(s){return [this.querySelector(s+'0'),this.querySelector(s+'1'),this.querySelector(s+'2')]}
append(a){this.children.push(a);elements[a.id]=a}
add(a){}
click(){}
showModal(){}
}
let elements={},cache={},blob=null;
const ctx={document:{getElementById:s=>elements[s]??=new El(),createElement:()=>new El()},Option:El,localStorage:{getItem:k=>cache[k],setItem:(k,v)=>cache[k]=v},URL:{createObjectURL:b=>{blob=b;return 'data'},revokeObjectURL:()=>{}},Blob,setTimeout:()=>{}};
vm.runInNewContext(src,ctx);const all=elements.grid.children;
assert.equal(all.length,26);assert.equal(all.filter(a=>a.dataset.d==='confirmed').length,3);
elements.tiny.checked=true;elements.tiny.oninput();console.log('Multi-region',all.filter(a=>!a.hidden).length);
elements.state.value='pending';elements.state.oninput();assert.equal(all.filter(a=>!a.hidden).length,17);
const s=all[0].querySelector('select');s.value='accept';s.onchange();let n=all[0].querySelector('input');n.value='test, note';n.oninput();
elements.export.onclick();blob.text().then(t=>{assert(t.includes('"accept","test, note"'));assert.equal(t.split('\r\n').length,27);console.log('Gallery controls and CSV checks passed in memory')})

