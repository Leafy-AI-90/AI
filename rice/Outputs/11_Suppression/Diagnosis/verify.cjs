const fs=require("fs"),vm=require("vm"),assert=require("assert");
const src=fs.readFileSync("Review.html","utf8").split("<script>")[1].split("</script>")[0];
class El{
constructor(){this.value='';this.els={};this.children=[];this.classList={toggle:(k,v)=>this[k]=v}}
querySelector(s){return this.els[s]??=new El()}
append(a){this.children.push(a);elements[a.id]=a}
add(a){}
click(){}
}
let elements={},cache={},blob=null;
const ctx={document:{getElementById:s=>elements[s]??=new El(),createElement:()=>new El()},Option:El,localStorage:{getItem:k=>cache[k],setItem:(k,v)=>cache[k]=v},URL:{createObjectURL:b=>{blob=b;return 'blob'},revokeObjectURL:()=>{}},Blob,setTimeout:()=>{}};
vm.runInNewContext(src,ctx);const all=elements.cards.children;
assert.equal(all.length,123);elements.group.value='Margin';elements.group.oninput();
assert.equal(all.filter(a=>!a.hidden).length,53);
for(let a of all){for(let m of a.innerHTML.matchAll(/(?:src|href)="([^"]+)"/g))assert(fs.existsSync(decodeURI(m[1])));}
const s=all[0].querySelector('select');s.value='Unclear image';s.onchange();let n=all[0].querySelector('input');n.value='test, note';n.oninput();
elements.save.onclick();blob.text().then(t=>{assert(t.includes('"Unclear image","test, note"'));assert.equal(t.split('\r\n').length,124);console.log('Gallery links, grouping, decisions and CSV export passed in mocked browser environment')})

