// Exercise the embedded dataset and the exact geometry/import code in the offline file.
const fs=require('node:fs'),assert=require('node:assert/strict');
const html=fs.readFileSync('review/Review.html','utf8'),script=html.split('<script>')[1].split('</script>')[0];
new Function(script);
const lib=script.slice(0,script.indexOf('function report('));
const {pack,check,clone}=new Function('document',lib+';return {pack,check,clone}')({getElementById:()=>null});
const original=pack(),expected=JSON.parse(fs.readFileSync('review/summary.json','utf8'));
assert.equal(original.version,expected.version);
assert.equal(original.photos.length,expected.gallery_photos);
assert.equal(original.photos.flatMap(p=>p.leaves).length,expected.pending);
const result=check(JSON.parse(JSON.stringify(original)));
for(const p of result)for(const l of p.leaves){assert.equal(l.state,'pending');l.state='accept'}
check({...original,photos:result});
for(const mutate of [o=>o.parent="other",o=>{let s=JSON.parse(fs.readFileSync("review/drafts.json","utf8"));let i=s.photos.findIndex(p=>p.locked.some(a=>a.state==="accept"));let ref=s.photos[i].locked.find(a=>a.state==="accept");Object.assign(o.photos[i].leaves[0],{state:"accept",xy:ref.xy,tap:ref.tap})},o=>o.version='other',o=>o.photos.pop(),o=>o.photos[0].sha='bad',o=>o.photos[0].leaves[0].tap=[-1,88],o=>o.photos[0].leaves[0].xy=[[0,0],[1,1],[2,2]],o=>o.photos[0].leaves[0].state='invalid',o=>{let p=o.photos.find(p=>p.leaves.length>1);p.leaves[0].state='accept';p.leaves[1]={...clone(p.leaves[0]),id:2}}]){
let o=clone(original);mutate(o);assert.throws(()=>check(o))}
console.log('Draft JSON round trip, all accepted shapes, and 9 rejection cases passed',original.version);
