from approve import *
import json,re
dest=root/'Benchmark'
def pct(n):return f'{float(n)*100:.2f}%'
a=read(dest/'comparison.csv');b=read(dest/'screen_summary.csv');c=read(dest/'checkpoint_checks.csv')
label={'encoder':'Earlier encoder','all95':'Earlier All95','res256':'Reviewed 256','res512':'Reviewed 512'}
lines=['# Matched results for the reviewed data','', '[Review the 23 changes](Review/Review_round2.html) · [Training method](README.md) · [Same 116 small regions](Benchmark/same_116.jpg)','']
lines+=['The 512 input model matched 27 of the original 116 small regions, compared with 8 of 116 for the new 256 control. Against All95 it gained 20 targets and lost 2. The 116 targets occur in just 14 photos. For targets of only one to four pixels, it still matched only 2 of 52. The earlier encoder retained the best pooled overlap.','','The saved 512 model also produces many isolated predictions at full output resolution. Of 1,140 unmatched components on the 30 blast photographs, 932 were single pixels. Some reflect fragmented edges. Counting raw components as lesions would be misleading. [See examples](Benchmark/fragments.jpg) and [component counts](Benchmark/fragments.csv). No cleanup filter was applied to any reported score.','']
for grid in ['128','512']:
 lines+=['## '+grid+' × '+grid+' evaluation grid','', '| Model | Cutoff | Small matched | Tiny matched | Unmatched predictions | Blast IoU | Brown overlap |','|---|---:|---:|---:|---:|---:|---:|']
 for r in a:
  if r['grid']==grid:
   lines.append(f"| {label[r['model']]} | {float(r['threshold']):.2f} | {r['small']} / {r['total_small']} | {r['tiny']} / {r['total_tiny']} | {r['unmatched']} | {pct(r['pooled_iou'])} | {pct(r['brown'])} |")
 lines.append('')
lines+=['Small means fewer than 32 pixels on the 128 grid. Tiny means at most four pixels. Both cutoffs scale with the area of the evaluation grid. Region counts change on resampling. Unmatched predictions count candidate regions on the 30 blast photos without a qualifying match. Brown overlap measures the fraction of annotated brown-spot pixels flagged as blast.','','## Secondary image screen','','| Model | Blast-labelled photos flagged | Healthy-labelled photos flagged |','|---|---:|---:|']
for k in label:
 s={r['label']:r for r in b if r['method']==k}
 vals=[r['flagged']+' / '+r['n']+' ('+pct(r['frac'])+')' for r in (s['Blast'],s['Healthy'])]
 lines.append(f"| {label[k]} | {vals[0]} | {vals[1]} |")
lines+=['','The photo screen measures whether the model flagged any connected patch of at least eight pixels. Neither a flagged leaf nor a blank mask establishes infection status.','','## Saved checkpoints','']
for v in c:
 t=v['method']
 lines.append(f"- [{label[t]}](Training/{t}/model.safetensors) selected epoch {v['epoch']} with cutoff {v['cutoff']}. All 240 photos contributed in every epoch including the 76 reviewed masks.")
lines+=['','The paired runs used the same seed, batches, training masks and optimization settings. Only input resolution was deliberately varied. The final cutoffs were chosen separately on the same 30 development images. Earlier checkpoints differed in training data and schedules. These are pilot comparisons on a reused benchmark.']
(root/'Results.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
for p in [root/'README.md',root/'Results.md']:
 links=re.findall(r'\]\(([^)]+)\)',p.read_text(encoding='utf-8-sig'))
 assert all((root/n).exists() for n in links),[n for n in links if not (root/n).exists()]
idx=out/'README.md';s=idx.read_text(encoding='utf-8-sig')
if '09_Reviewed/Results.md' not in s:
 s=s.replace('25 December 2026 ·','[Latest human-reviewed runs](09_Reviewed/Results.md) · [Second annotation review](09_Reviewed/Review/Review_round2.html) · [Small-lesion audit](08_Small_Lesions/README.md)\n\n## Prior pilot\n\n25 December 2026 ·',1)
 idx.write_text(s,encoding='utf-8-sig')
print('Report and relative links verified')
