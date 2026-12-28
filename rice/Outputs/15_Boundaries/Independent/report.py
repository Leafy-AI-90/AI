"""Generate a secondary report after all modules and rules have been locked."""
from pathlib import Path
import csv,json,re
here=Path(__file__).resolve().parent
results=here/'Results'
def read(name):
 with (results/(name+'.csv')).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
scores=read('current')
with (here.parent/'Benchmark/comparison.csv').open(encoding='utf-8-sig') as f: study=list(csv.DictReader(f))
assert len(study)==142 and next(q for q in study if q['model']=='A_filtered')==scores[0]
history=study+[dict(r,model='independent15_'+r['model']) for r in scores[1:]]
assert len(history)==len({r['model'] for r in history})==145
with (results/'comparison.csv').open('w',encoding='utf8',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(study[0]));w.writeheader();w.writerows(history)
metrics=read('metrics')
photos=read('photo_changes')
targets=read('target_changes')
external={q['model']:q['alerts'] for q in read('external')}
def delta(q,field,loss):
 gained=int(q[field])+int(q[loss])-int(scores[0][field])
 return f"{q[field]} (+{gained}/−{q[loss]})"
table=[]
for r in scores:
 table.append('| '+' | '.join([r['model'],delta(r,'healthy','healthy_lost'),delta(r,'blast','blast_lost'),delta(r,'small','lost128'),delta(r,'native_small','lost512'),r['tiny'],r['native_tiny'],external[r['model']]])+' |')
topology=[]
for q in metrics:
 def rate(field):return f"{float(q[field])*100:.3f}"
 topology.append('| '+' | '.join([q['model'],q['grid'],rate('pooled_iou'),rate('edge_precision'),rate('edge_recall'),rate('edge_f1'),q['splits'],q['merges'],q['new_merges'],q['unmatched'],q['one'],q['holes'],q['lost_pixels'],q['new_pixels']])+' |')
issues=[]
for q in scores[1:]:
 k=q['model']
 reasons=[]
 if int(q['healthy'])>=115: reasons.append('healthy flags did not fall')
 if int(q['blast_lost']): reasons.append(f"{q['blast_lost']} earlier blast alerts lost")
 if int(q['small'])<=27 or int(q['native_small'])<=23: reasons.append('small counts did not improve at both resolutions')
 if int(q['lost128']) or int(q['lost512']): reasons.append('prior small matches lost')
 elif not int(q['all_matches_retained']): reasons.append('prior larger matches lost')
 if not int(q['better_contours']): reasons.append('contour F1 did not rise at both resolutions')
 if not int(q['overlap_safe']):reasons.append('mask IoU fell')
 if not int(q['merges_safe']):reasons.append('new merged regions')
 if not int(q['less_fragmentation']):reasons.append('native fragmentation criterion missed')
 if not int(q['fragmentation_ok']):reasons.append('native singleton or unmatched limit exceeded')
 assert bool(reasons)==(q['passes']=='0')
 statement=', '.join(reasons) if reasons else 'meets the numerical comparison targets'
 if int(q['segmentation_only']):statement+='. Passes the unchanged-screen mask criteria'
 issues.append(f'- **{k}** — {statement}.')
def cases(branch,kind):
 events=[]
 for t in targets:
  if t['model']==branch and t['grid']==kind and t['small']=='1' and t['change']!='0':
   events.append(('+' if t['change']=='1' else '−')+f"{t['id']} #{t['region']}"+(' (tiny)' if t['tiny']=='1' else ''))
 if not events:return 'unchanged'
 return ', '.join(events)
details=['| '+q['model']+' | '+cases(q['model'],'128')+' | '+cases(q['model'],'512')+' |' for q in scores[1:]]
def block(rr):return '\n'.join(rr)
text=f'''# Independent spatial and alert checks

**The combined rule improved the totals but merged neighboring lesions.** It reduced healthy alerts from 115 to 113, kept all 452 previous blast alerts and raised small matches from 27 to 34 at 128 and from 23 to 26 at 512. It lost one earlier match at 128 and two at 512. **Suppression alone** removed the same two healthy alerts, with all 96 paired masks identical to A_filtered. Both are optional research modes. The [original default](../selected.json) remains A_filtered.\n\n[Review gains, merges and healthy suppressions](Review/index.html) · [Independent audit](Audit.md) · [Optional predictor](predict.ps1) · [145 historical and current configurations](Results/comparison.csv)\n\nTwo separate developers used training and development data to lock their modules before independent scoring. The evaluator reused the [same fixed rules](../Benchmark/protocol.md) and cohorts. This follow-up began after the original comparison, so even a favorable result requires independent confirmation.

[Primary study](../README.md) · [Follow-up protocol](protocol.md) · [Module hashes](lock.json) · [Spatial rule](Spatial/spatial.py) · [Suppression rule](Healthy/veto.py) · [Scoring](compare.py)

## Run a research mode

From the Leafy AI project root, use a local image and an unused PNG output path. The screen result always uses the 128 grid. The returned mask defaults to 512. The third mode, spatial, applies only the boundary changes.

~~~powershell
.\\Outputs\\15_Boundaries\\Independent\\predict.ps1 -Mode combined -Image ".\\leaf.jpg" -Output ".\\combined.png"
.\\Outputs\\15_Boundaries\\Independent\\predict.ps1 -Mode suppress -Image ".\\leaf.jpg" -Output ".\\suppressed.png"
~~~

The [review](Review/index.html) displays 48 paired examples and two healthy-labelled photos with no reference masks. Buttons zoom to particular gains or merges and to the largest suppressed 128 component. Use the change view for added and removed prediction pixels.

## What each method changes

- **Spatial.** The method averages the incumbent and boundary model confidence maps. It compares local color with the surrounding leaf, adjusts edges, grows small regions and bridges short gaps where both sides have support. It can add compact regions where the two scales agree and fills small enclosed holes. If this would change the original 128 alert, it restores the original mask on that grid.
- **Suppress.** A classifier trained on 315 marked and 133 healthy regions uses local texture, color and confidence relative to the surrounding leaf. For small uncertain alerts, 400 shallow randomized decision trees vote on each region. A single eligible region reaching 0.35 protects the entire image. The score does not establish disease probability.
- **Combined.** The same veto on A_filtered can remove a photo alert and blank both output grids. Otherwise the spatial rule supplies the mask.

The [comparison table](Results/comparison.csv) includes all 142 existing entries plus these three configurations prefixed independent15_. Some configurations share the same network. Empty cells are unmeasured values.

## Alert and lesion identities

Each cell with parentheses gives the final count, added identities and lost identities against A_filtered. Lower is better for healthy alerts, higher for blast alerts and matched regions. Tiny is a subset of small.

| Method | Healthy / 420 | Blast / 474 | Small 128 / 116 | Small 512 / 133 | Tiny 128 / 52 | Tiny 512 / 67 | External healthy / 23 |
|---|---:|---:|---:|---:|---:|---:|---:|
{block(table)}

{block(issues)}

The [healthy filter](Healthy/README.md) removed Healthy0058 and Healthy0238 and introduced no new alert. This changes the healthy alert rate from 27.38% to 26.90%, a reduction of 0.48 percentage points. Healthy0058 had a maximum region vote of 0.33658, close to the 0.35 cutoff. Two changes on a reused screen provide weak evidence of a field benefit.

## Boundaries and fragmentation

Precision, recall and boundary F1 use the fixed contour tolerance of 1 pixel at 128 and 4 at 512. IoU and contour values are percentages. New pairs count distinct annotated pairs newly touched by the same prediction. Pixels lost and gained refer to correct foreground coverage on the 30 blast mask pairs.

| Method | Grid | IoU | Precision | Recall | F1 | Splits | Merges | New pairs | Unmatched | Singles | Holes | Pixels lost | Pixels gained |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
{block(topology)}

Spatial processing accounts for all mask changes on the paired images. The 512 boundary recall improvement came with slightly lower precision. Exact boundary F1 improved from 7.751% to 8.196% at 512 and from 25.730% to 26.916% at 128. Native holes increased from five to eight. Correctly covered native pixels rose by 3,608 in total, while 799 earlier correct pixels were removed and 4,407 newly covered. Extra predicted pixels outside reference masks rose from 29,599 to 31,346. Three existing native splits resolved and two new splits appeared. Unmatched predictions include poorly aligned regions and extra segments.

## Small-target changes

| Method | 128 | 512 |
|---|---|---|
{block(details)}

The only lost matches occurred where previously separate annotated regions shared a prediction. RB13 regions 6 and 7 merged on both grids and BLAST2_031.JPG regions 1 and 3 merged at 512. No prior tiny or larger target lost a match. Across all sizes, 128 matches rose from 67 to 75 of 220 (+9/−1), while 512 matches rose from 63 to 68 of 239 (+7/−2).

The two higher lesion counts include gains and losses. All 452 earlier blast photo alerts were retained. No cutoff or model changed after scoring. Screen labels do not establish correct localization. The reused external healthy sample checks false alerts only.

[All metrics](Results/current.csv) · [Both grids](Results/metrics.csv) · [Image rows](Results/per_image.csv) · [Target changes](Results/target_changes.csv) · [All targets](Results/targets.csv) · [Screen changes](Results/photo_changes.csv) · [All screen flags](Results/photos.csv) · [External flags](Results/external_photos.csv) · [Merge pairs](Results/merge_pairs.csv) · [Masks](Results/Masks/) · [Validation record](Results/selection_check.json) · [Runtime](Results/timing.json) · [Reproduce](run.ps1)
'''
if (here/'PREDICT.md').exists(): text=text.replace('[Optional predictor](predict.ps1)','[Predictor guide](PREDICT.md) · [Optional predictor](predict.ps1)')
if (here/'Checks/parity.csv').exists():
 with (here/'Checks/parity.csv').open(encoding='utf-8-sig') as f: parity=list(csv.DictReader(f))
 assert len(parity)>0 and all(int(q['disagreement_pixels'])==0 for q in parity)
 text+=f'\n[Predictor parity](Checks/parity.csv) recorded zero differing pixels across {len(parity)} comparisons on five examples. Eighteen comparisons used archived masks. The twelve healthy checks used cached-map replay, including six checked against screen counts and alerts.\n'
if (here/'Checks').exists(): text+='\n[Live predictor checks](Checks/) · [Spatial development record](Spatial/manifest.json) · [Healthy development record](Healthy/manifest.json)\n'
for target in re.findall(r'\]\(([^)]+)\)',text):assert (here/target).exists(),target
(here/'README.md').write_text(text,encoding='utf8')
print('Secondary report and links verified.')

