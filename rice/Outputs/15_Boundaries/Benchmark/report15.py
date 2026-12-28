import csv, re, json
from pathlib import Path
here=Path(__file__).resolve().parent
root=here.parent
def rows(key):
 with (here/(key+'.csv')).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
data=rows('current')
assert len(data)==19 and len(rows('comparison'))==142 and all(int(r['alerts'])==0 for r in rows('external'))
assert not any(int(r['segmentation_only']) or int(r['passes']) for r in data)
assert json.loads((root/'selected.json').read_text())==dict(model='A',mode='filtered')
def compact(r):
 def rate(k):return f'{float(r[k])*100:.3f}'
 def loss(q,p):return r[q]+' ('+r[p]+')'
 return '| '+' | '.join([r['model'],r['healthy'],loss('blast','blast_lost'),loss('small','lost128'),loss('native_small','lost512'),r['native_tiny'],rate('edge_f1_128'),rate('edge_f1_512'),rate('native_iou'),r['splits_512'],r['merges_512'],r['native_unmatched']])+' |'
table='\n'.join(map(compact,data))
text=f'''# Rice blast pilot · Boundary benchmark

**Keep A_filtered.** The primary B_joint rule removed 11 unmatched predictions and reduced splits from 17 to 14 at 512. It also fused two adjacent annotated regions, lost four previously matched small targets and gained one. It left all 894 alert decisions unchanged. None of the 19 configurations met the full goal or the narrower mask quality criteria.

[Review all 48 photos and masks](Benchmark/Review/index.html) · [Decision](selected.json) · [Current metrics](Benchmark/current.csv) · [All 142 configurations](Benchmark/comparison.csv) · [Independent audit](Audit/README.md)

## Primary result

| Metric | Incumbent A_filtered | Primary B_joint |
|---|---:|---:|
| Healthy alerts / 420 | 115 | 115 |
| Blast alerts / 474 | 452 | 452 |
| Small targets at 128 / 116 | 27 | 27 (3 lost, 3 gained) |
| Tiny at 128 / 52 | 2 | 2 |
| Small targets at 512 / 133 | 23 | 20 (4 lost, 1 gained) |
| Tiny at 512 / 67 | 2 | 1 |
| Boundary F1 at 128 | 52.305% | 52.893% |
| Boundary F1 at 512 | 45.713% | 45.947% |
| Exact boundary F1 at 128 | 25.730% | 25.955% |
| Exact boundary F1 at 512 | 7.751% | 7.580% |
| Boundary precision / recall at 512 | 57.18% / 38.08% | 57.62% / 38.21% |
| Mask IoU at 512 | 31.617% | 31.648% |
| Splits / merges at 128 | 19 / 6 | 17 / 7 |
| Splits / merges at 512 | 17 / 8 | 14 / 9 |
| Unmatched predictions at 512 | 136 | 125 |
| Unmatched single pixels at 512 | 0 | 0 |
| Enclosed holes at 512 | 5 | 7 |

**Where the improvement came at a cost.** Native F1 rose with the four-pixel tolerance while the share of exact edge matches fell. The joint rule removed 738 previously correct pixels and covered 911 previously missed reference pixels at 512. RB13 regions 6 and 7 now share one predicted component on both grids. At 512, small regions RB13 #3 (tiny), RB13 #7, PS77 #9 and PS78 #4 lost their matches. PS79 #12 gained a match. Two larger regions also gained matches. Counts of unmatched predictions alone obscure these changes.

The [interactive review](Benchmark/Review/index.html) opens on RB13. The first panel shows the reference, the second adds A_filtered and the third adds the selected candidate. Cyan outlines mark the reference, amber the prediction and white the coincident edges. Click a panel to zoom. The change view highlights added and removed prediction pixels. Both resolutions use the same 48 images.

## Which changes helped

- **A_recover at 128** gained three small matches with none lost, while unmatched predictions fell from 117 to 115. At 512, PS79 #12 replaced PS78 #4, leaving the total at 23.
- **B_protected** kept all earlier matches and improved boundary F1 and IoU on both grids. Native splits increased to 19 and unmatched predictions to 147.
- **B_filtered** removed 11 healthy alerts and had the highest 512 boundary F1 at 47.545%. It also lost four prior blast alerts and lost three and two prior small matches at 128 and 512 respectively.
- **B_bridge** reached 123 native unmatched predictions, with one additional merge and one small match lost on each grid. The pigment veto alone removed no alerts on the screen.

### All fixed configurations

Counts in parentheses are earlier flagged photos or matched small targets lost. The tiny column uses the 512 grid. F1 and IoU values are percentages. Splits, merges and unmatched predictions use the 512 grid.

| Configuration | Healthy | Blast | Small 128 | Small 512 | Tiny | F1 128 | F1 512 | IoU 512 | Splits | Merges | Unmatched |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
{table}

Raw and filtered apply the named network directly with and without the established cleanup as indicated. Protected uses the previous dual rule. For the remaining modes A uses the incumbent alone and B adds a supporting boundary map. Bridge joins fragments, edges refines outlines, recover tests small seeds, full combines them with alert protection, free omits that protection, suppress tests the pigment veto and joint combines full with the veto. See [spatial rules and development results](Refinement/README.md). The historical table combines 125 archived configurations including the earlier paired epoch comparison with 17 additional variants. A_raw and A_filtered were rerun and reconciled. These are configurations, including aliases and shared checkpoints. Blank cells mean unavailable measurements. Boundary metrics are new this round.

## Design and checks

1. **Training.** The [PyTorch run](Training/README.md) used 477 distinct files, comprising 71 fully marked blast photos, 93 brown-spot photos, 95 partial positives and 218 healthy views. Six passes produced 2,862 exposures. The original encoder remained frozen. All 26,896 Pyramid head parameters were trainable. Development scores selected epoch five, at update 165 of 198. This is the only new trained model. [Training history](Training/logs/history.csv) and [checkpoint lock](Training/locked.json) record the selection. Development used a different two-pixel square tolerance. Training took 160.6 s. Mask and screen scoring from cached maps took about 19 and 52 s respectively.
2. **Assessment.** The [fixed protocol](Benchmark/protocol.md) specified B_joint as the sole primary before scoring. The 30 blast mask pairs provide pooled contour and overlap metrics, with 18 brown-spot challenges evaluated separately. Inner contours match within Euclidean distance one at 128 or four at 512. Precision measures matched predicted boundary pixels, recall measures covered reference boundary pixels. The [metrics](Benchmark/metrics.csv) also include exact-edge F1. One reference touched by multiple predictions counts as a split. The converse counts as a merge. Any shared pixel counts for those two tests. The stricter region test maximizes summed IoU in a one-to-one assignment then requires IoU ≥ 0.50. Small means area below 32 or 512 pixels respectively. Tiny means at most 4 or 64 pixels. Region IDs depend on the grid.
3. **Selection.** A screen alert needs eight connected pixels on the 128 grid. The fixed cutoff is 0.90. A replacement must retain the 452 prior blast alerts, flag fewer than 115 healthy photos and improve both small counts without losing any protected IDs. The narrower segmentation goal allows identical screen flags. Both require improvement in boundary F1 on both grids and a native fragmentation reduction, with no increase in splits or unmatched regions, no native unmatched singletons, no new merged pairs or lost matches and no decline in pooled mask IoU. [Selection record](Benchmark/selection_check.json).
4. **Limitations.** Photo labels are weak evidence of disease. A flagged blast photo can contain incorrectly localized predictions. The screen and marked cohort have been reused. The [external healthy check](Benchmark/external.csv) followed selection. All variants flagged 0 of 23 reused Sierra Leone healthy photos. That small sample cannot establish field specificity or sensitivity. The sealed 22 stayed outside this evaluation.
5. **Orientation correction.** One training-only color check used unrotated AACS095 RGB with an EXIF-oriented map. [Aligned checks](Refinement/pigment_aligned.csv) correct the healthy training veto count to 11 of 45 alerts, including 11 of 41 Islam and 0 of 4 AACS. The frozen rule, evaluation masks, screen and selection did not change.

## Reproduction and records

From the project root with the existing environment and data, the first command runs the selected predictor and the second rebuilds the benchmark. The live default was checked on Rifat0001, producing 1,775 native pixels and a largest 128 component of 69.

~~~powershell
.\\Outputs\\15_Boundaries\\Training\\predict.ps1 -Image ".\\leaf.jpg" -Output ".\\mask.png"
.\\Outputs\\15_Boundaries\\Benchmark\\run.ps1
~~~

[Reproduction script](Benchmark/run.ps1) · [Predictor](Training/predict.ps1) · [Probability maps](Maps/) · [Binary masks by grid](Benchmark/Masks/) · [Evaluation code](Benchmark/evaluate15.py) · [Metric definitions](Benchmark/metrics15.py)

[Photo changes](Benchmark/photo_changes.csv) · [All screen flags](Benchmark/photos.csv) · [External flags](Benchmark/external_photos.csv) · [Region changes](Benchmark/target_changes.csv) · [All region IDs](Benchmark/targets.csv) · [Merged pairs](Benchmark/merge_pairs.csv) · [Per-image metrics](Benchmark/per_image.csv) · [Previous comparison](../14_Encoder/README.md)
'''
if (root/'Independent/README.md').exists():
 text=text.replace('## Primary result','## Separate research modes\n\nThe [independent follow-up](Independent/README.md) reduced healthy alerts to 113/420 with every prior blast alert retained. Combined processing raised small matches to 34/116 and 26/133, losing earlier targets to merges. Suppression alone preserved every paired prediction pixel. [Review gains, merges and suppressed alerts](Independent/Review/index.html).\n\n## Primary result')
links=re.findall(r'\]\(([^)]+)\)',text)
for dest in links:assert (root/dest).exists(),dest
(root/'README.md').write_text(text,encoding='utf8')
idx=root.parent/'README.md'
s=idx.read_text(encoding='utf-8-sig')
if '15_Boundaries/README.md' not in s:
 s=s.replace('[Latest encoder comparison]','[Latest boundary comparison](15_Boundaries/README.md) · [Encoder comparison]',1)
 assert '15_Boundaries/README.md' in s
 idx.write_text(s,encoding='utf-8-sig')
print('Verified',len(links),'links and index')

