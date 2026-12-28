"""Build the round report only from the locked artifacts."""
from numbers17 import *
import re
data=get('comparison');idx={q['model']:q for q in data}
assert len(data)==10
external=get('external')
def table(rr,fields):return '\n'.join('| '+' | '.join(str(r[f]) for f in fields.split())+' |' for r in rr)
for q in data:
 for f in ['pooled_iou512','edge_f1512']:q[f]=f"{100*float(q[f]):.3f}"
epochs=get('Epoch12/screen')
pairs=get('Epoch12/paired_metrics')
epoch_rows=[]
for record in epochs:
 for epoch in ('epoch4','epoch12'):
  a,b=[next(q for q in pairs if q['epoch']==epoch and q['grid']==n and q['model']==record['model']) for n in ['128','512']]
  epoch_rows.append(dict(model=record['model'],epoch=epoch[5:],healthy=record[epoch+'_Healthy'],blast=record[epoch+'_Blast'],s128=a['small'],s512=b['small'],tiny=b['tiny'],iou=f"{100*float(b['pooled_iou']):.3f}",bf=f"{100*float(b['edge_f1']):.3f}",splits=b['splits'],unmatched=b['unmatched']))
for k in ('M_raw','M_filtered'):
 for n in (128,512):
  prev=next(r for r in pairs if r['epoch']=='epoch4' and r['grid']==str(n) and r['model']==k)
  assert prev['small']==idx[k]['small'+str(n)]
for k,v in load(root/'Fusion/frozen.json')['inputs'].items():assert sha(root/'Training'/k)==v
assert sha(root/'selected.json')==load(here/'decision.json')['sha']
assert load(root/'selected.json')==dict(model='A',mode='filtered')
assert all(not int(q['objective']) and not int(q['strict']) for q in data)
assert [int(idx['joint'][v]) for v in ('small128','small512','blast','blast_lost','healthy','small128_union_lost','small512_union_lost')]==[39,33,451,0,111,0,0]
assert all(q['tiny']=='0' for q in read(root/'Training/logs/history.csv'))
for p in ('benchmark','screen'):
 d=load(here/(p+'_done.json'))
 assert d['locks']['Benchmark/protocol.md' if sys.platform!='win32' else 'Benchmark\\protocol.md']==sha(here/'protocol.md')
assert len(get('paired_checks'))==20 and len(get('identities'))==459
scoreflags={q['id']:q['flag'] for q in get('photos') if q['model']=='joint'}
assert scoreflags=={q['id']:q['joint'] for q in get('alert_check')} and len(scoreflags)==894
external_counts=', '.join(q['model']+' '+q['flags']+'/23' for q in external if q['model'] in [A,C,'joint','M_filtered'])
audit=' · [Independent verification](Audit/README.md)' if (root/'Audit/README.md').exists() else ''
fusion_doc='[Fusion design](Fusion/README.md)' if (root/'Fusion/README.md').exists() else '[Fusion design](Fusion/protocol.md)'
text=f'''# Multiscale rice blast evaluation

**Joint found more small regions and kept every previous native blast alert. Healthy alerts stayed at 111/420, level with combined.** Joint did not clear the reduction goal. It also split more marked regions and lost two larger matches. The [default remains A_filtered](selected.json). Joint is an explicit research option.

[Compare all 48 mask pairs](Benchmark/Review/index.html) · [Full table](Benchmark/comparison.csv) · [Decision](Benchmark/decision.json) · [Fixed protocol](Benchmark/protocol.md){audit}

## What improved

| Native decode | A_filtered | Combined | Joint |
|---|---:|---:|---:|
| Healthy alerts / 420 | 114 | 111 | 111 |
| Blast alerts / 474 | 451 | 451 | 451 |
| Small matches at 128 / 116 | 27 | 34 | 39 |
| Tiny at 128 / 52 | 2 | 3 | 7 |
| Small matches at 512 / 133 | 23 | 26 | 33 |
| Tiny at 512 / 67 | 2 | 2 | 6 |
| All matches at 512 / 239 | 63 | 68 | 73 |
| Larger matches at 512 / 106 | 40 | 42 | 40 |

No prior small or tiny match from either control disappeared. The controls together had 35 distinct small matches at 128 and 28 at 512. The joint rule added four and five respectively beyond that union. At 128 all four were on PS78. At 512, PS77 #13 and #22 and PS78 #7, #20 and #43 were new. Only three of 48 mask photos qualified for full-resolution detail inference. Those three contain 84/133 small and 61/67 tiny targets. On other blast photos joint matched 19 of 49 small regions with no new ones beyond the controls. [Region identities](Benchmark/identities.csv) and [source breakdown](Benchmark/by_source.csv).

The 451 retained blast alerts refer to different photos from the marked cohort. A photo alert needs eight connected pixels on the 128 grid. A strict lesion match requires a one-to-one assignment with at least 0.50 intersection over union (IoU). **Two larger marked lesions lost their matches** at the separation stage. BLAST2_031 #12 dropped from 0.528 to 0.312 IoU and PS76 #4 from 0.516 to 0.178. The separation rule restored the original A_filtered coverage in each case. Neither loss came from the later margin veto.

## Which change mattered

1. Separation protected nearby predictions from merging and recovered the small matches that combined had lost. At 512 it reduced merges from 10 to 8 and increased splits from 16 to 19. Small matches went from 26 to 28. At 128 they went from 34 to 35.
2. The detail rule added five native and four 128 matches using isolated proposals from a nine-tile pass of the existing model. Processing requires a prior alert and both original dimensions at least 1,024 pixels. Among the 894 Rifat screen images, 694 have suitable dimensions. A_filtered alerts on 432 of those, including 346 blast-labelled and 86 healthy-labelled images.
3. The new M head did not supply the extra strict matches. The [separate test without M](Fusion/Attribution/metrics.csv) kept 39 and 33 small matches with identical masks at 512. All 894 [alert decisions](Fusion/Attribution/result.json) were identical. At 128 the unmatched count fell from 121 to 119 without M. [Per-image attribution](Fusion/Attribution/mask_changes.csv).
4. The margin rule rejected no additional alerts beyond the earlier healthy filter. Joint retained the same alert IDs as combined. This decision uses the original image and frozen A and context maps. Inference can skip the spatial work for a photo-only alert.

[Paired stage counts and exact lost IDs](Benchmark/stage_changes.csv) · [Changed pixels](Benchmark/mask_changes.csv) · [Merged pairs](Benchmark/merge_comparison.csv) · {fusion_doc}

## All fixed comparisons

The loss column counts prior native blast alerts that disappeared. Small and tiny refer to the 512 grid here. Boundary F1 allows four pixels at 512. IoU and F1 are percentages.

| Configuration | Healthy | Blast | Lost | Small | Tiny | IoU | F1 | Splits | Merges | Unmatched | Singletons |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
{table(data,'model healthy blast blast_lost small512 tiny512 pooled_iou512 edge_f1512 splits512 merges512 unmatched512 one512')}

The aggregate goal was fewer than 111 healthy alerts, every previous native blast ID and improvements over 34 and 26 small matches. The engineering checks also required preservation of both earlier small and tiny sets, zero unmatched native single pixels, no increases beyond 127 unmatched predictions, 16 splits or 10 merges and no drop in native IoU or boundary F1 from combined. No configuration cleared the aggregate goal. Only the predeclared joint method could advance.

[Both grids and brown-spot controls](Benchmark/metrics.csv) · [Region gains and losses](Benchmark/region_changes.csv) · [Screen changes with historical flags](Benchmark/photo_changes.csv) · [All decisions](Benchmark/photos.csv)

## Training and twelve-pass check

Training updated 9,500 weights of a local RGB correction to A. SegFormer B0, the earlier heads and 256 context network remained frozen. Each of the 439 fit photos contributed one training view per epoch, totaling 5,268 exposures. Fit and development groups were disjoint for M. Exact hashes did not cross fit, development, the 48 pairs, the 894 screen photos or the 23 external healthy images. The development cohort cannot establish independence from the earlier systems. A had previously trained on two of the development photos containing all 11 tiny regions. B had also seen those two and all 36 healthy development photos. The other 30 photos had previously served in development. [Exposure by source](Benchmark/exposure.csv) · [Split checks](Benchmark/overlap.json).

On development, A, selected epoch 4 and terminal epoch 12 had 15, 16 and 16 small matches out of 59. All twelve checkpoints missed all 11 tiny regions. All three flagged 15/15 blast photos. Healthy alerts were 8, 5 and 6 of 36 respectively. The preset development score chose epoch 4. The terminal diagnostic uses identical raw and filtered rules and does not change the decision. Both direct forms of M at epochs 4 and 12 missed Rifat0035, a prior native blast alert. More training increased direct matched counts and healthy alerts for M_filtered, with 21 native splits at epoch 4 and 23 at epoch 12.

| Method | Epoch | Healthy | Blast | Small 128 | Small 512 | Tiny 512 | IoU 512 % | F1 512 % | Splits | Unmatched |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
{table(epoch_rows,'model epoch healthy blast s128 s512 tiny iou bf splits unmatched')}

[Training details](Training/README.md) · [Learning curves](Training/logs/history.csv) · [Epoch 4 vs 12 alerts](Benchmark/Epoch12/screen.csv) · [Terminal target changes](Benchmark/Epoch12/target_changes_paired.csv)

## Native deployment parity

The [shared reader](Benchmark/native.py) decodes full RGB data using EXIF orientation. It matched the earlier native reader on all 942 inputs. The 48 mask-pair maps reproduced exactly. The 894 screen maps used 700 fresh native passes and 194 cached probability triples with byte-identical RGB inputs. All 192 prior binary masks and both control flag sets were verified. Both native controls identified the same 451 blast photos. The earlier reduced JPEG screen identified 452, with three IDs lost and two gained on changing to native. A_filtered and combined had 115 and 113 historical healthy alerts respectively. These figures answer different decoding conditions.

The alert shortcut matched all six full spatial modes on all 48 pairs and {load(here/'screen_done.json')['photos_checked']} additional screen examples. Joint flags were also checked against a separate replay on all 894 photos. After writing the decision, the reused external healthy check recorded {external_counts}. All ten methods flagged ORYSA_18 and ORYSA_25 here. Their source files are 3984×2656 with EXIF orientation 8. The earlier draft loader used 996×664 without rotation and previously reported zero alerts. A [paired test of resolution and orientation](Benchmark/external_2x2.csv) reproduced zero alerts at both resolutions in the stored orientation and two at both resolutions after EXIF correction for A_filtered, combined and joint. Orientation accounts for the change on this sample. Photo labels do not localize disease. Neither the repeated comparisons nor a small external healthy check establish performance on new material.

[Decoder audit](Benchmark/input_check.csv) · [Legacy and native controls](Benchmark/controls.csv) · [Eligibility and flag changes](Benchmark/screen.csv) · [Full vs fast screen sample](Benchmark/screen_parity.csv) · [Independent alert replay](Benchmark/alert_check.csv) · [All external results](Benchmark/external.csv)

## Run from the Leafy AI project root

Use fresh PNG output names. The first command uses the [tested default](Benchmark/selected_test.json), the second requests joint explicitly. The third rebuilds the comparison using the existing weights, mappings and data.

~~~powershell
.\\Outputs\\17_Multiscale\\Training\\predict.ps1 -Image ".\\leaf.jpg" -Output ".\\default.png"
.\\Outputs\\17_Multiscale\\Training\\predict.ps1 -Image ".\\leaf.jpg" -Output ".\\joint.png" -Mode joint
.\\Outputs\\17_Multiscale\\Benchmark\\run.ps1
~~~

[Benchmark script](Benchmark/run.ps1) · [Probability cache](Maps/) · [All masks](Benchmark/Masks/) · [Earlier diagnosis](../16_Diagnosis/README.md)
'''
if (root/'Blind/README.md').exists(): text=text.replace('## What improved','## Optional follow-up after the primary study\n\nThe [joint_veto research mode](Blind/README.md) removed three additional healthy alerts, reaching **108/420 healthy alerts, 451/474 blast alerts and 39/116 and 33/133 small matches**. All paired masks remained unchanged from joint, including its two larger losses. This later experiment did not change the selection. [Review the three changes](Blind/Benchmark/Checks/healthy.html) · [Supplemental results](Blind/Benchmark/README.md) · [Run explicitly](Blind/predict.ps1).\n\n## What improved')
links=re.findall(r'\]\(([^)]+)\)',text)
for link in links:assert (root/link).exists(),link
(root/'README.md').write_text(text,encoding='utf8')
idxfile=root.parent/'README.md';s=idxfile.read_text(encoding='utf-8-sig')
if '17_Multiscale/README.md' not in s:
 s=s.replace('[Current diagnosis]','[Multiscale comparison](17_Multiscale/README.md) · [Diagnosis]',1)
 assert '17_Multiscale/README.md' in s
 idxfile.write_text(s,encoding='utf-8-sig')
print('All links checked',len(links))
