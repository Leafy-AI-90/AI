"""Render and verify the historical and current comparisons."""
from pathlib import Path
import json,csv,re
here=Path(__file__).resolve().parent
root=here.parent
out=root.parent
prior=out/'12_Augmentation'
def read(p):
 with open(p,encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def get(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def table(rows):
 lines=['| Configuration | Healthy /420 | Blast /474 | Blast lost | Small /116 | Lost | Native /133 | Lost | Tiny /52, /67 | Unmatched 512 | Singles | IoU 128 | IoU 512 |','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
 for r in rows:
  cells=[r[k] for k in ('model','healthy','blast','blast_lost','small','lost128','native_small','lost512')]+[r['tiny']+', '+r['native_tiny'],r['native_unmatched'],r['singletons']]+[f'{float(r[k]):.2%}' for k in ('iou','native_iou')]
  lines.append('| '+' | '.join(cells)+' |')
 return '\n'.join(lines)
def report():
 previous=read(prior/'Benchmark/comparison.csv')+read(prior/'Training/fusion_summary.csv')
 allrows=read(here/'comparison.csv')
 lookup={r['model']:r for r in allrows}
 assert len(allrows)==len(lookup)==102
 assert len(previous)==81 and all(lookup[r['model']]==r for r in previous)
 for filename,col in [('screen','method'),('fragments','tag'),('both_grids','model')]:
  p=read(here/(filename+'.csv'))
  assert len(p)==204 and all(sum(r[col]==k for r in p)==2 for k in lookup)
 current=read(here/'current_scores.csv')
 assert len(current)==23 and all(r['passes']=='0' for r in current)
 assert get(root/'selected.json')==dict(model='A',mode='filtered')
 assert get(here/'release_check.json')['secondary_passes']==[]
 assert sum(int(r['changed_pixels']) for r in read(here/'HN/verify_verified_masks.csv'))==0
 assert not any(r['model']=='HN_verify' for r in read(here/'photo_changes.csv'))
 external=read(here/'external_healthy.csv')
 assert len(external)==23 and all(r['alerts']=='0' and r['n']=='23' for r in external)
 timing=read(here/'training_review.csv')
 features=get(here/'feature_verification.json')
 core=['A_filtered','HN_verify','control_verify','HN_filtered','control_filtered','HN8_filtered','control8_filtered','HN8_verify','control8_verify','verifier_components']
 extra=[r for r in current if r['model'] not in core]
 removed=[r['id'] for r in read(here/'photo_changes.csv') if r['model']=='HN_filtered' and r['label']=='Blast' and int(r['change'])<0]
 assert len(removed)==7
 audit='[Independent release review](Audit/Independent_review.md) · ' if (root/'Audit/Independent_review.md').exists() else ''
 text=f"""# Rice leaf imaging | Hard-negative mining

**Keep A_filtered.** The protected hard-negative rule preserved the 452 previously flagged blast photos and every previously matched small and tiny target. It also left all 115 healthy alerts in place. No tested configuration met the full release conditions.

[Selected configuration](selected.json) · [Run a prediction](Training/README.md) · [102-row comparison](Benchmark/comparison.csv) · [Current scores](Benchmark/current_scores.csv) · [Paired differences](Benchmark/contrasts.csv)

## What changed

- **The primary rule tied the incumbent.** HN_verify retained 452/474 blast-labelled alerts (95.36%) and 115/420 healthy-labelled alerts (27.38%). No photo flag changed across 894 images. All 96 masks from the 48 pairs at two resolutions were pixel-identical to A_filtered. It matched 27/116 small references at 128 and 23/133 at 512. Both grids retained two tiny matches.
- **Using the trained network directly lost detections.** HN_filtered reduced healthy alerts from 115 to 96, a 4.52 percentage point drop. It also removed seven blast alerts. It lost four previous small matches at 128 and five at 512. A new 512 match brought its net native count to 19/133.
- **Additional epochs increased suppression.** At epoch eight, the filtered hard-negative network produced 83 healthy alerts but lost 17 previously detected blast IDs. At that same epoch, uniform negative training produced 118 healthy alerts and 454 blast alerts. Mining removed 35 healthy alerts and 19 blast alerts relative to that matched control.
- **Low small-lesion recall remains unresolved.** Exact preservation of two tiny matches at each resolution leaves 50/52 and 65/67 tiny references undetected. An image flag need not correspond to the marked symptom.

## Matched comparison

HN and control use the development-selected checkpoints from epochs 1 and 7, respectively. Both ran all eight epochs. HN8 and control8 are supplementary last-epoch diagnostics with no role in checkpoint or release selection. Lost columns count specific prior IDs relative to A_filtered. New detections cannot cancel losses. Native means the 512 output grid. IoU is pooled over the 30 blast-labelled mask pairs.

{table([lookup[k] for k in core])}

The matched control and hard-negative arm used identical image order, loss coefficients, seed, optimization schedule, lesion protection and frozen 512 encoder. At their respective selected checkpoints HN_filtered removed 22 healthy and nine blast alerts relative to control_filtered. Comparing epoch eight with epoch eight removes the difference in training duration. The separate component verifier on A_filtered produced no improvement. [Verifier evidence](Audit/README.md)

## Detection identities

HN_filtered lost the blast-labelled photo IDs {', '.join(removed)}. The lost 128 references were PS77 #2, RB11 #3 and #13, and RB13 #7. The five lost 512 references were PS77 #9, RB11 #6, and RB13 #3, #4 and #7. RB13 #3 was tiny. The new native hit was PS81 #6.

[Every prior blast ID](Benchmark/blast_reference_ids.csv) · [Every previously matched small ID](Benchmark/small_reference_ids.csv) · [Changed flags](Benchmark/photo_changes.csv) · [Lost and gained references](Benchmark/lesion_changes.csv) · [Primary mask changes](Benchmark/HN/verify_verified_masks.csv)

## How the networks were trained

Each continuation used 391 unique training photos per epoch. These were 71 fully supervised blast photos, 93 brown-spot competitors, 95 approved partial annotations and 132 reviewed healthy-labelled negatives. Each arm completed 264 optimizer updates and 3,128 image exposures. The existing SegFormer B0 encoder stayed frozen. PyTorch updated 26,896 parameters in the pyramid decoder using AdamW. The two training runs took {float(timing[0]['training_s']):.1f} and {float(timing[1]['training_s']):.1f} seconds.

Both arms gave equal weight to each marked component within the auxiliary positive loss. They penalized decreases on marked foreground where A had probability at least 0.90. Mining ranked negative pixels by the mean of A and current network confidence. It emphasized the top 1% within each healthy photo and within marked brown-spot regions. The control used uniform weighting. Retention was a soft penalty. It did not impose exact detection preservation during training.

Development used 30 photos and a fixed threshold of 0.90. The selection score was foreground IoU less half the brown-spot overlap and 0.1 times each of the two fractions lost from A, previously touched regions and previously flagged blast photos. A development region needed only one predicted pixel of overlap. The harder benchmark requires IoU of at least 0.50 for a one-to-one match. HN lost one of 57 prior development-region touches at every epoch. HN epoch 1 had development IoU 51.92% versus 52.91% for control epoch 7.

[Training protocol](Training/protocol.md) · [Checkpoint and timing audit](Benchmark/training_review.csv) · [HN history](Training/logs/history.csv) · [Control history](Training/control/logs/history.csv) · [Mined pixels](Training/logs/mining.csv) · [Training exposures](Training/logs/exposures.csv) · [Split checks](Benchmark/scope.json)

## Operating rules

**Raw** thresholds each 512 model at 0.90. **Filtered** substitutes it into the established glare, context and debris pipeline. **Verify** starts with A_filtered. It suppresses a whole prediction only when the trained network has no eight-pixel alert, no support at 0.90 near A’s active pixels, and the 256 context has no local support at 0.85. The vicinity is a two-pixel dilation on the 128 grid. Context omits the local 512 requirement. Two_cue omits the context requirement. Both still require an absent trained-network alert. These alternatives are secondary.

{table(extra)}

## Decision and scope

The [locked rule](Benchmark/protocol.md) required fewer than 115 healthy alerts, all 452 prior blast IDs, all small matches including tiny targets, no unmatched native single pixels and no more than 136 unmatched native components. The sole eligible primary was HN_verify. Neither the matched control nor any secondary configuration qualified. The screen uses eight connected predicted pixels on the 128 grid. Region assignment maximizes summed IoU with eight-neighbor connectivity. Small areas are under 32 pixels at 128 or 512 pixels at 512. Tiny means at most four or 64 pixels respectively. The 18 brown-spot pairs measure marked confusion. Unmatched predictions include fragments, boundary mismatches and possible false positives.

The training set, 30 development photos, 48 mask pairs, 894 screen photos and 23 external healthy-labelled photos had no exact cross-split file hashes. The 22 sealed images stayed excluded. The external healthy cohort was scored only after locking the primary choice. All 23 current configurations flagged 0/23. This tiny cohort was used in the prior round and provides no test of blast sensitivity. The screen and mask benchmarks have also been reused. One seed, shared sources, incomplete annotations and possible related photos limit generalization.

{audit}[External totals](Benchmark/external_healthy.csv) · [External photo IDs](Benchmark/external_photos.csv) · [Healthy validation protocol](../12_Augmentation/Healthy/Validation_protocol.md) · [Boundary check](Benchmark/HN_verify_edge_check.csv)

## Historical coverage

The [combined CSV](Benchmark/comparison.csv) contains all 81 historical configurations, including the earlier post-study fusion, plus 21 additional configurations. These rows include operating rules, aliases, controls and last-epoch diagnostics sharing weights. The two incumbent rows were recomputed and matched exactly. Earlier cutoffs and labels are unchanged. Blank loss fields indicate incomplete earlier identity records. The generic MobileNet reference also targeted brown spot. Internal seed and ensemble trials used different available subsets and remain separate.

[Both grids and brown spot](Benchmark/both_grids.csv) · [Fragment sizes](Benchmark/fragments.csv) · [Image-level totals](Benchmark/screen.csv) · [Earlier internal trials](../11_Suppression/Benchmark/trials.csv) · [Generic model logs](../11_Suppression/Benchmark/generic_models.csv) · [Last round](../12_Augmentation/README.md)

## Reproduction

From the Leafy AI project directory in PowerShell, use a source photo and a new PNG destination.

~~~powershell
.\\Outputs\\13_Hard_Negatives\\Training\\predict.ps1 -Image ".\\leaf.jpg" -Output ".\\new-mask.png"
.\\Outputs\\13_Hard_Negatives\\Benchmark\\run.ps1
~~~

The first command runs [the selected pipeline](Training/predict.ps1). The second [reproduces the tables](Benchmark/run.ps1) from the locked weights, original sources and saved probabilities. It rebuilds missing feature-derived maps and verifies hashes before scoring. Keep the prior model folders and project environment in place. See [training details](Training/README.md) for the experimental checkpoints.\n\nThe temporary 4.57 GB evaluation-feature batches under Maps have been removed. The [retained probabilities and cache guide](Maps/README.md) explain their automatic regeneration. Training and development features live separately under Training/cache. To include the follow-up on freshly streamed features, append `-Regional` to the benchmark command.

Recomputing A from source images took {sum(v['seconds'] for v in features.values()):.1f} s using three CPU threads. The raw probability maps matched the prior maps exactly. Both new models had identical encoder tensors to A. Cached 512 features permitted separate scoring of the trained decoders. Fresh single-photo predictions on 16 boundary cases agreed with the batch flags for A_filtered and HN_verify. [Feature audit](Benchmark/feature_verification.json) · [Release record](Benchmark/release_check.json)
"""
 addon=here/'Regional/section.md'
 if addon.is_file():text+='\n'+addon.read_text(encoding='utf-8-sig').strip()+'\n'
 for dest in re.findall(r'\]\(([^)]+)\)',text):assert (root/dest).exists(),dest
 (root/'README.md').write_text(text,encoding='utf8')
 idx=out/'README.md';s=idx.read_text(encoding='utf-8-sig')
 if '13_Hard_Negatives/README.md' not in s:
  assert '[Latest augmentation study]' in s
  idx.write_text(s.replace('[Latest augmentation study]','[Latest hard-negative study](13_Hard_Negatives/README.md) · [Augmentation study]',1),encoding='utf-8-sig')
 print('Verified all prior rows, 102 comparison rows and report links.')
if __name__=='__main__':report()

