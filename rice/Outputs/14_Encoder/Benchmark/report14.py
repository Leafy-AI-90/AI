"""Transparent primary and secondary comparisons. Aggregate figures must reproduce paired evidence."""
from pathlib import Path
import csv,json,re,sys
here=Path(__file__).resolve().parent;root=here.parent;out=root.parent
def read(p):
 with open(p,encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def get(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def pct(q):return f'{100*float(q):.2f}%'
def join(results):return ', '.join(results) if results else 'none'
def report():
 current=read(here/'current_scores.csv')
 by={r['model']:r for r in current}
 train=read(here/'training_review.csv')
 old=out/'13_Hard_Negatives/Benchmark';prior=read(old/'comparison.csv')+read(old/'Regional/comparison.csv')
 allrows=read(here/'comparison.csv');idx={r['model']:r for r in allrows}
 assert len(allrows)==len(idx)==123
 assert len(prior)==103 and all(all(idx[r['model']][k]==r[k] for k in r) for r in prior)
 for file,col in [('screen','method'),('both_grids','model'),('fragments','tag')]:
  g=read(here/(file+'.csv'))
  assert len(g)==246 and all(sum(r[col]==k for r in g)==2 for k in idx)
 ext={r['model']:r for r in read(here/'external_healthy.csv')}
 assert len(ext)==len(current)==22 and set(ext)==set(by)
 a=by['A_filtered'];p=by['FT_dual'];control=by['control_dual']
 decision=get(root/'selected.json')
 picked=decision['model']+'_'+decision['mode']
 assert not any(r['model']=='FT_dual' for r in read(here/'photo_changes.csv')+read(here/'lesion_changes.csv'))
 assert p['native_unmatched']=='142'
 assert picked==('FT_dual' if p['passes']=='1' else 'A_filtered')
 primary='Adopt FT_dual for the research pilot.' if p['passes']=='1' else 'Keep A_filtered.'
 strict=[k for k,r in by.items() if r['strict_goal']=='1']
 qualifies=[k for k,r in by.items() if r['passes']=='1']
 partial=[k for k,r in by.items() if r['gain_without_tradeoff']=='1' and k not in strict]
 def verdict(key):return 'passed' if p[key]=='1' else 'failed'
 def table(rows):
  lines=['| Rule | Healthy /420 | Blast /474 | Lost blast | Small /116 | Lost | Native /133 | Lost | Tiny /52, /67 | Unmatched 512 | Singles | IoU 512 | External /23 |','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
  for r in rows:
   cells=[r[k] for k in ['model','healthy','blast','blast_lost','small','lost128','native_small','lost512']]+[r['tiny']+', '+r['native_tiny'],r['native_unmatched'],r['singletons'],pct(r['native_iou']),ext[r['model']]['alerts']]
   lines.append('| '+' | '.join(cells)+' |')
  return '\n'.join(lines)
 def signed(a,b,key):return f"{int(a[key])-int(b[key]):+d}"
 def short(r):return f"{r['healthy']} healthy-labelled and {r['blast']} blast-labelled flags, {r['small']}/116 and {r['native_small']}/133 small matches"
 main=[a,by['FT_dual'],by['control_dual'],by['FT_filtered'],by['control_filtered'],by['FT_raw'],by['control_raw'],by['A_raw']]
 additional=[by[k] for k in ['FTplus_dual','controlplus_dual','FTplus_filtered','controlplus_filtered','FTplus_raw','controlplus_raw']]
 ablations=[r for r in current if r not in main and r not in additional]
 target=read(here/'target_counts.csv')
 def identity(name):
  changes=read(here/'lesion_changes.csv')
  out=[]
  for side in ('128','512'):
   t=next(v for v in target if v['grid']==side and v['model']==name and v['scope']=='small')
   labels=[]
   for change in ('-1','1'):
    ids=[v['id']+' #'+v['region'] for v in changes if v['model']==name and v['grid']==side and v['change']==change]
    assert len(ids)==int(t['lost' if change=='-1' else 'added'])
    labels.append(join(ids))
   out.append(f"| {name} | {side} | {labels[0]} | {labels[1]} |")
  return '\n'.join(out)
 def delta(name,ref):
  x,y=by[name],by[ref]
  return '| '+' | '.join([name,ref]+[signed(x,y,k) for k in ['healthy','blast','small','native_small','native_unmatched']])+' |'
 details=read(here/'photo_changes.csv')
 photo_ids=join([r['id'] for r in details if r['model']=='FT_dual' and r['label']=='Blast' and r['change']=='-1'])
 native=read(here/'FT/dual_verified_masks.csv')
 same=''
 equal=here/'control2/comparison.csv'
 if equal.exists():
  diag=read(equal)
  assert len(diag)==2
  checks={r['model']:r for r in diag}
  assert read(here/'control2/screen.csv')
  lines=['### Equal exposure check','', 'FT selected epoch 2 and the decoder-only control selected epoch 1. The control’s first two development scores tied, so the earlier checkpoint won. Their selected weights had seen 890 and 445 image presentations, respectively. The [additional check](Benchmark/same_epoch.md) compares both at epoch 2, after 66 optimizer updates and 890 identical image presentations each. It was specified while the control was still training, before its screening results. It does not affect selection.','', '| Epoch 2 | Healthy | Blast | Prior blast lost | Small 128 | Lost | Small 512 | Lost | Native unmatched |','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
  for rr in [by['FT_filtered'],checks['control2_filtered'],by['FT_dual'],checks['control2_dual']]:
   lines.append('| '+' | '.join(rr[k] for k in ['model','healthy','blast','blast_lost','small','lost128','native_small','lost512','native_unmatched'])+' |')
  lines+=['','These decoder epoch 2 diagnostics are separate from the 123-row table and external check. [Additional scores](Benchmark/control2/comparison.csv) · [Per-photo decisions](Benchmark/control2/screen.csv) · [Small references](Benchmark/control2/regions.csv)']
  same=chr(10).join(lines)
 independent=' · [Independent review](Audit/README.md)' if (root/'Audit/README.md').exists() else ''
 trainer='[Training details](Training/README.md)' if (root/'Training/README.md').exists() else '[Training code](Training/refine.py)'
 txt=f"""# Encoder fine-tuning and healthy-photo study

**{primary}** FT_dual left all 894 photo decisions unchanged. It flagged 115/420 healthy-labelled photos and 452/474 blast-labelled photos. It retained the same 27/116 small matches at 128 and 23/133 at 512, including only two tiny matches on each grid. Unmatched 512 components increased from 136 to 142.

[Selected configuration](selected.json) · [Current scores](Benchmark/current_scores.csv) · [Full 123-row comparison](Benchmark/comparison.csv) · [Healthy photos and sources](Healthy/README.md) · {trainer}{independent}

## Decision

The [primary scorecard](Benchmark/target_counts.csv) tracks previous, lost and gained target identities for every mode. The strict goal required fewer than 115 healthy-labelled alerts among 420 photos, retention of all 452 prior blast-labelled flags among 474, and gains above 27/116 and 23/133 small references without losing earlier matches, including tiny targets. Adoption also required at most 136 unmatched native components and zero unmatched native single pixels. The sole eligible primary was FT_dual. The [benchmark protocol](Benchmark/protocol.md) was saved before the first training run. The training team saved [the training protocol](Training/protocol.md) after optimization began and before its first checkpoint. The [supplement](Benchmark/secondary.md) was documented before either primary arm was scored.

- {('Configurations meeting the strict goal included '+join(strict)+'.') if strict else 'No configuration met all three requested goals.'}
- {('Partial improvements included '+join(partial)+'. This category does not enforce the fragmentation limits.') if partial else 'No other rule improved a healthy or small-target endpoint while preserving every required ID and avoiding more healthy alerts.'}

All rules except the primary are diagnostic. Control denotes this study’s decoder-only continuation. In the combined CSV its first-stage prefix is decoder14 to distinguish it from the prior hard-negative control. A new hit cannot cancel the loss of a prior photo or small target. The two grids use different connected components, so their hit counts should be interpreted separately.

## Main comparison

FT updates all four SegFormer B0 encoder stages and the pyramid decoder. Control updates the decoder alone. Both see the same augmentations in the same order. Raw measures the network alone. Filtered replaces the 512 branch of the earlier pipeline. Dual uses the trained branch to verify alerts and recover small components. The native columns measure 512 outputs. Both IoU scores and marked brown-spot confusion appear in [the detailed table](Benchmark/both_grids.csv).

{table(main)}

### Effect of changing the encoder

Each row is the first configuration minus its reference. Negative counts mean fewer flags, matches or unmatched components. Pairing the two training arms isolates encoder updates under the training and development-selection recipe. If their chosen epochs differ, training duration differs as well.

| Configuration | Reference | Healthy | Blast | Small 128 | Small 512 | Unmatched 512 |
|---|---|---:|---:|---:|---:|---:|
{delta('FT_raw','control_raw')}
{delta('FT_filtered','control_filtered')}
{delta('FT_dual','control_dual')}
{delta('FT_dual','A_filtered')}
{delta('FTplus_dual','FT_dual')}
{delta('controlplus_dual','control_dual')}

[All paired comparisons](Benchmark/contrasts.csv) · [Added and removed flags](Benchmark/photo_changes.csv) · [All prior blast IDs](Benchmark/blast_reference_ids.csv)

{same}

## Identity audit

Prior blast-labelled IDs lost by FT_dual were {photo_ids}. Of 96 paired outputs across 48 mask pairs and two grids, {sum(int(r['changed_pixels'])>0 for r in native)} changed relative to A_filtered. [Independent pixel accounting](Benchmark/FT/dual_verified_masks.csv)

| Rule | Grid | Lost small targets | Added small targets |
|---|---:|---|---|
{identity('FT_dual')}
{identity('FT_filtered')}
{identity('FTplus_dual')}

[All changed references](Benchmark/lesion_changes.csv) · [Prior matches](Benchmark/small_reference_ids.csv) · [Small and tiny gains and losses](Benchmark/target_counts.csv) · [Fragmentation](Benchmark/fragments.csv)

## Extra healthy source and one more training pass

The [secondary continuation](Benchmark/secondary.md) added 32 reviewed AACS field images, taking the unique training pool from 445 to 477. It continued from the development-selected checkpoints for one pass with fresh augmentations. The extra source, pass and augmentation seed all changed. The comparison cannot attribute a difference to the additional photos alone. FTplus_filtered matched an additional native target on PS79, region 12. It lost the same two 128 targets and the same blast-labelled photo as FT_filtered. It had no role in the release choice.

{table(additional)}

## Protection and recovery rules

Suppress removes a frame only if the student has no eight-pixel alert and no local 0.90 support, and either the frozen 256 branch lacks local 0.85 support or a previous colour check indicates a rim, green or streak artifact. The local area is a two-pixel dilation of A_filtered at 128. Recover can add isolated components only to previously flagged frames. It requires peak A probability of 0.70, separation from old regions and areas of 1–31 pixels at 128 or 8–511 pixels at 512. Dual applies both decisions. Recovery alone cannot rescue an entirely missed photo. Suppression can remove a true alert.

{table(ablations)}

[Fixed evaluation rules](Benchmark/protocol.md) · [Policy code](Training/verification.py) · [Synthetic cutoff checks](Benchmark/logic_checks.csv)

## Training and checkpoint selection

Training used PyTorch with AdamW. The primary arms each saw 71 blast photos, 93 brown-spot competitors, 95 approved partial annotations and 186 healthy-labelled photos. The 186 comprise 132 earlier [RiceLeafBD](https://data.mendeley.com/datasets/sjkptpgv79/1) photos and 54 additional originals from that source. The separate continuation added 32 [AACS field photographs](https://github.com/ai-agriculture-circuits-and-systems/rice_leaf_disease_classification/tree/b0fedea3cf0e5da17d735d89620e7d5a0613df6c). Each primary arm had 1,335 exposures over three epochs. Each secondary arm had one additional pass on 477 photos, including 218 healthy-labelled originals. An augmented view is another exposure to the same photo. It does not increase the count of independent originals.

The paired continuations were checked for identical transformed image hashes and order within each stage. The image and label transformations used right-angle rotations and flipping. The supervised branch retained the full frame and transformed each label with its photo. Brightness varied by up to 5%, gamma by 4% and colour channels by 2%. Healthy images used 434–512 pixel square crops resized to 512, with brightness varying by up to 13%, gamma by 12% and colour channels by 5.5%. The blur probability was 15%. The training loss emphasized small regions, penalized reductions on strong prior foreground and used both average and high-scoring healthy negative pixels.

| Arm | Parameters updated | Chosen epoch | Development IoU | Dev small /21 | Dev blast alerts | Training seconds |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(f"| {r['arm']} | {int(r['trainable']):,} | {r['chosen']} | {pct(r['dev_iou'])} | {r['dev_small']} | {r['dev_alerts']} | {float(r['train_seconds']):.1f} |" for r in train)}

Checkpoint choice used 30 development photos only. The development score combined foreground overlap, marked brown confusion, small-target recall and penalties for losing earlier small matches or blast-labelled alerts. A originally matched 9/21 small development references and flagged 13 blast-labelled development photos. These are different from the benchmark targets and from the separate 894-photo screen.

[Verified training records](Benchmark/training_review.csv) · [First-stage training IDs](Training/logs/train.csv) · [First-stage transforms](Training/logs/exposures.csv) · [Additional photos](Healthy/train_extra.csv) · [Scope check](Benchmark/scope.json)

## Limits and history

The 894-photo screen uses weak source labels. Any eight-connected predicted region with at least eight positive pixels at 128 flags a photo. This does not verify lesion localization or confirmed disease status. The mask benchmark evaluates 30 blast-labelled and 18 brown-spot pairs. One-to-one assignment maximizes summed IoU, with a minimum of 0.50. Small areas are below 32 pixels at 128 or 512 at 512. Tiny means at most four or 64 pixels. Unmatched components include boundary errors, fragments and possible false positives.

The 23 external healthy-labelled representatives were scored after locking the primary selection. All 22 current configurations flagged zero of these 23 photos. These images were used in earlier studies and cannot measure blast sensitivity. There was no exact cross-split file overlap. Shared plant or camera effects remain possible. One seed and repeatedly used evaluation sets limit generalization. The sealed 22 were excluded.

The combined history includes 103 earlier configurations, including the previous regional follow-up, plus 20 new operating configurations. A_raw and A_filtered were reproduced. Some historical rows share weights, and earlier pass fields reflect their own criteria. This study's matched control is labelled decoder14 in cross-study CSVs and control in the current-only tables. Internal seed and generic model comparisons have different coverage.

[Screen totals](Benchmark/screen.csv) · [External photo IDs](Benchmark/external_photos.csv) · [Earlier seed and ensemble trials](../11_Suppression/Benchmark/trials.csv) · [Generic model records](../11_Suppression/Benchmark/generic_models.csv)

## Run from the project directory

~~~powershell
.\\Outputs\\14_Encoder\\Training\\predict.ps1 -Image ".\\leaf.jpg" -Output ".\\new-mask.png"
.\\Outputs\\14_Encoder\\Benchmark\\run.ps1
~~~

Use an existing RGB image and a fresh output path. The first command reads [the locked selection](selected.json). The second [reproduces the benchmark](Benchmark/run.ps1) from the retained probability maps in Maps and regenerates missing maps from locked checkpoints. The project environment, source photographs and earlier model folders must remain available.
"""
 for link in re.findall(r'\]\(([^)]+)\)',txt):assert link.startswith('https://') or (root/link).exists(),link
 (root/'README.md').write_text(txt,encoding='utf8')
 index=out/'README.md';s=index.read_text(encoding='utf-8-sig')
 if '14_Encoder/README.md' not in s:
  assert '[Latest hard-negative study]' in s
  s=s.replace('[Latest hard-negative study]','[Latest encoder comparison](14_Encoder/README.md) · [Hard-negative study]',1)
  index.write_text(s,encoding='utf-8-sig')
 print('Verified 123 combined configurations and all report links.')
if __name__=='__main__':report()

