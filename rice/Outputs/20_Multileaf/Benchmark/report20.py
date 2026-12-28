from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import json,csv,os,html,re
from collections import Counter
here=Path(__file__).resolve().parent
root=here.parent
def read(path):
 with (here/path).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def obj(path):return json.loads((here/path).read_text(encoding='utf-8-sig'))
def put(path,txt):(here/path).write_text(txt,encoding='utf8')
def save(name,arr,cols):
 with (here/name).open('w',encoding='utf8',newline='') as f:
  w=csv.DictWriter(f,fieldnames=cols);w.writeheader();w.writerows(arr)
q=read('photos.csv')
summary=read('summary.csv')
m=read('metrics.csv')
per=read('per_image.csv')
lock=obj('../Training/locked.json')
check=obj('complete.json')
methods=['A_filtered','combined','joint_veto','control','multi']
show=dict(A_filtered='A filtered',combined='Combined',joint_veto='Joint veto',control='Control',multi='Multileaf')
for k in ['control','multi']:
 assert lock[k]['epoch']==16 and all(r[k]==r[k+'16'] for r in q)
def group(g,l,k):return next(x for x in summary if x['group']==g and x['label']==l and x['method']==k)
def val(g,l,k):return int(group(g,l,k)['alerts'])
def metric(n,k):return next(x for x in m if x['grid']==str(n) and x['model']==k)
def changed(r):return len({r[k] for k in methods[2:]})>1
def font(n):return ImageFont.truetype(os.environ['WINDIR']+'/Fonts/segoeuib.ttf',n)
canvas=Image.new('RGB',(1330,914),'#f4f6f2');d=ImageDraw.Draw(canvas)
def text(x,y,t,n=20,cl='#1b3e32'):d.text((x,y),t,font=font(n),fill=cl)
text(34,18,'Positive photo alerts',34)
text(34,68,'Each row uses the same photographs. Lower healthy counts and higher blast counts are preferable.',20)
for i,(g,l) in enumerate([('archive','Healthy'),('archive','Blast'),('screen','Healthy'),('screen','Blast')]):
 x=33+640*(i%2);y=125+360*(i//2)
 d.rounded_rectangle((x,y,x+623,y+340),12,fill='white',outline='#d9e4db')
 text(x+18,y+14,('Zenodo holdout' if g=='archive' else 'Rifat screen')+'   /   '+l,23)
 for j,k in enumerate(methods):
  cur=group(g,l,k);a,n=[int(cur[t]) for t in ('alerts','n')]
  h=y+80+j*50
  text(x+18,h-1,show[k],18)
  d.rounded_rectangle((x+173,h+4,x+491,h+22),8,fill='#e9eeeb')
  if a:d.rounded_rectangle((x+173,h+4,x+173+318*a/n,h+22),6,fill=('#b3603e' if l=='Healthy' else '#216a50') if k=='multi' else '#8aa69c')
  text(x+506,h-1,f'{a} / {n}',18)
text(32,860,'Source labels are image-level. Each raw count is shown, including small groups with weak statistical power.',18)
canvas.save(here/'Alerts.png')
gallery=['''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Review changed alerts</title><style>body{font:16px/1.5 Segoe UI,sans-serif;max-width:1380px;margin:20px auto;padding:0 16px;color:#173f31;background:#f3f6f2}a{color:#165b44}section{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,540px),1fr));gap:14px}article{background:white;padding:12px;border-radius:10px}img{width:100%;height:auto}h2{margin-top:36px}h3,p{margin:5px 0}small{overflow-wrap:anywhere}</style><h1>Alert review</h1><p>All held archive photos and all changes across the five methods. Select a picture for details. Pink shows raw A response before cleanup. A patch score appears only when the protection rules allow the verifier to act. Scores below 0.25 clear the alert.</p><p><a href="#changed">Verifier changes</a> · <a href="#archive">Archive holdout</a> · <a href="#earlier">Earlier model differences</a></p>''']
for key,title,rows in [('changed','Verifier changes',[x for x in q if changed(x)]),('archive','All held Zenodo photos',[x for x in q if x['group']=='archive']),('earlier','Changes between earlier models',[x for x in q if x['group']!='archive' and not changed(x) and x['preview']])]:
 gallery.append(f'<h2 id="{key}">{title} · {len(rows)}</h2><section>')
 for r in rows:
  assert (here/r['preview']).is_file()
  path=html.escape(r['preview'].split('/')[-1])
  desc=' · '.join(show[k]+' '+('alert' if r[k]=='1' else 'clear') for k in methods[2:])
  gallery.append(f'<article><h3>{html.escape(r["id"])} · {r["label"]}</h3><p>{desc}</p><a href="{path}"><img src="{path}" alt="Decision review {r["id"]}" loading="lazy"></a><small>Group {html.escape(r["group_id"])} · {r["reason"]}</small></article>')
 gallery.append('</section>')
put('Review/index.html',''.join(gallery)+'</html>')
changes=[]
for n in [128,512]:
 base={r['id']:r for r in per if r['model']=='joint_veto' and r['grid']==str(n)}
 for k in ['control','multi']:
  for v in per:
   if v['model']!=k or v['grid']!=str(n):continue
   b=base[v['id']]
   if v['flag']==b['flag'] and all(v[t]==b[t] for t in ['tp','fp','matched','small','tiny']):continue
   changes.append(dict(model=k,grid=n,id=v['id'],label=v['label'],tp_lost=int(b['tp'])-int(v['tp']),fp_cleared=int(b['fp'])-int(v['fp']),match_lost=int(b['matched'])-int(v['matched']),small_lost=int(b['small'])-int(v['small']),tiny_lost=int(b['tiny'])-int(v['tiny'])))
save('positive_loss.csv',changes,['model','grid','id','label','tp_lost','fp_cleared','match_lost','small_lost','tiny_lost'])
print('positive losses',changes)
for g in ('archive','screen'):
 for l in ('Healthy','Blast'):
  print(g,l,[val(g,l,k) for k in methods])
for k in methods:
 print(k,*[(metric(n,k)['tp'],metric(n,k)['small'],metric(n,k)['tiny'],metric(n,k)['matched']) for n in (128,512)])
print('decision changes',[(r['id'],r['label'],r['control'],r['multi']) for r in q if changed(r)])
def results_table():
 t=['| Method | Held healthy / 11 ↓ | Held blast / 17 ↑ | Screen healthy / 420 ↓ | Screen blast / 474 ↑ | Small 128 / 116 | Small 512 / 133 |','|---|---:|---:|---:|---:|---:|---:|']
 for k in methods:
  nums=[str(val(g,l,k)) for g in ['archive','screen'] for l in ['Healthy','Blast']]+[metric(n,k)['small'] for n in (128,512)]
  t.append('| '+show[k]+' | '+' | '.join(nums)+' |')
 return '\n'.join(t)
def grid_table():
 t=['| Model | Grid | Matched | Tiny | TP pixels | IoU | Boundary F1 | Unmatched | Single pixels | Splits | Merges |','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
 for n in (128,512):
  for k in methods:
   x=metric(n,k)
   nums=[str(n),f"{x['matched']}/{x['regions']}",f"{x['tiny']}/{x['total_tiny']}",x['tp'],f"{float(x['pooled_iou']):.2%}",f"{float(x['edge_f1']):.2%}",x['unmatched'],x['one'],x['splits'],x['merges']]
   t.append('| '+show[k]+' | '+' | '.join(nums)+' |')
 return '\n'.join(t)
def lost(g,l,base,k):
 return sorted(r['id'] for r in q if r['group']==g and r['label']==l and r[base]=='1' and r[k]=='0')
def clean(a):return ', '.join(a) if a else 'none'
def compare(base,k):
 sections=[]
 for g,l in [('archive','Healthy'),('archive','Blast'),('screen','Healthy'),('screen','Blast')]:
  a=lost(g,l,base,k);b=lost(g,l,k,base)
  if a or b:sections.append(f"| {show[k]} vs {show[base]} | {g} {l} | {len(a)} | {clean(a)} | {clean(b)} |")
 return sections
diff=['| Comparison | Image labels | Removed | Removed IDs | Added IDs |','|---|---|---:|---|---|']+compare('joint_veto','control')+compare('joint_veto','multi')+compare('control','multi')
def describe(k):
 hh=group('archive','Healthy',k);bb=group('archive','Blast',k)
 return f"{show[k]} flagged {hh['flagged_clusters']} of {hh['clusters']} healthy groups and {bb['flagged_clusters']} of {bb['clusters']} blast groups."
masks_equal=not any(int(q['changed_pixels']) for q in read('mask_changes.csv'))
positive='The control and multileaf branches preserved every pixel in all 96 joint masks, so no matched lesion IDs or true-positive pixels changed.' if masks_equal else 'The [pixel and match loss register](Benchmark/positive_loss.csv) lists changes on the 48 mask pairs at both scales.'
links=' · '.join(f'[{title}]({path})' for title,path in [('Data and exclusions','Data/README.md'),('Training and inference','Training/README.md'),('Independent audit','Audit/README.md')] if (root/path).is_file())
doc=f"""# Multileaf experiment

**Keep the existing selection.** Adding 15 multi-leaf photos cleared one further healthy alert ([Healthy0154](Benchmark/Review/screen_Healthy0154.jpg)) and also removed one more blast alert ([Rifat0109](Benchmark/Review/screen_Rifat0109.jpg)) relative to the matched control. Compared with joint_veto, the multileaf model reduced healthy alerts from 108 to 96 of 420 (−2.86 percentage points) and blast alerts from 451 to 439 of 474 (−2.53 points). Both verifiers lost sensitivity. The [existing default](../17_Multiscale/selected.json) remains A filtered. Joint veto is a separate research comparison. Neither new verifier was promoted.

**The apparent retention on the archive and masks is weak evidence.** None of the 17 held blast images, 30 masked blast images or 15 development blast images passed the fixed checks required to let the learned verifier act. Only one held healthy photo, [Z089](Benchmark/Review/archive_Z089.jpg), reached it. Both arms cleared that photo. No extra held decision changed from the added training photos. On the Rifat screen, 35 of 451 previously flagged blast images reached the verifier and 12 were incorrectly suppressed by the multileaf model. Of 108 previously flagged healthy images, 29 reached it and 12 were cleared.

[Alert chart](Benchmark/Alerts.png) · [Changed predictions and all 28 held photos](Benchmark/Review/index.html) · [Training photos and held healthy photos](Data/Healthy.jpg) · [Held blast photos](Data/Blast.jpg)

## Matched results

{results_table()}

Healthy columns count alerts on healthy-labelled photos. Blast columns count positives on blast-labelled photos. A positive means at least eight connected pixels on the 128 grid. These labels do not say whether a particular region is a lesion. The two small columns count matched annotated regions in a separate set of 48 mask pairs.

{describe('joint_veto')} {describe('control')} {describe('multi')} A group is counted once if any photo triggered an alert. These are visual groups based on nearby frames and appearance. The archive does not establish independent farms or capture sessions.

## Reading the changed cases

The added training data altered decisions on just two Rifat images. Healthy0154 has two dark streaks near the lower blade margin. Rifat0109 shows a brown streak near the center. Their multileaf scores were 0.24395 and 0.24342, both just below the 0.25 cutoff. The source labels differ, and neither photo has a confirmed lesion outline for this test. Interpretation is limited by label quality. In held image Z089, the raw overlay includes bright gaps between leaves. The overlays show raw model signals, without establishing their cause.

## Changes by photo ID

{chr(10).join(diff)}

[All paired comparisons](Benchmark/paired.csv) · [All photo scores and protection rules](Benchmark/photos.csv) · [Changes from any prior method](Benchmark/changed.csv)

## Lesion checks

{positive}

{grid_table()}

[Per-scale metrics](Benchmark/metrics.csv) · [Paired matches by size](Benchmark/retention.csv) · [Changed lesion IDs](Benchmark/identity_changes.csv) · [True-positive losses](Benchmark/positive_loss.csv) · [All target-level rows](Benchmark/targets.csv)

The 48 unchanged reference pairs are evaluated at 128 and 512 using the [existing component and boundary evaluator](../15_Boundaries/Benchmark/evaluate15.py). Counts differ across grids because the same labels are rasterized separately. The verifier can only clear an entire prior alert. It cannot add a missed lesion, improve its outline or split touching leaves. The Zenodo photographs carry no supplied leaf outlines, lesion masks or individually recorded vetting decisions.

## What changed in training

The existing SegFormer and its segmentation heads stayed frozen. A separate 11,273-parameter convolutional network scored small and wider views around candidate spots. Each training arm saw the same 439 base photographs and 15 extra slots per epoch. The control repeated 15 older healthy examples per epoch, sampling 141 distinct old photos over the full run, while the treatment filled those slots with 15 additional healthy-labelled Zenodo photographs. Each arm ran 16 passes, 240 optimization steps and 7,264 photo slots. The 7,024 base slots match exactly across arms, including sampling and transform seeds. Both selected the final epoch on the same 68 development photos. The control and multileaf development losses were {lock['control']['loss']:.4f} and {lock['multi']['loss']:.4f}. The control16 and multi16 rows in the CSV files are final-epoch reproducibility checks, identical to the respective selected-model scores.

The verifier examines only positive joint_veto alerts. Large responses, warm-colored regions, strong support from the 256 model and unsuitable component counts bypass the veto. All remaining local scores must be below the frozen 0.25 cutoff to clear a frame. [Training protocol](Training/protocol.md) · [Weights and epoch selection](Training/locked.json) · [Common training pool](Training/legacy.csv) · [New training inputs](Training/new.csv) · [Paired exposure check](Benchmark/training_checked.json)

## Scope and separation

[Zenodo 21140529](https://doi.org/10.5281/zenodo.21140529) supplied the 15 training photos in 12 visual groups and 28 held checks. Exact SHA-256 checks found no overlap with the 402 rejected gallery images, the 13 pending single-leaf candidates, or the 1,449 prior fit, development, mask and Rifat screen records. All 26 healthy archive photos had been placed in the separate Round 18 view-only area. This experiment did not reinstate either review queue. Earlier project photos have visual counterparts in the same archive. The [exposure ledger](../19_Single_Leaf/Exposure/matches.csv) was checked for matching archive members, with no hits in these 43 rows.

The [frozen split](Data/manifest.csv) uses visual grouping and duplicate checks. The archive is small and the framing of healthy scenes differs from many blast images. Neither repeated Rifat testing nor same-archive checks establish field generalization. A result on 17 blast photos cannot establish zero sensitivity loss.

{links}

[Benchmark protocol](Benchmark/protocol.md) · [Data checks](Benchmark/overlap.json) · [Replay record](Benchmark/replayed.json) · [All aggregate counts](Benchmark/summary.csv) · [Benchmark runner](Benchmark/run.ps1)

Replay used original RGB at full JPEG resolution with EXIF orientation, hash-checked model maps and the existing joint-veto rule. The 942-image control replay took {obj('replayed.json')['seconds']:.1f} s. Held inference took {obj('held_replay.json')['seconds']:.1f} s. Scoring took {check['seconds']:.1f} s. The former default selection file remains unchanged.
"""
if (here/'route_summary.md').is_file():
 doc=doc.replace('## Matched results',(here/'route_summary.md').read_text(encoding='utf8')+'## Matched results')
put('../README.md',doc)

doc=(root/'README.md').read_text(encoding='utf8')
for link in re.findall(r'\]\(([^)]+)\)',doc):
 if not link.startswith('https://'):assert (root/link).is_file(),link
for v in re.findall(r'(?:src|href)="([^"]+)"',(here/'Review/index.html').read_text(encoding='utf8')):
 if not v.startswith('#'):assert (here/'Review'/v).is_file()
for f in (here/'Review').glob('*.jpg'):
 with Image.open(f) as im:im.verify()
p=root.parent/'README.md'
idx=p.read_text(encoding='utf-8-sig')
if '20_Multileaf/README.md' not in idx:
 assert '[Healthy photo review]' in idx
 p.write_text(idx.replace('[Healthy photo review]', '[Multileaf experiment](20_Multileaf/README.md) · [Single-leaf and historical review](19_Single_Leaf/README.md) · [Healthy photo review]',1),encoding='utf8')
print('Links verified,',sum(1 for r in q if r['preview']),'gallery entries')

