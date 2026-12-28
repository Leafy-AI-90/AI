from pathlib import Path
import csv,json,re
here=Path(__file__).resolve().parent
def read(tag):
 with (here/f'{tag}.csv').open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
totals=read('summary')
records=read('screen_photos')
targets=read('retention')
measures=read('metrics')
external=read('external')
changed=[q for q in records if q['veto']=='1']
data={(q['label'],q['comparison']):q for q in totals}
h=data['Healthy','joint'];b=data['Blast','joint']
def names(label):
 return ', '.join(q['id']+' ('+q['reason']+')' for q in changed if q['label']==label) or 'None'
def table():
 return '\n'.join('| '+' | '.join([q['model'],q['grid'],q['matched'],q['small'],q['tiny'],q['splits'],q['merges'],q['unmatched'],f"{100*float(q['pooled_iou']):.3f}",f"{100*float(q['edge_f1']):.3f}"])+' |' for q in measures)
if b['lost']!='0':verdict='The extra rule failed the photo sensitivity requirement.'
elif h['lost']!='0':verdict='The extra rule reduced alerts on the healthy-labelled screen without losing a previously flagged blast photo.'
else:verdict='The extra rule did not reduce healthy alerts.'
text=f'''# Additional alert veto · Exploratory result

**{verdict}** Healthy alerts changed from 111 to {h['after']} of 420. Blast alerts changed from 451 to {b['after']} of 474. The original joint comparison and [selected default](../../selected.json) remain unchanged.

The additional module was developed separately after the main experiment. Its runtime file was hash-locked before comparative scoring. This tests a supplemental veto on reused photos. It is outside the primary decision rule. Only a prior joint alert can be removed. No mask is enlarged.

| Decision | Before | After | Removed |
|---|---:|---:|---:|
| Healthy alerts | 111 | {h['after']} | {h['lost']} |
| Blast alerts | 451 | {b['after']} | {b['lost']} |
| External healthy alerts / 23 | 2 | {sum(int(q['current']) for q in external)} | {sum(int(q['veto']) for q in external)} |

**Healthy alerts removed.** {names('Healthy')}

**Blast alerts removed.** {names('Blast')}

The unsupported rule requires weak aligned 256 support and little red color. The green rule checks for uniformly green-dominant evidence. These visual checks cannot distinguish every ambiguous or early mark.

## Mask-level effects

The gate uses the joint 128 alert for both grids. If it vetoes the image, both masks become empty. Native and projected counts use the same 30 blast annotations, with 18 additional brown-spot challenges assessed separately. The comparison removed {sum(int(q['veto']) for q in read('benchmark_photos'))} alerts among all 48 pairs.

| Rule | Grid | All hits | Small | Tiny | Splits | Merges | Unmatched | IoU % | Boundary F1 % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
{table()}

[Main study](../../README.md) · [Rule](../veto.py) · [Test plan](protocol.md) · [Hash lock](lock.json) · [Photo decisions](screen_photos.csv) · [Control comparisons](summary.csv) · [Mask flags](benchmark_photos.csv) · [Region retention](retention.csv) · [Metrics](metrics.csv) · [External photos](external.csv) · [Rebuild](run.ps1)
'''
for p in re.findall(r'\]\(([^)]+)\)',text):assert (here/p).exists(),p
(here/'README.md').write_text(text,encoding='utf8')
print(text.splitlines()[2])
