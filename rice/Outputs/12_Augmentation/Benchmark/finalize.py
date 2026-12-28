"""Cross-check tables and link the separately scored follow-up without changing the primary choice."""
import csv,re,json
from pathlib import Path
here=Path(__file__).resolve().parent
root=here.parent
def read(file):
 with open(file,encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def check():
 primary=read(here/'comparison.csv');extra=read(here/'external.csv')
 assert len(primary)==80 and len(extra)==37
 assert len(read(here/'both_grids.csv'))==len(read(here/'screen.csv'))==len(read(here/'fragments.csv'))==160
 decision=json.loads((root/'selected.json').read_text(encoding='utf-8-sig'))
 assert decision==dict(model='A',mode='filtered') and all(r['passes']=='0' for r in primary[-37:])
 assert [(r['model'],r['alerts']) for r in extra if int(r['alerts'])]==[('D_raw','1'),('D_filtered','1')]
 table={r['model']:r for r in primary}
 expected={'A_filtered':(115,452,27,23,0,0,0),'D_filtered':(135,459,27,22,4,3,0),'E_filtered':(83,439,23,21,4,4,13)}
 for tag,v in expected.items():assert tuple(int(table[tag][k]) for k in ['healthy','blast','small','native_small','lost128','lost512','blast_lost'])==v
 path=root/'README.md'
 doc=path.read_text(encoding='utf8')
 marker='## What changed'
 if marker not in doc:
  at='## Five requested configurations'
  intro=['## What changed','', 'D increased native overlap to 34.78% and flagged seven additional blast-labelled photos. It also added 20 healthy alerts. Four small targets disappeared from the 128-grid matches and four different ones appeared. A tie at 27 therefore hides a loss. The [training audit](Training/README.md) found the targeted zoom kept 97 of 97 selected targets but retained only 211 of 318 secondary small marks, compared with 312 under geometry alone. This is a possible explanation for the trade-off.','', 'E added healthy examples to D and removed 52 healthy alerts relative to D. Relative to the deployed A filter, E removed 32 healthy alerts and 13 blast alerts. It lost four prior small matches at each resolution, with two new matches at 512. The stricter E confirmation requiring both cues removed just one healthy alert while dropping two blast alerts. [Lost and gained targets](Benchmark/lesion_changes.csv) · [Paired photos](Benchmark/photo_changes.csv)','']
  doc=doc.replace(at,'\n'.join(intro)+'\n'+at,1)
 doc=doc.replace('The selected A_filtered pipeline flagged 0/23. The prior A_filtered pipeline flagged 0/23.', 'A_filtered flagged 0/23. D alone flagged one representative, ORYSA_5, with a nine-pixel component at the eight-pixel cutoff. A zero on this small sample does not establish a zero false-alert rate.')
 doc=doc.replace('No tested mode reduced','No primary mode reduced')
 post=root/'Training/fusion_summary.csv'
 if post.exists():
  r=read(post)[0];scr=read(root/'Training/fusion_results/screen.csv');pairs=read(root/'Training/fusion_results/regions.csv')
  assert len(scr)==894 and len(pairs)==249
  for n in ('128','512'):
   assert sum(v['grid']==n and int(v['change'])==-1 for v in pairs)==int(r['lost'+n])
  for lab in ['Healthy','Blast']:
   assert sum(int(v['flag']) for v in scr if v['label']==lab)==int(r[lab.lower()])
   assert sum(int(v['change'])==-1 for v in scr if v['label']==lab)==int(r[lab.lower()+'_lost'])
  doc=doc.split('## Separate post-study check')[0].rstrip()
  text=['## Separate post-study check','',f'The [uncertainty rule](Training/fusion_protocol.md) was defined after reviewing the trial aggregates. It flagged {r["healthy"]}/420 healthy-labelled and {r["blast"]}/474 blast-labelled photos, dropping {r["blast_lost"]} previously flagged blast IDs. It matched {r["small"]}/116 and {r["native_small"]}/133 small references with {r["lost128"]} and {r["lost512"]} previous hits lost. There were {r["native_unmatched"]} unmatched native regions and {r["singletons"]} unmatched native singletons. This follow-up sits outside the 80-row table, locked selection and independent validation. [Scores](Training/fusion_summary.csv) · [Script](Training/fusion_score.py)']
  doc+='\n\n'+'\n'.join(text)+'\n'
 for link in re.findall(r'\]\(([^)]+)\)',doc):assert (root/link).exists(),link
 path.write_text(doc,encoding='utf8')
 print('Verified',len(primary),'core and prior rows,',len(extra),'external rows. Separate fusion score available',post.exists())
if __name__=='__main__':check()

