from compare import *
import re
def report(k):
 table=read(B/'comparison.csv')
 table=[r for r in table if r['model']!='guard_control']
 idx={r['model']:r for r in table};old=idx['res512'];a=idx[k];raw=idx['update']
 assert a['eligible']=='1' and int(a['lost128'])==0 and int(a['lost512'])==0
 assert k in ['guard','verified']
 metrics=read(B/'paired_summary.csv')
 group={r['group']:r for r in metrics if r['model']==k}
 flags=read(B/'guard_control.csv')
 prev={v['id']:v for v in read(B/'per_screen.csv') if v['method']=='res512'}
 assert not any(int(v['changed_pixels']) for v in flags if v['group']=='benchmark')
 controls=[]
 for cl in ['Healthy','Blast']:
  cc=Counter((int(prev[x['id']]['flag']),int(x['without_new'])) for x in flags if x['group']=='screen' and prev[x['id']]['label']==cl)
  controls.append(dict(model='guard_control',group=cl,retained=cc[1,1],lost=cc[1,0],gained=cc[0,1],neither=cc[0,0]))
  print(cl,cc)
  group[cl]=controls[-1]
  assert cc[0,1]+cc[1,1]==(123 if cl=='Healthy' else 452)
 savecsv(B/'comparison.csv',table+[dict(a,model='guard_control',healthy=123)])
 savecsv(B/'paired_summary.csv',[m for m in metrics if m['model']!='guard_control']+controls+[dict(group[n],model='guard_control') for n in ['128 small','512 small']])
 names[k]='Guard with new weights'
 cfg=dict(method='guard_control',input=512,dependencies=['../09_Reviewed/Training/res512/model.safetensors','../09_Reviewed/Training/res256/model.safetensors'])
 cfg['hashes']=[hashlib.sha256((R/p).read_bytes()).hexdigest() for p in cfg['dependencies']]
 (R/'selected.json').write_text(json.dumps(cfg,indent=2))
 same=[]
 for n in [128,512]:
  a1,a2=[np.load(B/(v+'_'+str(n)+'.npz'))['pred'] for v in ['verified','old_filter']]
  same.append(int((a1!=a2).sum()))
 screen=read(B/'per_screen.csv')
 f={m:{r['id']:int(r['flag']) for r in screen if r['method']==m} for m in ['verified','old_filter']}
 diff=sum(v!=f['old_filter'][i] for i,v in f['verified'].items())
 print('verified vs filter masks and flags',same,diff)
 lines=['# Round 2 | Rice blast segmentation', '',
 f"**Selected pilot configuration — guard_control.** On 420 healthy-labelled photos, alerts fell from 136 to 123. On 474 blast-labelled photos, flags changed from 456 to {a['blast']}. The same 27 small matches survived on the legacy grid. At full resolution, all 20 earlier matches survived and three were gained. Unmatched components fell from 1,140 to {a['native_unmatched']}.", '',
 '[Audit](Audit/README.md) · [Full comparison](Benchmark/comparison.csv) · [Paired changes](Benchmark/paired_summary.csv) · [116 targets](Benchmark/116.jpg) · [Four largest reductions in component count](Benchmark/fragment_examples.jpg)', '',
 '## What changed','','Two additional training epochs used 259 photos per pass. The 95 reviewed examples contain 137 marked regions. They join 71 existing blast masks and 93 competing brown-spot photos. The 23 updated outlines replaced earlier labels. Three text approvals were confirmed. Two corrected clear patches remove overlap with new spots. No annotation under review was used. The 30 development photos selected epoch two at a fixed 0.90 cutoff. The original split and reserved test remained intact.','',
 'The updated network alone matched 26/116 on the original grid. It lost PS81 region 5. It also matched only 19/133 at 512. This fails the preservation requirement. The recommended two-model pipeline keeps the previous 512 geometry and uses the earlier 256 network for whole-image context. A photo passes the check if its 256 model peaks at 0.50 or higher on the legacy grid, or its 512 model reaches 0.99 on the output grid. Full resolution uses a one-pixel closing and removes isolated components under eight pixels. At 128, only low-confidence one-pixel components are removed by the size rule. The 128 photo screen uses the same projection and rules as the 128 segmentation comparison.','',
 f"The old-filter control isolates the filtering effect. The verified pipeline and the same filter without new weight verification differed on {same[0]} mask pixels at 128, {same[1]} at 512 and {diff} image alerts. The measured benefit of the combined system must not be attributed to fine-tuning alone.",'',
 'A further [paired substitution test](Benchmark/guard_control.csv) ran the guard rule with the earlier 512 serving both roles. It reproduced the same masks for all 48 cases on both grids and the same 452 blast flags, with 123 healthy flags instead of 125. This simpler control became the default after reviewing the results. It was an additional exploratory analysis outside the original candidate list. The stricter previous + filter option keeps the 27 small matches and cuts healthy flags to 64 but loses 70 blast flags. It is available with -Variant old_filter.','',
 '## Results on common inputs','',
 'Asterisk marks the selected configuration. All counts use unchanged photo IDs. IoU is pooled over 30 blast-labelled photos at 128. Smaller healthy and unmatched counts are better. The last two columns show unmatched components and those comprising one pixel at full resolution.','',
 '| Configuration | Small /116 | Small /133 at 512 | Healthy /420 | Blast /474 | IoU | Unmatched at 512 | Singletons |','|---|---:|---:|---:|---:|---:|---:|---:|']
 lines.append('| **Selected two-model guard** * | 27 | 23 | 123 | 452 | 30.79% | 136 | 0 |')
 for r in table:
  lines.append(f"| {names[r['model']]} | {r['small']} | {r['native_small']} | {r['healthy']} | {r['blast']} | {float(r['iou']):.2%} | {r['native_unmatched']} | {r['singletons']} |")
 lines+=['','The generic MobileNet Pyramid also targeted brown spot and is contextual only. [Earlier internal trials](History/trials.csv) and [other generic decoder results](History/generic_models.csv) use the historical metrics available. [Historical reproduction](History/README.md) documents coverage.','',
 '## Tradeoffs and evidence','',
 f"The selected system lost {group['Blast']['lost']} previously flagged blast-labelled photos and gained {group['Blast']['gained']}. It cleared {group['Healthy']['lost']} earlier healthy flags and introduced {group['Healthy']['gained']}. Some false alarms remain. Only 2 of 52 tiny references were matched on the original grid. Reducing fragmentation can also suppress real microscopic marks or join adjacent ones. No physical size is calibrated.",'',
 'The 116 small references come from 14 photographs. An IoU of at least 0.50 is needed after one-to-one matching. Resampling the references changes their count to 133 on the full grid. Compare only within a grid. Unmatched predictions include fragments of real marks as well as errors. The same-collection photo screen defines a flag as an eight-connected region of at least eight pixels on the 128 grid. It does not establish correct localization or clinical or field diagnostic performance. The comparison is exploratory because the same benchmark has been reused to choose among candidates. No independent test was opened.','',
 '## Reproduction','', '[Frozen comparison protocol](Calibration/Protocol.md) · [Training source](Training/continual.py) · [Checkpoint](Training/model.safetensors) · [Selected dependencies](selected.json) · [Region decisions](Benchmark/paired_regions.csv) · [Full scores](Benchmark/both_grids.csv)','',
 'Run the local command from the Leafy AI project folder with an input photo and a new output path. Choose 512 for a native segmentation map or 128 for the legacy alert grid. The runner loads all required weights. White pixels denote candidate symptom areas.','',
 '```powershell', '.\\Outputs\\10_Round2\\Code\\predict.ps1 -Image .\\leaf.jpg -Output .\\marks.png -Grid 512','```','',
 'The selected configuration uses the two earlier reviewed 512 and 256 checkpoints. Run -Variant guard to compare the three-model variant. The training checkpoint alone runs with -Variant update. Existing models are unchanged. Code/merge.py rebuilds the approval manifest from the frozen decisions and project files. Code/policy.py defines each option. Prediction maps are cached locally in Maps. Code/score.py and Code/compare.py use these to generate the same-grid scores. Code/control.py performs the two-model substitution check.']
 (R/'README.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
 links=re.findall(r'\]\(([^)]+)\)',(R/'README.md').read_text(encoding='utf8'))
 assert all((R/p).exists() for p in links)
 index=R.parent/'README.md';s=index.read_text(encoding='utf-8-sig')
 if '10_Round2/README.md' not in s:
  index.write_text(s.replace('[Latest human-reviewed runs]', '[Latest round 2 comparison](10_Round2/README.md) · [First reviewed runs]'),encoding='utf8')
if __name__=='__main__':report(sys.argv[1])
