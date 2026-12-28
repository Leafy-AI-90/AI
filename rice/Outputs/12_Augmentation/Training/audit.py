"""Verify matched experimental training from saved identities, geometry, and weight digests."""
from pathlib import Path
import hashlib, json, csv, collections
here=Path(__file__).resolve().parent
outputs=here.parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return json.loads(p.read_text('utf-8-sig'))
def read(p):
    with p.open('r',encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def audit(tags):
    parent=sha(outputs/'09_Reviewed/Training/res512/model.safetensors')
    assert parent==sha(here/'A/model.safetensors')==load(here/'A/locked.json')['hash']
    fit=read(outputs/'04_Models/encoder/training.csv');partial=read(outputs/'10_Round2/approved.csv')
    assert len(fit)==164 and len(partial)==95
    ids={r['id'] for r in fit+partial}
    logs={};summary=[]
    for name in tags:
        out=here/name;data=load(out/'locked.json');config=load(out/'settings.json')
        assert config['initial_sha256']==parent and data['hash']==sha(out/'model.safetensors')
        assert config['approved_sha']==sha(outputs/'10_Round2/approved.csv')
        assert data['updates']==len(read(out/'steps.csv'))==33 and all(x>0 for x in data['encoder_stage_changes'])
        log=read(out/'exposures.csv')
        common=[r for r in log if r['kind']!='Healthy']
        assert collections.Counter(r['id'] for r in common)==collections.Counter(ids)
        assert all(int(r['after'])>0 and (r['kind']!='approved' or int(r['clear'])>0) for r in common)
        assert all(0<int(r['valid'])<=512**2 for r in log)
        logs[name]=common
        extra=[r for r in log if r['kind']=='Healthy']
        if name=='E':
            selected=read(out/'healthy.csv')
            assert len(extra)==len(selected)==config['healthy_used']
            assert {r['id'] for r in extra}=={r['id'] for r in selected}
            assert all(sha(outputs/r['photo'])==r['sha256'] for r in selected)
            assert all(int(r['before'])==int(r['after'])==0 for r in extra)
        else:assert len(extra)==0
        row=dict(model=name,base_ids=len(common),healthy=len(extra),updates=data['updates'],focused=sum(int(r['focus']) for r in common),
         fallback=sum(int(r['fallback']) for r in common),lost_all_foreground=sum(int(r['after'])==0 for r in common),
         min_mark=min(int(r['after']) for r in common),min_clear=min(int(r['clear']) for r in common if r['kind']=='approved'),
         hash=data['hash'],dev_iou=data['iou'],dev_brown=data['brown'],dev_recall=data['recall'])
        summary.append(row)
    def subset(arm,keys):return [tuple(r[k] for k in keys) for r in logs[arm]]
    if 'B' in logs:
        for arm in logs:assert subset('B',['step','id'])==subset(arm,['step','id'])
    if 'C' in logs:
        geom=['id','degrees','flip','zoom','cx','cy','after','clear','valid']
        assert subset('B',geom)==subset('C',geom)
        for arm in ['D','E']:
            if arm in logs:
                lighting=['id','gain','gamma','contrast','rgb']
                assert subset('C',lighting)==subset(arm,lighting)
    if 'E' in logs:assert logs['D']==logs['E']
    for r in summary:print(r['model'],r['base_ids'],r['healthy'],r['focused'],r['fallback'],r['lost_all_foreground'])
    if len(tags)==5:
        with open(here/'audit.csv','w',encoding='utf8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=summary[0].keys());w.writeheader();w.writerows(summary)
if __name__=='__main__':
    audit([name for name in ('B','C','D','E','legacy') if (here/name/'locked.json').exists()])
