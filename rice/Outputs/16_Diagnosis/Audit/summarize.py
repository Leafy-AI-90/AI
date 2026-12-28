"""Reconcile replayed native decisions, verify carried decisions, and distinguish flags from matches."""
from pathlib import Path
from collections import Counter
import csv
from PIL import Image,ImageOps
HERE=Path(__file__).resolve().parent
OUT=HERE.parents[1]
def read(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def save(name,rows):
    with (HERE/name).open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def run():
    rows=read(HERE/'decoder_replay.csv')
    assert len({r['id'] for r in rows})==len(rows)==894 and all(r['done']=='1' for r in rows)
    same=[r for r in rows if not int(r['redone'])]
    for r in same:
        p=OUT/'02_Sources/JournalData'/r['path']
        with Image.open(p) as im:
            im.draft('RGB',(480,480))
            a=im.convert('RGB')
        with Image.open(p) as im:b=ImageOps.exif_transpose(im).convert('RGB')
        assert a.size==b.size and a.tobytes()==b.tobytes(),r['id']
    print('Identical full RGB',len(same))
    diff=[r for r in rows if len(set(r[k] for k in ['a_screen','a_native','combined_screen','combined_native']))>1]
    save('decoder_changes.csv',diff)
    output=[]
    for lab in ('Blast','Healthy'):
        sub=[r for r in rows if r['label']==lab]
        for method in ('a','combined'):
            c=Counter(tuple(int(r[method+'_'+k]) for k in ('screen','native')) for r in sub)
            output.append(dict(model=method,label=lab,photos=len(sub),reduced=sum(int(r['reduced']) for r in sub),
                  rotated=sum(r['exif']!='1' for r in sub),screen=c[1,0]+c[1,1],native=c[0,1]+c[1,1],
                  lost=c[1,0],gained=c[0,1],same_yes=c[1,1],same_no=c[0,0]))
            print(output[-1])
    save('decoder_summary.csv',output)
    for r in diff:print(r['id'],r['label'],r['exif'],r['a_screen'],r['a_native'],r['combined_screen'],r['combined_native'])
    results=read(OUT/'15_Boundaries/Independent/Results/per_image.csv')
    scopes=[]
    for m in ('A_filtered','combined'):
        for grid in ('128','512'):
            sub=[r for r in results if r['model']==m and r['grid']==grid and r['label']=='Blast']
            assert len(sub)==30
            scope=dict(model=m,side=grid,photos=len(sub),photos_nonempty=sum(int(r['tp'])+int(r['fp'])>0 for r in sub),
                      photos_any_overlap=sum(int(r['tp'])>0 for r in sub),photos_any_match=sum(int(r['matched'])>0 for r in sub),
                      photos_any_small_match=sum(int(r['small'])>0 for r in sub),photos_with_small=sum(int(r['total_small'])>0 for r in sub),
                      photos_alert_at_128=sum(int(r['flag']) for r in results if r['model']==m and r['grid']=='128' and r['label']=='Blast'))
            print(scope)
            scopes.append(scope)
    save('scope.csv',scopes)
if __name__=='__main__':run()
