from assemble import *
import csv
held={r['original'] for r in csv.DictReader(open('../phase2/annotations/holds.csv',encoding='utf-8-sig'))}
old={r['id']:r for f in Path('../phase2/annotations').glob('[A-F].json') for r in read(f)}
meta={p['id']:p for p in read('../phase2/review/drafts.json')['photos']}
locked={p['id']:p['leaves'] for p in read('data/review.json')['photos']}
def audit(paths):
    errors=[];n=0
    for file in paths:
        for p in read(file):
            if not p:continue
            k=p['id'];m=meta[k]
            m.update(locked=locked[k],leaves=p['leaves'])
            try:check_one(m,p['leaves'])
            except Exception as e:errors.append(str(e))
            for j,l in enumerate(p['leaves'],1):
                n+=1
                for i,a in enumerate(old[k]['leaves'],1):
                    ref=k+'_'+str(i)
                    if ref not in held:continue
                    try:
                        u,b=check(l,m['w'],m['h']);v,c=check(a,m['w'],m['h'])
                        if (b&c).any() or not u.disjoint(v):errors.append((k,j,ref,int((b&c).sum()),round(float((b&c).sum()/(b|c).sum()),3)))
                    except Exception as e:errors.append(str(e))
    print('Checked',n,'original new proposals including any held for review.',errors)
if __name__=='__main__':audit([Path('annotations')/(team+'.json') for team in 'ABC'])
