from check import *
rows=sorted((r for r in read('reviewed.csv') if not r['reason']),key=lambda q:float(q['ref_corr']),reverse=True)
print('missing',[(r['id'],r['ref_nearest']) for r in rows if not (j/r['ref_nearest']).is_file()])
pairs=[]
for r in rows:
 if (j/r['ref_nearest']).is_file():
  pairs.append(r)
  pairs.append(dict(id='prior '+r['ref_corr'],photo=(j/r['ref_nearest']).relative_to(out).as_posix()))
grid(pairs,'pairs',112,12,8)
