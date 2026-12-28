from check import *
selected=read('validation_candidate.csv');rs=read('validation_all_unique.csv')
assert len(selected)==23 and len(rs)==86
hashes,ids,v=ref();hashes.update(r['sha256']for r in read('cluster.csv'))
assert all(r['sha256']==sha((out/r['photo']).read_bytes()) and r['sha256'] not in hashes for r in rs)
print([(r['id'],r['ref_nearest'],r['ref_corr'])for r in rs if int(r['prior_match'])])
print('max prior',max(float(r['ref_corr'])for r in rs if int(r['chosen'])))
print('chosen dimensions',collections.Counter((r['width'],r['height'])for r in rs if int(r['chosen'])))
print('repeated',[(r['id'],q['id'])for r in read('zenodo_archive.csv')if int(r['repeat']) for q in rs if q['sha256']==r['sha256']])
assert all(r['sha256']==next(q['sha256'] for q in rs if int(q['chosen']) and q['id']==r['id'])for r in selected)
assert len(set(r['sha256'] for r in selected))==23
write('validation.csv',selected)
print('val',sha(Path('validation.csv').read_bytes()))
