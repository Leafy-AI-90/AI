from check import *
old=out/'12_Augmentation/Healthy'
prior=read(old/'train.csv');rows=read('pool.csv')
review={'seed head':[231,234,236],'visible damage or flecks':[210,223,224,237,241,404,474,544,561,806,72,75,88,92,152,829], 'shadow exposure or blur':[214,393,541,593,703,786,811,818,14,25,28], 'hand or distraction':[282,434,472,590]}
hold={x:k for k,arr in review.items()for x in arr}
for r in rows:r['decision']=hold.get(int(r['id'][-4:]),'include')
write('decisions.csv',rows)
new=[r for r in rows if r['decision']=='include']
assert len(set(r['sha256']for r in prior+new))==len(prior+new)
assert len(set(r['group']for r in read(old/'cluster.csv') if r['id'] in {i['id']for i in prior+new}))==len(prior+new)
ref=set(np.load(old/'ref.npz')['sha'])|{r['sha256'] for r in read(old/'validation_all_unique.csv')}
assert all(r['sha256']==sha((out/r['photo']).read_bytes()) and r['sha256'] not in ref for r in new)
assert max(float(r['ref_corr'])for r in new)<.90
assert not Path('train.csv').exists()
write('train.csv',[{k:r[k] for k in prior[0]} for r in new])
print(len(new),sha(Path('train.csv').read_bytes()),max(float(r['ref_corr'])for r in new),max(float(r['max_corr'])for r in new))
grid(new,'selected',165,8,7)
