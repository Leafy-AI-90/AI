"""Recreate deterministic saved exposure views without invoking any optimizer or training code."""
from recovery import *
train=folder(17)/"Training"
sys.path.insert(0,str(train))
import train_head as t
t.torch.set_num_threads(int(sys.argv[1]) if len(sys.argv)>1 else 1)
expected=t.read(train/"logs/exposures.csv")
by_key={(row["id"],int(row["epoch"])):row for row in expected}
assert len(expected)==len(by_key)==5268
total=0
for j in t.fit:
    source=t.fetch(j)
    catalog=t.catalog(j,source)
    for epoch in range(1,13):
        _,_,record=t.make(j,source,epoch,catalog)
        row=by_key[record["id"],epoch]
        assert all(str(v)==row[k] for k,v in record.items()),(j,epoch,record["hash"],row["hash"])
        total+=1
    if total%1200==0:log(exposures=total)
assert total==5268
log(exposure_hashes_verified=total,source=sha(train/"logs/exposures.csv"))

