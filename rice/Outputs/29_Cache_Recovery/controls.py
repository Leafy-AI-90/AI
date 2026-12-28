"""Restore the four unindexed control probabilities required by the round 11 loader."""
from recover_native import *
from common15 import res
from scipy.ndimage import label
def controls():
    torch.set_num_threads(1)
    for group in ("benchmark","screen"):
        for tag,prior in (("res512","A"),("res256","context")):
            path=base(10)/f"{tag}_{group}.npy"
            src=base(15)/f"{prior}_{group}.npy"
            target=meta(path.with_suffix(".json"))
            old=meta(src.with_suffix(".json"))
            assert sha(src)==old["map_sha"] and old["ids"]==target["ids"]
            lock=meta(folder(9)/"Training"/tag/"locked.json")
            assert old["hash"]==lock["hash"] and target["threshold"]==lock["threshold"]
            orig=np.load(src,mmap_mode="r")
            temp=stage/path.relative_to(out)
            temp.parent.mkdir(parents=True,exist_ok=True)
            if not path.exists():
                if group=="benchmark":
                    if not temp.exists():os.link(src,temp)
                else:
                    small=np.lib.format.open_memmap(temp,mode="w+",dtype="float32",shape=(len(orig),128,128))
                    for j in range(0,len(orig),8):
                        small[j:j+8]=res(torch.tensor(orig[j:j+8])[:,None],128)
                    small.flush()
                    del small
            result=np.load(path if path.exists() else temp,mmap_mode="r")
            assert len(result)==len(target["ids"]) and result.dtype==np.float32
            if group=="benchmark":
                for n in [128,512]:
                    with np.load(folder(9)/f"Benchmark/{tag}_{n}.npz") as z:
                        assert list(z["ids"])==target["ids"]
                        assert np.array_equal(res(torch.tensor(result)[:,None],n)>=target["threshold"],z["pred"])
            else:
                rows=s.read(folder(9)/f"Benchmark/{tag}_screen.csv")
                assert [r["id"] for r in rows]==target["ids"]
                for row,y in zip(rows,result):
                    binary=y>=target["threshold"]
                    labels,_=label(binary,np.ones((3,3)))
                    largest=np.bincount(labels.ravel())[1:].max(initial=0)
                    assert (int(row["area"]),int(row["largest"]),int(row["flag"]))==(binary.sum(),largest,int(largest>=8)),row
            if not path.exists():log(**publish(temp,path))
            log(control=tag,group=group,checked=len(result),sha256=sha(path))
if __name__=="__main__":controls()

