"""Replay cached RGB checks and generate rounds 15 and 17 in their original batches."""
from recovery import *
sys.path.insert(0,str(folder(17)/"Benchmark"))
import score17 as s
from score17 import np,torch

def base(i):
    return folder(i)/("Augmentation" if i==16 else "")/"Maps"

class Bank:
    def __init__(self,i,group,tags,ids):
        self.where=base(i)
        self.temp=stage/self.where.relative_to(out)
        self.temp.mkdir(exist_ok=True,parents=True)
        self.arrays={}
        self.refs={}
        for tag,(side,h) in tags.items():
            name=f"{tag}_{group}.npy"
            path=self.where/name
            info=meta(path.with_suffix(".json"))
            assert info["ids"]==ids and info["hash"]==h
            self.refs[tag]=(path,info["map_sha"])
            if path.exists():
                assert sha(path)==info["map_sha"]
                continue
            self.arrays[tag]=np.lib.format.open_memmap(self.temp/name,mode="w+",dtype="float32",shape=(len(ids),side,side))
    def commit(self):
        for tag,arr in self.arrays.items():
            assert all(np.isfinite(v).all() and v.min()>=0 and v.max()<=1 for v in arr)
            arr.flush()
            path,expected=self.refs[tag]
            log(**publish(self.temp/path.name,path,expected))
        self.arrays.clear()

@torch.inference_mode()
def main():
    torch.set_num_threads(3)
    proc=s.prepare()
    tags={k:(256 if k=="context" else 512,h) for k,h in s.hsh().items()}
    start=time.monotonic()
    for group in ["benchmark","screen"]:
        rows,loadim=s.e.examples(group)
        ids=[r["id"] for r in rows]
        done=Bank(15,group,tags,ids)
        step=4 if group=="benchmark" else 8
        if done.arrays:
            for j in range(0,len(rows),step):
                imgs=[loadim(r) for r in rows[j:j+step]]
                for k,p in zip(tags,proc(imgs)):
                    if k in done.arrays:done.arrays[k][j:j+step]=p
                if j%80==0:log(round=15,group=group,count=j+len(imgs),seconds=round(time.monotonic()-start,1))
            done.commit()
    rows,loader=s.data("screen")
    ids=[r["id"] for r in rows]
    checks=folder(17)/"Benchmark/input_check.csv"
    assert sha(checks)==meta(base(17)/"verified.json")["inputs"]
    rgb=[r for r in s.read(checks) if r["group"]=="screen"]
    assert [r["id"] for r in rgb]==ids
    bank=Bank(17,"screen",tags,ids)
    if not bank.arrays:return
    old={k:np.load(base(15)/f"{k}_screen.npy",mmap_mode="r") for k in tags}
    jobs=[];imgs=[];count=0
    for i,row in enumerate(rows):
        im=loader(row)
        assert s.digest(im)==rgb[i]["full_rgb_sha"]
        if int(rgb[i]["previous_equal"]):
            assert loadim(row).tobytes()==im.tobytes()
            for k,arr in bank.arrays.items():arr[i]=old[k][i]
        else:
            jobs.append(i);imgs.append(im);count+=1
        if len(imgs)==8 or (imgs and i==len(rows)-1):
            for k,p in zip(tags,proc(imgs)):
                if k in bank.arrays:bank.arrays[k][jobs]=p
            jobs.clear();imgs.clear()
        if i%80==0:log(round=17,group="screen",count=i+1,seconds=round(time.monotonic()-start,1))
    assert count==700
    bank.commit()
if __name__=="__main__":main()

