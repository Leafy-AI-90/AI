"""Three fixed aligned inference views. No labels, fitting or output calibration."""
from pathlib import Path
import sys,time
dest=Path(__file__).resolve().parent
outdir=dest/'Maps'
sys.path.insert(0,str(dest.parents[1]/'15_Boundaries/Benchmark'))
from common15 import lock,mapfile,torch,examples,readmodel,inp,forward,sha,np,jsonfile,writejson
torch.set_num_threads(6)
@torch.inference_mode()
def run():
    outdir.mkdir(exist_ok=True)
    weights,hsh=lock('A')
    enc,head=readmodel(weights)
    for group in ['benchmark','screen']:
        start=time.monotonic()
        rows,photo=examples(group)
        ids=[r['id'] for r in rows]
        first=mapfile('A',group)
        meta=jsonfile(first.with_suffix('.json'))
        assert meta['hash']==hsh and meta['ids']==ids and meta['map_sha']==sha(first)
        teacher=np.load(first,mmap_mode='r')
        paths={name:outdir/f'{name}_{group}.npy' for name in ['flip','rot90','mean']}
        assert all(not p.exists() for p in paths.values())
        mats={k:np.lib.format.open_memmap(path.with_suffix('.tmp'),mode='w+',dtype='float32',shape=teacher.shape) for k,path in paths.items()}
        diff=0;rechecked=0
        step=4 if group=='benchmark' else 8
        for j in range(0,len(ids),step):
            x=torch.stack([inp(photo(r),512) for r in rows[j:j+step]])
            a=teacher[j:j+step]
            if group=='benchmark' or j in [0,400,888]:
                q=forward(enc,head,x)[:,0].numpy()
                delta=float(np.abs(q-a).max());diff=max(diff,delta)
                assert delta<1e-5 and np.array_equal(a>=.90,q>=.90),(group,j,delta)
                rechecked+=len(a)
            f=forward(enc,head,x.flip(-1))[:,0].flip(-1).numpy()
            rot=forward(enc,head,x.rot90(1,(-2,-1)))[:,0].rot90(-1,(-2,-1)).numpy()
            mats['flip'][j:j+step]=f
            mats['rot90'][j:j+step]=rot
            mats['mean'][j:j+step]=(a+f+rot)/np.float32(3)
            if j%80==0:
                print(group,j,round(time.monotonic()-start,1),flush=True)
                writejson(dest/'progress.json',dict(group=group,count=j+len(a),elapsed=round(time.monotonic()-start,1)))
        for k in paths:mats[k].flush()
        del mats
        for k,path in paths.items():
            path.with_suffix('.tmp').replace(path)
            writejson(path.with_suffix('.json'),dict(ids=ids,hash=hsh,map_sha=sha(path),original_sha=meta['map_sha'],transform=k))
        info=dict(seconds=round(time.monotonic()-start,2),original_recomputed=rechecked,max_absolute_difference=diff,total=len(rows),threads=torch.get_num_threads())
        writejson(dest/f'{group}_ready.json',info)
        print(group,info,flush=True)
if __name__=='__main__':run()
