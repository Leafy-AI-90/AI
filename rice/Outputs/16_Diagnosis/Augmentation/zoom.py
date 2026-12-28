"""Additional resolution diagnostic with a single frozen network and fixed tiling."""
from views import *
from common15 import savecsv
torch.set_num_threads(4)
@torch.inference_mode()
def run():
    tic=time.monotonic();weights,hsh=lock('A')
    enc,h=readmodel(weights)
    rows,photo=examples('benchmark')
    ids=[r['id'] for r in rows]
    first=mapfile('A','benchmark')
    meta=jsonfile(first.with_suffix('.json'))
    assert meta['hash']==hsh and meta['ids']==ids
    path=outdir/'zoom_benchmark.npy'
    assert not path.exists()
    scores=np.zeros((len(rows),512,512),np.float32)
    ramp=np.sin(np.pi*(np.arange(256)+.5)/512)**2
    w=[np.r_[np.ones(256),1-ramp],np.r_[ramp,1-ramp],np.r_[ramp,np.ones(256)]]
    windows=[(slice(i*256,i*256+512),slice(j*256,j*256+512),np.outer(w[i],w[j])) for i in range(3) for j in range(3)]
    norm=np.zeros((1024,1024))
    for y,x,wt in windows:norm[y,x]+=wt
    assert np.max(abs(norm-1))<1e-12
    log=[]
    for k,r in enumerate(rows):
        im=photo(r);u=inp(im,1024)
        tiles=torch.stack([u[:,y,x] for y,x,_ in windows])
        pred=torch.cat([forward(enc,h,v)[:,0] for v in tiles.split(3)]).numpy()
        stitched=np.zeros_like(norm)
        for (y,x,wt),p in zip(windows,pred):stitched[y,x]+=wt*p
        scores[k]=stitched.reshape(512,2,512,2).mean((1,3))
        log.append(dict(id=r['id'],width=im.width,height=im.height,source_px_per_zoom_px_x=im.width/1024,source_px_per_zoom_px_y=im.height/1024,upsampled_axes=int(im.width<1024)+int(im.height<1024)))
        if (k+1)%8==0:print('Zoom',k+1,time.monotonic()-tic,flush=True)
    savecsv(dest/'zoom_dimensions.csv',log)
    np.save(path,scores)
    writejson(path.with_suffix('.json'),dict(ids=ids,hash=hsh,map_sha=sha(path),original_sha=meta['map_sha'],transform='zoom'))
    stats=dict(seconds=round(time.monotonic()-tic,2),tiles_per_photo=9,overlap=256,threads=torch.get_num_threads(),upsampled_axes={str(i):sum(r['upsampled_axes']==i for r in log) for i in [0,1,2]})
    writejson(dest/'zoom_ready.json',stats)
    print(stats,flush=True)
if __name__=='__main__':run()
