"""Warm CPU timing on a fixed reference image. No threshold selection."""
from live import *
import time
@torch.inference_mode()
def run():
    torch.set_num_threads(4)
    im=read_image(root.parent/'11_Suppression/Engine/checks/original.jpg','native')
    enc,h=load_arm('A')
    ce,ch,_,_=model('res256')
    def once():
        t=time.perf_counter()
        a=forward(enc,h,inp(im,512)[None])[0,0].numpy()
        c=forward(ce,ch,inp(im,256)[None])[0,0].numpy()
        u=time.perf_counter()
        mask=filtered(a,c,im,512)[0];alarm=alert(filtered(a,c,im,128)[0])
        v=time.perf_counter()
        return ((u-t)*1000,(v-u)*1000,(v-t)*1000)
    for _ in range(2):once()
    runs=np.array([once() for _ in range(10)])
    values=dict(method='A_filtered',threads=4,image='BLAST2_001.jpg',warmups=2,repeats=10,includes='resize, both network calls, mask at 512, alert at 128',excludes='disk IO, image decoding, model loading, interpreter startup',median_network_ms=float(np.median(runs[:,0])),median_filter_ms=float(np.median(runs[:,1])),median_total_ms=float(np.median(runs[:,2])),p95_total_ms=float(np.percentile(runs[:,2],95)))
    print(values)
    (here/'checks'/'latency.json').write_text(json.dumps(values,indent=2))
if __name__=='__main__':run()

