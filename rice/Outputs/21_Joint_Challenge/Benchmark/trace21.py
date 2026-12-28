"""Diagnostic only. Report first stops of the frozen proposal rules."""
from score21 import *
from scipy import ndimage as nd
import inspect
def peaks(t,im,a,c,q):
    source,lineno=inspect.getsourcelines(t.proposals)
    gates={'if min(i,j':'border','if coarse':'coarse contrast/shape','if (forbidden':'touching','if fine':'fine contrast/shape','if not (.50':'strength/shape','if context':'context','if stability':'stability','yield stability':'accepted'}
    state={}
    def tr(f,event,arg):
        if f.f_code is not t.proposals.__code__:return
        if event=='line':
            line=source[f.f_lineno-lineno].strip()
            for pre,gate in gates.items():
                if line.startswith(pre):
                    v=f.f_locals
                    state[v['i'],v['j']]=gate
        return tr
    try:
        sys.settrace(tr);p=list(t.proposals(im,a,c,q))
    finally:sys.settrace(None)
    assert len(p)==sum(v=='accepted' for v in state.values())
    return state
def zoom_reason(im,z,joint,i,k,n,lab,pr,ff,a,b,c,m):
    if (joint[k]).all():return 'in joint'
    if not ff.high_detail(im):return 'source size'
    if k.sum()<(8 if n==512 else 1):return 'area'
    base=ff.candidate.filtered(a,c,im,n)[0]
    sep=ff.variants(im,a,c,b,m,side=n,zoom=z)['separate']
    if (nd.binary_dilation(base|sep,conn)&k).any():return 'near existing mask'
    for box,mask,v in pr.proposals(im,z,base|sep,a,c,m):
        if not (k[box]&mask).any():continue
        if v['compact']<.3 or v['peak']<.95 or v['lum']<18:return 'compactness/peak/brightness'
        if v['contrast']<15:return 'red contrast'
        if max(v['prior'],v['context'])<.08:return 'global support'
        if v['shade']<8 and v['warm']<.45:return 'shade/warmth'
        assert pr.quality(v,'detail') is not None
        rank=sorted(pr.additions(im,a,c,m,z,base|sep,'detail')+pr.additions(im,a,c,m,z,base|sep,'learned')[:1],key=lambda x:-x[0])
        full=pr.attach(sep,rank,4 if n==128 else 3)
        assert np.array_equal(full,joint)
        taken=pr.attach(sep,rank,len(rank))
        return 'component budget' if taken[k].all() else 'higher-ranked neighbor'
    return 'insufficient native support or ring'
def run():
    t=code('Tiny',jsonfile(dest/'tiny_lock.json')['digest'])
    f,_=s.runner()
    import proposals as pr
    ids,load,_,aa,cc,bb,mm=source('benchmark')
    path=s.old/'Augmentation/Maps/zoom_benchmark.npy';meta=jsonfile(path.with_suffix('.json'))
    assert ids==meta['ids'] and sha(path)==meta['map_sha']
    zoom=np.load(path,mmap_mode='r')
    d=s.ds();rr=[r for r in d.rows if r['role'] in ('primary','challenge','external')]
    masks={n:load_mask(primary,n)[1] for n in (128,512)}
    votes={r['id']:r for r in read(dest/'tiny_votes.csv')}
    proposals=[];targets=[];frames=[]
    for j,r in enumerate(rr):
        uid=ids[j];assert r['id']==uid
        v=votes[uid]
        active=v['eligible']=='1'
        im=load(j);a,c,b,m,z=aa[j],cc[j],bb[j],mm[j],zoom[j]
        state=peaks(t,im,a,c,masks[512][j]) if active else {}
        for (i,k),reason in state.items():
            proposals.append(dict(id=uid,label=r['label'],row=i,col=k,peak=a[i,k],stop=reason))
        if r['label']!='Blast':continue
        for n in masks:
            q=masks[n][j]
            y=np.asarray(d.pair(r)[1].resize((n,n),Image.Resampling.NEAREST))>127
            ys,_=label(y,conn)
            raw=pr.projected(z,n)>=.90
            zs,_=label(raw,conn)
            zz={p['ref_id']:p['prediction'] for p in component_rows(y,raw,q,n) if p['ref_tiny']}
            old={p['ref_id'] for p in component_rows(y,q,q,n) if p['ref_tiny']}
            count=0
            for i,area in enumerate(np.bincount(ys.ravel())[1:],1):
                if area>4*(n//128)**2:continue
                count+=1
                stop='not a strict raw hit'
                if i in zz:stop='retained' if i in old else zoom_reason(im,z,q,i,zs==zz[i],n,ys,pr,f,a,b,c,m)
                pe='';near=''
                if n==512:
                    local=nd.maximum_filter(ys==i,7)
                    pe=float(a[local].max())
                    neighbor=[(a[h],reason) for h,reason in state.items() if local[h]]
                    if i in old:near='already matched'
                    elif not active:near=v['reason']
                    elif neighbor:near=max(neighbor)[1]
                    elif pe<.5:near='no peak above floor nearby'
                    elif (local&(a>=.5)&(a==nd.maximum_filter(a,7))).any():near='excluded or outside top 64'
                    else:near='no local maximum nearby'
                targets.append(dict(grid=n,id=uid,source=r['source'],region=i,area=area,joint=int(i in old),zoom=int(i in zz),zoom_stop=stop,nearby_a_max=pe,tiny_nearby=near))
            frames.append(dict(grid=n,id=uid,source=r['source'],tiny=count,joint=len(old),zoom=len(zz),zoom_only=len(zz.keys()-old),joint_only=len(old-zz.keys()),tiny_eligible=int(active)))
    for n in (128,512):
        t=[r for r in targets if r['grid']==n]
        print(n,len(t),sum(r['joint'] for r in t),sum(r['zoom'] for r in t),Counter(r['zoom_stop'] for r in t))
        print([f"{r['id']} #{r['region']} {r['zoom_stop']} {r['tiny_nearby']}" for r in t if r['zoom'] and not r['joint']])
        if n==512:print(Counter(r['tiny_nearby'] for r in t))
    print('Centers',Counter(r['stop'] for r in proposals))
    for name,table in [('proposal_trace',proposals),('tiny_trace',targets),('concentration',frames)]:
        savecsv(dest/(name+'.csv'),table)
if __name__=='__main__':run()
