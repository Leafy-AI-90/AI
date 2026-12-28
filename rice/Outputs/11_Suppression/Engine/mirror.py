"""Horizontal consistency tests. flip is the res512 flip-back at legacy 128."""
from glare import np,policy,binary_dilation,rgb_decisions,Image,vetoes as brightness
policies=['mirror_alone','mirror_double','mirror_rim','mirror_merge']
def vetoes(o,c,im,flip):
    p=policy.project(o,128);q=policy.project(c,128)
    active=policy.masks(p,p,q,128,['guard'])['guard']
    if not active.any():return dict.fromkeys(policies,False)
    hood=binary_dilation(active,np.ones((3,3)),iterations=2)
    assert flip.shape==(128,128)
    missing=flip[hood].max()<.5
    unsupported=missing and q[hood].max()<.5
    rim=rgb_decisions(o,c,im)['rim'] and flip[hood].max()<.90
    primary=brightness(o,c,im)['bright_union']
    return dict(mirror_alone=missing,mirror_double=unsupported,mirror_rim=rim,mirror_merge=primary or unsupported or rim)
if __name__=='__main__':
    import json
    from generate import get,photos,here,write
    output=[]
    for group in ['dev','benchmark','screen']:
        ids,a,b=get(group)
        p=here.parent/'Benchmark'/'Flip'/f'flip_{group}.npy'
        assert json.loads(p.with_suffix('.json').read_text())['ids']==ids
        flip=np.load(p,mmap_mode='r')
        for j,(uid,im) in enumerate(photos(group)):
            assert ids[j]==uid
            v=vetoes(a[j],b[j],im,flip[j])
            output.append(dict(group=group,id=uid,**{k:int(x) for k,x in v.items()}))
    write(here/'mirror_vetoes.csv',output)

