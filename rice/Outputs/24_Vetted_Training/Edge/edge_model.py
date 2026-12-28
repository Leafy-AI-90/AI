"""Optional research verifier. Never touches a photo unless every trigger passes the margin tests."""
from margin24 import *
from safetensors.torch import load_file

def vector(rgb,m):
    q=cues(rgb,m)
    return q,np.array(list(q.values()),dtype=np.float32)
def margin(q):
    # A continuing light background and green tissue on the opposite side.
    return (q['neutral']>=.06 and q['nw']>=.28 and q['outer']>=.27 and q['green']>=.10
        and q['separation']>=.70 and q['brown']<.20 and q['warm']<21 and q['peak']<24)
def load_model():
    d=json.loads((EDGE/'locked.json').read_text())
    for name in ('model.safetensors','margin24.py','edge_model.py','../Training/verifier.py'):
        if sha(EDGE/name)!=d['sha256'][name]: raise ValueError(name+' digest mismatch')
    return load_file(str(EDGE/'model.safetensors')),d['threshold']
def assess_margin(im,a,c,mask128,params):
    w,t=params
    rgb=rgb256(im)
    q,x=zip(*(vector(rgb,expand(m)) for m in proposals(mask128)))
    vals=scores(w,torch.from_numpy(np.stack(x))).tolist()
    if not np.isfinite(vals).all() or not np.isfinite(a).all() or not np.isfinite(c).all():return 'invalid',vals
    if (a>=.90).sum()>2048:return 'large_support',vals
    if c.max()>=.97:return 'strong_context',vals
    if not all(margin(v) for v in q):return 'protected',vals
    if max(vals)>=t:return 'retained',vals
    return 'veto',vals
