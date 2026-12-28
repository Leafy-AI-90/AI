"""Self-contained training integrity and inference checks. No benchmark reads."""
from live import *
import ast,csv,collections,time
from PIL import ImageOps
from verification import extra_components
from scipy.ndimage import binary_dilation
out=here/'checks'
out.mkdir(exist_ok=True)
proj=root.parent
def read(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def save(tag,r):
    (out/(tag+'.json')).write_text(json.dumps(r,indent=2))
    print(tag,json.dumps(r),flush=True)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def synthetic():
    result=[]
    im=Image.new('RGB',(512,512),(133,90,57))
    for grid in [128,512]:
        old=np.zeros((512,512),np.float32)
        old[80:96,80:96]=.995
        old[160:168,160:168]=.75
        student=old.copy();student[160:168,160:168]=.96
        context=np.full((256,256),.7,np.float32)
        a=verification(student,old,context,im,grid)
        assert int(a['dual'].sum())==20*(grid//128)**2
        assert int(a['suppress'].sum())==16*(grid//128)**2
        b=verification(np.zeros_like(student),old,context,im,grid)
        assert not b['dual'].any() and not b['suppress'].any() and b['recover'].any()
        c=verification(student,np.zeros_like(old),context,im,grid)
        assert not c['dual'].any() and not c['recover'].any()
        context[:]=.95
        d=verification(np.zeros_like(student),old,context,im,grid)
        assert d['dual'].any()
        base=a['suppress']
        near=binary_dilation(base,np.ones((3,3)),iterations=grid//128)&~base
        assert not extra_components(base,near,np.ones_like(base),grid).any()
        assert not extra_components(base,a['filtered'],np.zeros_like(base),grid).any()
        result.append(dict(grid=grid,base=int(base.sum()),recovered=int(a['dual'].sum()-base.sum()),weak_veto=True,strong_context_preserved=True,adjacent_refused=True,low_support_refused=True,no_alert_creation=True))
    save('synthetic',result)
def check(arm,live=True):
    primary=not arm.endswith('plus')
    treatment=arm.startswith('FT')
    folder=here if arm=='FT' else here/arm
    parent='A' if primary else arm[:-4]
    frames=here if primary else folder
    n=3 if primary else 1
    expected=445 if primary else 477
    lock=json.loads((folder/'locked.json').read_text())
    rows=read(frames/'logs/train.csv')
    healthy=read(frames/'logs/healthy.csv')
    assert len(rows)==expected==len({r['sha'] for r in rows})==len({r['id'] for r in rows})
    pics={r['id'] for r in rows};ids={r['id'] for r in healthy}
    assert ids=={r['id'] for r in rows if r['kind']=='Healthy'}
    x=read(folder/'logs/exposures.csv')
    assert len(x)==n*expected==lock['total_exposures']
    for ep in range(1,n+1):
        exp=[r for r in x if int(r['epoch'])==ep]
        assert len(exp)==expected and {r['id'] for r in exp}==pics
        assert len({r['step'] for r in exp})==33
    healthy_rows=[r for r in x if r['id'] in ids]
    assert len(healthy_rows)==n*len(ids)
    for r in healthy_rows:
        assert 434<=int(r['span'])<=512
        assert all(0<=int(r[k])<=512-int(r['span']) for k in ['left','top'])
        assert .87<=float(r['gain'])<=1.13 and .88<=float(r['gamma'])<=1.12
        assert all(.945<=float(v)<=1.055 for v in ast.literal_eval(r['rgb']))
    if not treatment:assert (folder/'logs/exposures.csv').read_bytes()==((here if primary else here/'FTplus')/'logs/exposures.csv').read_bytes()
    summary=read(folder/'logs/history.csv')
    assert n==len(summary)
    for r in summary:
        p=folder/'epochs'/f"epoch_{int(r['epoch']):02d}.safetensors"
        assert sha(p)==r['hash']
    assert max(summary,key=lambda m:float(m['score']))['hash']==lock['hash']==sha(folder/'model.safetensors')
    base_dir=(proj/'12_Augmentation/Training/A' if primary else here if parent=='FT' else here/parent)
    assert lock['initial']==sha(base_dir/'model.safetensors')
    e,h=load_arm(arm)
    e0,h0=load_arm(parent)
    delta=[[],[],[],[],[]]
    for key,p in e.state_dict().items():
        d=(p-e0.state_dict()[key]).abs().max().item()
        delta[int(key.split('.')[2])].append(d)
    for key,p in h.state_dict().items():delta[4].append((p-h0.state_dict()[key]).abs().max().item())
    assert [max(r) for r in delta]==lock['encoder_stage_changes']+[lock['head_change']]
    assert all((max(u)>0)==treatment for u in delta[:4]) and max(delta[4])>0
    rec=dict(arm=arm,chosen_epoch=lock['epoch'],all_snapshot_hashes=True,ordered_treatment_pair_equal=True if not treatment else 'checked by corresponding control',stage_max_abs_delta=[max(r) for r in delta],stage_tensors_changed=[sum(d>0 for d in r) for r in delta],stage_tensors_total=[len(r) for r in delta],healthy_originals_by_pool=dict(collections.Counter(r['pool'] for r in healthy)),exposures=len(x),healthy_exposures=len(healthy_rows),unique_healthy_views=len({r['pixel_hash'] for r in healthy_rows}),blur=sum(int(r['blur']) for r in healthy_rows))
    if live:
        tests=[]
        for p in [read(proj/'10_Round2/approved.csv')[0],healthy[-1]]:
            im=read_image(proj/p['photo'],'native')
            t=time.time()
            m,a=predict(im,arm,'dual',512)
            t2=time.time()
            q,b=predict(im,arm,'dual',128)
            assert a['alert']==b['alert']==bool(alert(q))
            assert m.shape==(512,512) and q.shape==(128,128)
            t3=time.time()
            original,c=predict(im,'A','filtered',512)
            t4=time.time()
            assert not a['alert'] or c['alert']
            assert not m.any() or not (original&~m).any()
            assert not (policy.regions(m)[1][1:]==1).any()
            tests.append(dict(id=p['id'],dual512=a,dual128=b,incumbent=c,dual512_seconds=t2-t,incumbent512_seconds=t4-t3))
        rec['examples']=tests
    save(arm,rec)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('arms',nargs='+',choices=arms[1:]+['synthetic'])
    p.add_argument('--skip-images',action='store_true')
    args=p.parse_args()
    for arm in args.arms:
        if arm=='synthetic':synthetic()
        else:check(arm,not args.skip_images)

