"""Read-only independent replay. Run from Outputs/15_Boundaries with the project interpreter."""
from pathlib import Path
import sys,io,hashlib,itertools,math
from collections import Counter
import numpy as np
from PIL import Image
from scipy.ndimage import label, minimum_filter, maximum_filter, binary_fill_holes
from scipy.optimize import linear_sum_assignment
sys.path.insert(0,'../14_Encoder/Audit')
from recheck import read,sha,metadata,tensors,source,masks,screen,external

B=Path('Benchmark')
T=Path('Training')
A=Path('../12_Augmentation/Training/A')
R=Path('Refinement')
C=Path('../13_Hard_Negatives/Training/cache')
N=np.ones((3,3),bool)
def components(x):
    ids,n=label(x,N)
    return ids,np.bincount(ids.ravel(),minlength=n+1)[1:]
def verify(row,values):
    for k,v in values.items():
        assert abs(float(row[k])-float(v))<1e-10,(row.get('model'),k,row[k],v)

def training():
    import recheck as previous
    previous.H=Path('../14_Encoder/Healthy')
    previous.T=Path('../14_Encoder/Training')
    expected=previous.inputs()
    roster=read(T/'logs/train.csv')
    assert [(r['id'],r['sha']) for r in roster]==expected
    assert roster==read(previous.T/'FTplus/logs/train.csv') and roster[:391]==read(C/'train.csv')
    conf=metadata(T/'settings.json')
    assert sha(T/'logs/train.csv')==conf['train_manifest']
    assert sha(A/'model.safetensors')==conf['initial']
    views=read(T/'logs/exposures.csv')
    mining=read(T/'logs/mining.csv')
    assert len(views)==2862 and len(mining)==1308
    healthy={r['id'] for r in roster if r['kind']=='Healthy'}
    assert len(healthy)==218
    assert all(int(r['top_pixels'])==2621 and math.isfinite(float(r['hard_bce'])) for r in mining)
    assert [(r['epoch'],r['step'],r['id']) for r in views if r['id'] in healthy]==[(r['epoch'],r['step'],r['id']) for r in mining]
    labels=np.load(C/'targets.npy',mmap_mode='r')
    clear=np.load(C/'clear.npy',mmap_mode='r')
    sup={r['id']:r for r in read(T/'logs/supervision.csv')}
    assert len(sup)==166
    for i,r in enumerate(roster[:259]):
        y=labels[i].astype(bool)
        assert not (y&clear[i]).any()
        verify(r,dict(mark_pixels=y.sum(),clear_pixels=clear[i].sum()))
        if r['kind']=='Brownspot':continue
        _,sizes=components(y)
        if r['kind']=='Blast':
            inner=y&~minimum_filter(y,size=5,mode='constant')
            outer=~y&maximum_filter(y,size=5,mode='constant')
            thin=y&~maximum_filter(minimum_filter(y,size=3,mode='constant'),size=3,mode='constant')
            bands=[inner.sum(),outer.sum(),thin.sum()]
        else:bands=[0]*3
        verify(sup[r['id']],dict(count=len(sizes),small=(sizes<512).sum(),tiny=(sizes<=64).sum(),
                inside=bands[0],outside=bands[1],thin=bands[2],foreground=y.sum()))
    start=metadata(T/'logs/initial.json')
    history=read(T/'logs/history.csv')
    assert len(history)==6
    initial=prev=tensors(A/'model.safetensors')
    for ep,r in enumerate(history,1):
        epoch=[q for q in views if int(q['epoch'])==ep]
        assert len(epoch)==477 and {u['id'] for u in epoch}=={u['id'] for u in roster}
        assert {int(u['step']) for u in epoch}==set(range(33*ep-32,33*ep+1))
        file=T/f'epochs/epoch_{ep:02}.safetensors'
        assert sha(file)==r['hash']
        state=tensors(file)
        assert all(np.array_equal(state[k],initial[k]) for k in initial if k.startswith('encoder.'))
        assert all(not np.array_equal(state[k],prev[k]) for k in initial if k.startswith('head.'))
        prev=state
        score=.5*float(r['boundary_f1'])+.3*float(r['iou'])+.2*int(r['small'])/22-.25*float(r['brown'])-.15*int(r['lost_small'])/start['small']-.2*int(r['lost_alerts'])/start['alerts']-.001*int(r['split_excess'])
        verify(r,dict(score=score,epoch=ep,total_small=22))
    chosen=max(history,key=lambda r:float(r['score']))
    assert chosen['hash']==metadata(T/'locked.json')['hash']==sha(T/'model.safetensors')
    assert int(chosen['epoch'])==5
    for key,digest in metadata(R/'locked.json')['sha256'].items():
        assert sha(R/key)==digest
    print('All training checks passed')

def details(y,p,truth,areas,ref,near_ref,disk):
    ids,ps=components(p)
    both=y&p
    overlap=np.zeros((len(areas),len(ps)),dtype=int)
    np.add.at(overlap,(truth[both]-1,ids[both]-1),1)
    q=overlap/(areas[:,None]+ps-overlap)
    u,v=linear_sum_assignment(-q)
    matched={int(i)+1:int(j) for i,j in zip(u,v) if q[i,j]>=.50}
    unmatched=[s for i,s in enumerate(ps) if i not in matched.values()]
    neighbors=(overlap>0).sum(1)
    splits=set(np.where(neighbors>=2)[0]+1)
    merges=np.where((overlap>0).sum(0)>=2)[0]
    pairs=set()
    for j in merges:
        pairs.update(itertools.combinations(np.where(overlap[:,j])[0]+1,2))
    border=p&~minimum_filter(p,size=3,mode='constant')
    hit=set(matched)
    small=set(np.where(areas<32*(len(p)//128)**2)[0]+1)
    tiny=set(np.where(areas<=4*(len(p)//128)**2)[0]+1)
    holes=label(binary_fill_holes(p)&~p)[1]
    values=dict(tp=both.sum(),fp=(p&~y).sum(),fn=(y&~p).sum(),matched=len(hit),regions=len(areas),
        proposed=len(ps),unmatched=len(unmatched),one=unmatched.count(1),splits=len(splits),merges=len(merges),
        holes=holes,small=len(hit&small),tiny=len(hit&tiny),total_small=len(small),total_tiny=len(tiny),
        pred_edge=border.sum(),ref_edge=ref.sum(),exact_edge=(border&ref).sum(),
        pred_near=(border&near_ref).sum(),ref_near=(ref&maximum_filter(border,footprint=disk,mode='constant')).sum())
    return values,hit,small,tiny,splits,pairs,neighbors,overlap.sum(1),q.max(1,initial=0)

def rescore(names):
    metrics={(r['model'],int(r['grid'])):r for r in read(B/'metrics.csv')}
    targets={(r['model'],int(r['grid']),r['id'],int(r['region'])):r for r in read(B/'targets.csv')}
    per={(r['model'],int(r['grid']),r['id']):r for r in read(B/'per_image.csv')}
    totals={}
    ids=[r['id'] for r in masks]
    assert len(ids)==48 and len(targets)==19*(220+239)
    for n in [128,512]:
        all_masks={}
        for k in names:
            z=np.load(B/'Masks'/f'{k}_{n}.npz')
            assert list(z['ids'])==ids
            all_masks[k]=z['pred']
            assert all_masks[k].shape==(48,n,n) and all_masks[k].dtype==bool
        original=all_masks['A_filtered']
        assert np.array_equal(original,np.load(f'../14_Encoder/Benchmark/A/filtered_{n}.npz')['pred'])
        radius=n//128
        a,b=np.ogrid[-radius:radius+1,-radius:radius+1]
        disk=a*a+b*b<=radius*radius
        for k in names:totals[k,n]=Counter()
        for i,row in enumerate(masks):
            uid=row['id']
            src=Image.open(io.BytesIO(source(row['mask']))).convert('L')
            y=np.asarray(src.resize((n,n),Image.Resampling.NEAREST))>127
            truth,areas=components(y)
            ref=y&~minimum_filter(y,size=3,mode='constant')
            near_ref=maximum_filter(ref,footprint=disk,mode='constant')
            base=original[i]
            local={}
            for k in names:
                p=all_masks[k][i]
                code=p.tobytes()
                if code not in local:
                    local[code]=details(y,p,truth,areas,ref,near_ref,disk)
                values,hit,small,tiny,splits,pairs,touches,covered,peaks=local[code]
                if k=='A_filtered':
                    prior,old_splits,old_pairs,old_covered=hit,splits,pairs,covered
                check=dict(values,lost_pixels=(y&base&~p).sum(),new_pixels=(y&~base&p).sum(),extra_removed=(~y&base&~p).sum(),
                           extra_added=(~y&~base&p).sum(),new_merges=len(pairs-old_pairs))
                verify(per[k,n,uid],check)
                if row['label']!='Blast':
                    totals[k,n].update(dict(brown_tp=values['tp'],brown_total=y.sum()))
                    continue
                lost=prior-hit
                new=hit-prior
                check.update(lost_matches=len(lost),new_matches=len(new),lost_small=len(lost&small),lost_tiny=len(lost&tiny),
                             new_splits=len(splits-old_splits),resolved_splits=len(old_splits-splits),
                             lost_coverage=((old_covered>0)&(covered==0)).sum())
                verify(per[k,n,uid],check)
                check.update(new_small=len(new&small),new_tiny=len(new&tiny))
                totals[k,n].update(check)
                for j,area in enumerate(areas,1):
                    verify(targets[k,n,uid,j],dict(previous=int(j in prior),matched=int(j in hit),change=int(j in hit)-int(j in prior),
                            area=area,touches=touches[j-1],covered=covered[j-1],best_iou=peaks[j-1],tiny=int(j in tiny),small=int(j in small)))
        for k in names:
            q=totals[k,n]
            prec=q['pred_near']/q['pred_edge']
            recall=q['ref_near']/q['ref_edge']
            q.update(dict(edge_precision=prec,edge_recall=recall,edge_f1=2*prec*recall/(prec+recall),
                exact_f1=2*q['exact_edge']/(q['pred_edge']+q['ref_edge']),pooled_iou=q['tp']/(q['tp']+q['fp']+q['fn']),
                brown=q['brown_tp']/q['brown_total']))
            verify(metrics[k,n],{v:u for v,u in q.items() if v not in ('new_small','new_tiny','brown_tp','brown_total','proposed')})
            print(n,k,*[q[v] for v in ['small','lost_small','new_small','tiny','lost_tiny','lost_matches','new_matches','splits','new_splits','resolved_splits','merges','unmatched','lost_coverage']])
    return totals

def screening(names,metrics):
    rows=read(B/'photos.csv')
    result={r['model']:r for r in read(B/'current.csv')}
    old={r['id']:int(r['flag']) for r in read('../14_Encoder/Benchmark/A/screen.csv') if r['model']=='A_filtered'}
    assert len(rows)==19*894 and len(old)==894
    ids=[r['id'] for r in screen]
    flags={}
    for tag in ('A','B'):
        path=Path(f'Maps/{tag}_screen.npy')
        assert metadata(path.with_suffix('.json'))['ids']==ids
        maps=np.load(path,mmap_mode='r')
        flags[tag+'_raw']={}
        for uid,p in zip(ids,maps,strict=True):
            pred=(p[1::4,1::4]+p[1::4,2::4]+p[2::4,1::4]+p[2::4,2::4])*.25>=.90
            flags[tag+'_raw'][uid]=(components(pred)[1].max(initial=0),pred.sum())
    x,y=metrics['A_filtered',128],metrics['A_filtered',512]
    for k in names:
        points=[r for r in rows if r['model']==k]
        assert [r['id'] for r in points]==ids
        for origin,r in zip(screen,points,strict=True):
            assert origin['source_label']==r['label']
            uid=r['id']
            f=int(int(r['largest'])>=8)
            verify(r,dict(flag=f,previous=old[uid],change=f-old[uid]))
            if k in flags:
                largest,pixels=flags[k][uid]
                verify(r,dict(largest=largest,pixels=pixels))
        rec={}
        for labelname in ('Blast','Healthy'):
            lab=labelname.lower()
            sample=[r for r in points if r['label']==labelname]
            prev={r['id'] for r in sample if old[r['id']]}
            hit={r['id'] for r in sample if int(r['flag'])}
            rec[lab]=len(hit)
            rec[lab+'_lost']=len(prev-hit)
            rec[lab+'_added']=len(hit-prev)
        a,b=metrics[k,128],metrics[k,512]
        identical=all(int(r['flag'])==old[r['id']] for r in points)
        preserved=not (rec['blast_lost'] or a['lost_small'] or b['lost_small'])
        strict=preserved and rec['healthy']<115 and a['small']>27 and b['small']>23
        guard=b['one']==0 and b['unmatched']<=136
        merge_safe=not (a['new_merges'] or b['new_merges']) and b['merges']<=y['merges']
        intact=not (a['lost_matches'] or b['lost_matches'])
        iou=a['pooled_iou']>=x['pooled_iou'] and b['pooled_iou']>=y['pooled_iou']
        edge=a['edge_f1']>x['edge_f1'] and b['edge_f1']>y['edge_f1']
        compact=b['unmatched']<=y['unmatched'] and b['splits']<=y['splits'] and b['unmatched']+b['splits']<y['unmatched']+y['splits']
        mask_good=guard and merge_safe and intact and iou and edge and compact
        rec.update(same_alerts=identical,preserves_ids=preserved,strict_goal=strict,fragmentation_ok=guard,merges_safe=merge_safe,
                   all_matches_retained=intact,overlap_safe=iou,better_contours=edge,less_fragmentation=compact,
                   segmentation_only=mask_good and identical,passes=strict and mask_good)
        verify(result[k],rec)
    assert not any(int(r['passes']) or int(r['segmentation_only']) for r in result.values())
    decision=Path('selected.json')
    assert metadata(decision)==dict(model='A',mode='filtered')
    assert metadata(B/'selection_check.json')['pre_external_sha']==sha(decision)
    ext=read(B/'external_photos.csv')
    assert len(ext)==437 and {(r['model'],r['id']) for r in ext}=={(k,r['id']) for k in names for r in external}
    assert all(int(r['largest'])<8 and r['flag']=='0' for r in ext)
    print('All screen and gate checks passed')

if __name__=='__main__':
    training()
    names=[r['model'] for r in read(B/'current.csv')]
    metrics=rescore(names)
    screening(names,metrics)

