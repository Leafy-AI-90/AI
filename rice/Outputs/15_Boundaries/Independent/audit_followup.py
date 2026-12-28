"""Run from Outputs/15_Boundaries. Read-only replay of independent masks and screen identities."""
from pathlib import Path
import sys,io
import numpy as np
from PIL import Image
from scipy.ndimage import minimum_filter,maximum_filter
from collections import Counter
sys.path.insert(0,'.')
from Audit.audit15 import components,details,verify,read,metadata,sha,source,masks,screen,external
I=Path('Independent')
S=I/'Results'
methods=['A_filtered','spatial','suppress','combined']

def validate():
    for k,v in metadata(I/'lock.json').items():
        assert sha(I/k)==v
    h=metadata(I/'Healthy/manifest.json')
    for k,v in h['sha256'].items():
        assert sha(I/'Healthy'/k)==v
    spatial=metadata(I/'Spatial/manifest.json')
    assert sha(I/'Spatial/development.py')==spatial['development_script_sha256']
    assert sha(I/'Spatial/spatial.py')==spatial['sha256']
    assert h['inputs']['a']==spatial['inputs']['a_weights']==sha('../12_Augmentation/Training/A/model.safetensors')
    assert spatial['inputs']['b_weights']==sha('Training/model.safetensors')
    assert h['cutoff']==min(.35,h['positive_oof_floor']-.10)
    for f in ['Training/logs/train.csv','../13_Hard_Negatives/Training/cache/dev.csv','../04_Models/encoder/training.csv']:
        assert h['inputs'][Path(f).name]==sha(f)
    assert sha('selected.json')=='4ec9434c6ecce37dc481a8ffb456a55090bbc7f959c8c76c515ed69cb823b0a4'
    assert sha('Benchmark/current.csv')=='1e23ef81b14e953cf48599e98dbc4608aff3a72139d946d60391666c6a685884'
    assert sha('Benchmark/metrics.csv')=='69770923deeaca76a9fca31d9c88a0aea8f67e5a7a0d41a6702c07540397d8a3'

def rescore():
    per={(r['model'],int(r['grid']),r['id']):r for r in read(S/'per_image.csv')}
    targets={(r['model'],int(r['grid']),r['id'],int(r['region'])):r for r in read(S/'targets.csv')}
    metrics={(r['model'],int(r['grid'])):r for r in read(S/'metrics.csv')}
    assert len(per)==384 and len(targets)==4*(220+239)
    for n in (128,512):
        arrays={}
        for k in methods:
            data=np.load(S/'Masks'/f'{k}_{n}.npz')
            assert list(data['ids'])==[r['id'] for r in masks]
            arrays[k]=data['pred']
        base=arrays['A_filtered']
        assert np.array_equal(base,np.load(f'Benchmark/Masks/A_filtered_{n}.npz')['pred'])
        assert np.array_equal(base,arrays['suppress'])
        assert np.array_equal(arrays['combined'],arrays['spatial'])
        totals={k:Counter() for k in methods}
        d=n//128
        a,b=np.ogrid[-d:d+1,-d:d+1]
        disk=(a*a+b*b<=d*d)
        for i,row in enumerate(masks):
            uid=row['id']
            img=Image.open(io.BytesIO(source(row['mask']))).convert('L')
            y=np.asarray(img.resize((n,n),Image.Resampling.NEAREST))>127
            truth,areas=components(y)
            edge=y&~minimum_filter(y,size=3,mode='constant')
            near=maximum_filter(edge,footprint=disk,mode='constant')
            for k in methods:
                p=arrays[k][i]
                rec,hit,small,tiny,splits,pairs,touches,coverage,peaks=details(y,p,truth,areas,edge,near,disk)
                if k=='A_filtered':
                    old=hit
                    prev=coverage
                    old_pairs=pairs
                    old_splits=splits
                rec.update(lost_pixels=(y&base[i]&~p).sum(),new_pixels=(y&~base[i]&p).sum(),
                           extra_removed=(~y&base[i]&~p).sum(),extra_added=(~y&~base[i]&p).sum(),new_merges=len(pairs-old_pairs))
                if row['label']=='Blast':
                    rec.update(lost_matches=len(old-hit),new_matches=len(hit-old),lost_small=len((old-hit)&small),
                        lost_tiny=len((old-hit)&tiny),resolved_splits=len(old_splits-splits),new_splits=len(splits-old_splits),
                        lost_coverage=((prev>0)&(coverage==0)).sum())
                    for j,size in enumerate(areas,1):
                        verify(targets[k,n,uid,j],dict(area=size,matched=j in hit,previous=j in old,change=int(j in hit)-int(j in old),
                            small=j in small,tiny=j in tiny,best_iou=peaks[j-1],covered=coverage[j-1],touches=touches[j-1]))
                    totals[k].update(rec)
                    if k=='spatial' and old-hit:print('Lost',n,uid,sorted(old-hit),'new merges',pairs-old_pairs)
                verify(per[k,n,uid],rec)
        for k,q in totals.items():
            prec=q['pred_near']/q['pred_edge']
            recall=q['ref_near']/q['ref_edge']
            q.update(edge_precision=prec,edge_recall=recall,edge_f1=2*prec*recall/(prec+recall),
                     exact_f1=2*q['exact_edge']/(q['pred_edge']+q['ref_edge']),pooled_iou=q['tp']/(q['tp']+q['fp']+q['fn']))
            q.pop('proposed')
            verify(metrics[k,n],q)
            print(k,n,*(q[field] for field in ['small','lost_small','tiny','lost_tiny','matched','lost_matches','new_matches','edge_f1','exact_f1','splits','merges','unmatched']))

def check_screen():
    sys.path.insert(0,str(I/'Healthy'))
    import veto
    raw=np.load('Maps/A_screen.npy',mmap_mode='r')
    assert metadata(Path('Maps/A_screen.json'))['ids']==[r['id'] for r in screen]
    old={r['id']:r for r in read('Benchmark/photos.csv') if r['model']=='A_filtered'}
    current={(r['id'],r['model']):r for r in read(S/'photos.csv')}
    assert len(current)==894*4
    eligible=Counter()
    removed=[]
    for i,r in enumerate(screen):
        key=r['id']
        base=int(old[key]['flag'])
        assert old[key]['label']==r['source_label']
        drop=False
        if base:
            p=veto.project(raw[i])
            ids,counts=veto.components(p)
            if veto.eligible(p,counts):
                eligible[r['source_label']]+=1
                path=Path('../02_Sources/JournalData')/r['path']
                with Image.open(path) as src:
                    src.draft('RGB',(480,480))
                    rgb=veto.pooled_rgb(src.convert('RGB'))
                trees,threshold=veto.load()
                features=[v for _,v in veto.features(rgb,p,ids,counts)]
                scores=[veto.region_scores(trees,v).mean() if v is not None else 1 for v in features]
                drop=bool(scores) and max(scores)<threshold
                if drop:
                    removed.append(key)
                    print('Removed',key,max(scores))
        for k in methods:
            point=current[key,k]
            assert point['label']==r['source_label']
            expect=base if k in ('A_filtered','spatial') else int(base and not drop)
            verify(point,dict(previous=base,flag=expect,change=expect-base))
            assert int(point['largest'])>=8 if expect else int(point['largest'])<8
            before=current[key,'A_filtered' if k=='suppress' else 'spatial']
            if k in ('suppress','combined'):
                assert all(int(point[q])==(0 if drop else int(before[q])) for q in ['pixels','largest'])
    assert set(removed)=={'Healthy0058','Healthy0238'}
    print('Eligible',eligible)
    data=read(S/'external_photos.csv')
    assert len(data)==92 and all(int(r['flag'])==0 and int(r['largest'])<8 for r in data)
    assert {(r['model'],r['id']) for r in data}=={(k,r['id']) for k in methods for r in external}

if __name__=='__main__':
    validate()
    rescore()
    check_screen()

