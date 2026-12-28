"""Read-only duplicate check on frozen positive training data, after the lock."""
from safe_guard import *
from PIL import ImageOps
from zipfile import ZipFile
from io import BytesIO
def check():
    load()
    src=OUT/'20_Multileaf/Benchmark'
    controls=read(src/'controls.csv')+read(src/'held_controls.csv')
    eval_ids={r['id'] for r in controls}
    assert len(eval_ids)==970
    rgb={r['rgb_sha'] for r in controls}
    index={r['id']:r for r in read(OUT/'17_Multiscale/Training/logs/roster.csv')}
    meta={r['id']:r for r in read(OUT/'04_Models/encoder/training.csv')+read(OUT/'10_Round2/approved.csv')+
          [r for r in read(OUT.parent/'RicePilot/Training/split.csv') if r['role']=='dev']}
    journal={r['id']:r['canonical_id'] for r in read(OUT/'02_Sources/JournalData/dedup_review.csv')}
    reserved={journal[i] for i in eval_ids if i in journal}
    verified=[]
    with ZipFile(Path.home()/'Downloads/Rice_handoff.zip') as z:
        for item in read(HERE/'fit.csv'):
            if not int(item['target']):continue
            uid=item['id']
            assert uid not in eval_ids and journal.get(uid) not in reserved
            p=meta[uid]['photo']
            b=(OUT/p).read_bytes() if index[uid]['kind']=='approved' else z.read('Rice_handoff/'+p)
            assert hashlib.sha256(b).hexdigest()==index[uid]['sha']
            with Image.open(BytesIO(b)) as im:
                h=hashlib.sha256(ImageOps.exif_transpose(im).convert('RGB').tobytes()).hexdigest()
            assert h not in rgb,uid
            verified.append(dict(id=uid,role=item['role'],rgb_sha=h))
    assert len(verified)==176
    save(HERE/'positive_check.csv',verified)
    print('All 176 positive training inputs pass the duplicate checks.')
if __name__=='__main__':check()
