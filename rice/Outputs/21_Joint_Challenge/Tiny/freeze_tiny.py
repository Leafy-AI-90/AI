from pathlib import Path
import json,hashlib
HERE=Path(__file__).resolve().parent
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
names=['tiny.py','prepare_tiny.py','audit_tiny.py','development.json','development.csv','freeze_tiny.py','README.md']
info=dict(module='tiny.py',api='refine(im,a,c,b,m,base128,base512)',sha256={x:digest(HERE/x) for x in names},
          roster_sha256=digest(HERE.parents[1]/'17_Multiscale/Training/logs/roster.csv'))
with (HERE/'lock.json').open('x',encoding='utf8') as f:
    json.dump(info,f,indent=2)
print(info['sha256']['tiny.py'])
