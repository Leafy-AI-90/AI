from pathlib import Path
import re,csv,json
from PIL import Image
import numpy as np
here=Path(__file__).resolve().parent;root=here.parents[1]
checked=list(csv.DictReader((here/'Checks/parity.csv').open(encoding='utf-8-sig')))
assert len(checked)==22 and all(q['disagreement']=='0' for q in checked)
assert not np.asarray(Image.open(here/'Checks/healthy0116.png')).any()
assert len(json.loads((here/'Checks/healthy.html').read_text(encoding='utf8').split('const rows=')[1].split(';\nfor(let row')[0]))==3
for n in [128,512]:
 with np.load(here/f'Masks/joint_{n}.npz') as a,np.load(here/f'Masks/extra_veto_{n}.npz') as b:
  assert np.array_equal(a['ids'],b['ids']) and np.array_equal(a['pred'],b['pred'])
for file in root.rglob('*.md'):
 links=re.findall(r'\]\(([^)]+)\)',file.read_text(encoding='utf-8-sig'))
 if not links:continue
 missing=[k for k in links if not k.startswith('https://') and not (file.parent/k.split('#')[0]).exists()]
 print(str(file.relative_to(root)),len(links),missing)
assert json.loads((root/'selected.json').read_text())==dict(model='A',mode='filtered')
