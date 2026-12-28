import re,json,hashlib
from pathlib import Path
here=Path(__file__).resolve().parent
idx=here.parent/'README.md'
s=idx.read_text(encoding='utf-8-sig')
if '16_Diagnosis/README.md' not in s:
 s=s.replace('[Latest boundary comparison]', '[Current diagnosis](16_Diagnosis/README.md) · [Boundary comparison]',1)
 assert '16_Diagnosis/README.md' in s
 idx.write_text(s,encoding='utf-8-sig')
assert hashlib.sha256((here.parent/'15_Boundaries/selected.json').read_bytes()).hexdigest()=='4ec9434c6ecce37dc481a8ffb456a55090bbc7f959c8c76c515ed69cb823b0a4'
for file in here.rglob('README.md'):
 links=re.findall(r'\]\(([^)]+)\)',file.read_text(encoding='utf-8-sig'))
 missing=[k for k in links if not k.startswith('https://') and not (file.parent/k.split('#')[0]).exists()]
 print(str(file.relative_to(here)),len(links),missing)
text=(here/'Lesions/Review.html').read_text(encoding='utf-8')
data=json.loads(text.split('const data=',1)[1].split(',el=',1)[0])
assert len(data)==30
for n in ['512','128']:
 assert sum(len(q[n]['regions']) for q in data.values())==(239 if n=='512' else 220)
 assert min(len(q[n]['regions']) for q in data.values())>0
for uid,no in re.findall(r"example\('([^']+)',(\d+)\)",text):
 assert any(r['region']==int(no) for r in data[uid]['512']['regions'])
print('UI region checks passed')
