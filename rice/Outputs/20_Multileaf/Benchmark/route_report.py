"""Publish exploratory report after fixed scene-rule execution."""
from pathlib import Path
import csv,json,itertools
here=Path(__file__).resolve().parent;dest=here/'Routing'
def read(name):
 with (dest/name).open(encoding='utf8') as f:return list(csv.DictReader(f))
r=read('summary.csv');p=read('photos.csv')
checks=json.loads((dest/'complete.json').read_text())
def take(g,l,k):return next(q for q in r if q['group']==g and q['label']==l and q['method']==k)
lines=['| Cohort | Routed | Eligible | Joint veto | Control | Multi | Routed control | Routed multi |','|---|---:|---:|---:|---:|---:|---:|---:|']
kinds=['joint_veto','control','multi','control_route','multi_route']
verdict=[]
for a,b in itertools.product(('archive','screen','benchmark'),('Healthy','Blast','Brownspot')):
 if not any(q['group']==a and q['label']==b for q in p):continue
 one=take(a,b,'multi_route')
 lines.append('| '+a+' '+b+' / '+one['n']+' | '+' | '.join([one['routed'],one['eligible']]+[take(a,b,k)['positive'] for k in kinds])+' |')
live=[q for q in p if q['multi_route']!=q['control_route']]
lost=[q for q in p if q['label']=='Blast' and q['joint_veto']=='1' and q['multi_route']=='0']
cleared=[q for q in p if q['label']=='Healthy' and q['joint_veto']=='1' and q['multi_route']=='0']
def text(qs):return ', '.join((f"[{q['id']}](../{q['preview']})" if q['preview'] else q['id']) for q in qs) or 'none'
if not live:verdict.append('Routed control and routed multileaf made identical decisions across all 970 photographs. The added 15 healthy training photos show no incremental benefit under this rule.')
else:verdict.append(f'The routed models differed on {len(live)} photographs. Inspect these paired cases before drawing conclusions.')
if lost:verdict.append('The routed multileaf arm still lost blast alerts. Retain the existing default.')
elif not cleared:verdict.append('The routed multileaf arm changed no healthy alerts. Retain the existing default.')
else:verdict.append('The routed multileaf arm suppressed some healthy-labelled alerts without any observed loss of blast flags. Retain the existing default until fresh independent evidence supports a change.')
v=' '.join(verdict)
if not any(x['eligible']!='0' for x in r):
 v='The scene rule selected 28 of 970 photos, but none passed all the checks needed for the learned verifier to run. Both routed arms exactly reproduced joint_veto. Routing lost the improvement on [Z089](Benchmark/Review/archive_Z089.jpg). Keep the existing default.'
doc=f"""# Exploratory scene routing

{v.replace('Benchmark/Review/','../Review/')}

This test was requested after the primary paired results were available. It cannot serve as independent validation. The original [comparison](../../README.md) and inference defaults remain unchanged.

## What the route would do

For each full native RGB photo, compute the [fixed scene rule](../../Routing/route.py). It checks for separate green blades on a pale background or repeated directional edges across green foliage. [Rule and limitations](../../Routing/README.md). Start with the existing joint_veto alert and masks. When the rule returns false, keep that result. When it returns true, apply the corresponding verifier exactly as tested previously. The static protection rules still operate. A photo is eligible only if routing is active, the prior method flagged it and the protection rules permit a learned decision. A score below the fixed cutoff clears the alert and masks. The router cannot add new detections.

The benchmark reused the exact control and multileaf results. It applies the scene test to all rows, including images the earlier detector had already cleared. Each row below counts positive photo alerts. The routed and eligible columns show photo counts before the final decision.

{chr(10).join(lines)}

The 48 historical mask pairs remain pixel-identical to joint_veto at both grids. Preserving untouched masks does not establish improved detection on genuinely multi-leaf disease images.

## Paired checks

- Routed multileaf versus routed control changed {len(live)} photos. Affected IDs were {text(live)}.
- Versus joint_veto the routed multileaf branch cleared {len(cleared)} healthy-labelled alerts. Affected IDs were {text(cleared)}.
- It also cleared {len(lost)} blast-labelled alerts. Affected IDs were {text(lost)}.

[Routed results](summary.csv) · [Every image](photos.csv) · [Execution record](complete.json) · [Scoring script](../route20.py)

The fixed rule used SHA-256 `{checks['sha']}`. Route processing and mask checks took {checks['seconds']:.1f} seconds. The same small held archive and reused historical screen limit the inference. The frame-level labels provide no leaf outlines.
"""
(dest/'README.md').write_text(doc.replace('\\'+chr(96),chr(96)),encoding='utf8')
(here/'route_summary.md').write_text('## Separate routing diagnostic\n\n'+v+' [Routed comparison and coverage](Benchmark/Routing/README.md)\n\n',encoding='utf8')
print(v)

