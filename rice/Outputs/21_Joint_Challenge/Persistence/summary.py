"""Rebuild the descriptive table for the locked localization challenge."""
from pathlib import Path
import csv
from statistics import median
from hashlib import sha256

HERE=Path(__file__).resolve().parent
LOCK="7e554b9f3fce7f8cc83cc578cfeddd8d2e891ead84e4d868a84c9d2d22444475"
assert sha256((HERE/'persistence.py').read_bytes()).hexdigest()==LOCK
with (HERE/'development.csv').open() as f:
    rows=list(csv.DictReader(f))
assert len({r["index"] for r in rows})==len(rows)==191
with (HERE.parent/'Leaf/audit.csv').open() as f:
    reference=list(csv.DictReader(f))
for r,s in zip(rows,reference,strict=True):
    assert all(r[k]==s[k] for k in ("index","role","kind"))
    assert r["eligible"]=="True" and r["score"]==r["either1"]
    assert 0<=float(r["both_fraction"])<=float(r["repeat_fraction"])<=1
    assert (r["veto"]=="True")== (float(r["repeat_fraction"])==0)
print("Split | Type | n | Veto | Min peak | Median either | Median both")
print("---|---|---:|---:|---:|---:|---:")
for role in ("fit","dev"):
    for kind in ("Blast","approved","Healthy","Brownspot"):
        group=[r for r in rows if r["role"]==role and r["kind"]==kind]
        if not group: continue
        veto=sum(r["veto"]=="True" for r in group)
        peak=min(float(r["score"]) for r in group)
        either,both=[median(float(r[k]) for r in group) for k in ("repeat_fraction","both_fraction")]
        print(f"{role} | {kind} | {len(group)} | {veto} | {peak:.6f} | {either:.2%} | {both:.2%}")
