"""Seal inference source after A development comparisons and before scoring."""
import hashlib, json, csv
from pathlib import Path
from collections import Counter
here=Path(__file__).resolve().parent

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

with (here/"pigment_checks.csv").open() as f:
    rows=list(csv.DictReader(f))
count=Counter()
for row in rows:
    key="_".join([row["split"],row["kind"],row["source"]])
    count[key]+=1
    if (row["valid"]=="True" and float(row["area"])<=48 and float(row["pigment"])<=8
        and float(row["dark"])<=8 and float(row["shadow"])<=8 and float(row["shade"])>=.85):
        assert row["kind"] in ("Healthy","Brownspot")
        count[key+"_veto"]+=1
files=["refine.py","pigment.py","protocol.md","pigment_checks.csv","spatial_dev.csv","combined_dev.csv"]
lock=dict(sha256={f:sha(here/f) for f in files},raw_photo_checks=count,
          choice="A dev core 0.60, 128 trim 0.95/5, 512 trim 0.99/8, bridge 0.65/1 and 0.65/2, recover 0.65/0.985")
with (here/"locked.json").open("x") as f: json.dump(lock,f,indent=2)
print(json.dumps(lock,indent=2))
