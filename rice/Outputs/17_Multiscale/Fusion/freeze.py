"""Write the final source hashes atomically, once, after all development checks."""
from samples import HERE,sha,json
checks=json.loads((HERE/"development.json").read_text())
assert checks["flags"]["Blast_joint"]==15
assert not any(v for k,v in checks["counts"].items() if "lost" in k)
assert json.loads((HERE/"smoke.json").read_text())["synthetic"]
files=["fusion.py","tiles.py","proposals.py","margin.py","instances.py"]
training=HERE.parent/"Training"
study=dict(sha256={k:sha(HERE/k) for k in files},
           inputs={k:sha(training/k) for k in ("model.safetensors","locked.json","multiscale.py","logs/roster.csv")},
           evidence={k:sha(HERE/k) for k in ("protocol.md","smoke.json","development.csv","development.json","margin_checks.csv","detail_rank.csv")},
           primary="joint",modes=["separate","detail","learned","fusion","margin","joint"])
dest=HERE/"frozen.json"
assert not dest.exists()
tmp=dest.with_suffix(".pending")
tmp.write_text(json.dumps(study,indent=2))
tmp.replace(dest)
print(study)

