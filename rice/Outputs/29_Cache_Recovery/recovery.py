"""Stage original cache formats and publish only verified, absent artifacts."""
from pathlib import Path
import hashlib,importlib.util,json,os,shutil,sys,time
here=Path(__file__).resolve().parent
out=here.parent
def folder(i):
    return next(out.glob(f"{i:02d}_*"))
stage=here/"staged"
def sha(p):
    with p.open("rb") as fp:
        return hashlib.file_digest(fp,"sha256").hexdigest()
def meta(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))
def load(p):
    spec=importlib.util.spec_from_file_location(p.stem,p)
    obj=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj
def log(**data):
    data.update(time=time.strftime("%Y-%m-%d %H:%M:%S"),pid=os.getpid())
    with (here/f"run-{os.getpid()}.jsonl").open("a",encoding="utf8") as fp:print(json.dumps(data),file=fp)
    print(data,flush=True)
def publish(p,path,expected=None):
    assert path.is_relative_to(out) and p.is_relative_to(stage)
    h=sha(p)
    if expected and expected!=h:
        log(error="SHA mismatch",path=str(path.relative_to(out)),expected=expected,actual=h)
        raise ValueError(path)
    path.parent.mkdir(exist_ok=True,parents=True)
    if not path.exists():os.link(p,path)
    assert sha(path)==h
    return dict(path=str(path.relative_to(out)),sha256=h,existing_reference=bool(expected))
if not __debug__:raise RuntimeError("Verification requires assertions")
os.environ.update(CUDA_VISIBLE_DEVICES="",HF_HUB_OFFLINE="1",OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="2")
base=out.parent/"RicePilot/Training"
sys.path[:0]=list(map(str,[base,base/".deps",folder(6),folder(9)/"Code"]))
assert shutil.disk_usage(out).free>20*1024**3

