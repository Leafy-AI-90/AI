"""Audit source and draft integrity and rebuild the pending manifests. No inference or approvals."""
import csv
import hashlib
import json
import math
import os
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageOps, ImageDraw
import numpy as np

if not __debug__:
    raise RuntimeError("Run without -O to keep integrity checks enabled")

qa = Path(__file__).resolve().parent
out = qa.parent
src = out.parent / "24_Vetted_Training"
base = src / "Reannotation"
check = src / "Blast_Check"


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as fp:
        return list(csv.DictReader(fp))


def drafts(group):
    return json.loads((out / group / "drafts.json").read_text(encoding="utf-8-sig"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def relative(path):
    assert path.is_file(), path
    return Path(os.path.relpath(path.resolve(), out)).as_posix()


def write(path, rows):
    with path.open("w", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def edges(poly):
    return list(zip(poly, poly[1:] + poly[:1]))


def cross(a, b, c):
    return (b[0]-a[0])*(c[1]-a[1]) - (b[1]-a[1])*(c[0]-a[0])


def intersects(a, b, c, d):
    if any(max(a[k], b[k]) < min(c[k], d[k]) or max(c[k], d[k]) < min(a[k], b[k]) for k in (0, 1)):
        return False
    return cross(a,b,c)*cross(a,b,d) <= 0 and cross(c,d,a)*cross(c,d,b) <= 0


def inside(p, poly):
    winding = 0
    for a,b in edges(poly):
        if a[1] <= p[1] < b[1] and cross(a,b,p) > 0:
            winding += 1
        if b[1] <= p[1] < a[1] and cross(a,b,p) < 0:
            winding -= 1
    return winding != 0


def verify(points, size, label, earlier):
    assert len(points) >= 3, label
    for pt in points:
        assert len(pt) == 2 and all(math.isfinite(x) and 0 <= x <= lim and round(x,2)==x for x,lim in zip(pt,size)), (label,pt)
    # Exact integer predicates at the draft coordinate precision.
    poly = [tuple(round(x*100) for x in p) for p in points]
    assert len(set(poly)) == len(poly), label
    segments = edges(poly)
    area = abs(sum(cross((0,0),a,b) for a,b in segments)) / 20000
    assert area > 0, label
    for i,(a,b) in enumerate(segments):
        c = segments[(i+1) % len(segments)][1]
        if not cross(a,b,c):
            assert sum((a[k]-b[k])*(c[k]-b[k]) for k in (0,1)) < 0, (label,i)
        for j,(c,d) in enumerate(segments[:i]):
            if i-j not in (1,len(poly)-1):
                assert not intersects(a,b,c,d), (label,i,j)
    for other,prev in earlier:
        assert not any(intersects(a,b,c,d) for a,b in segments for c,d in edges(prev)), (label,other)
        assert not inside(poly[0],prev) and not inside(prev[0],poly), (label,other)
    earlier.append((label,poly))
    return area


rs, bs, ts = read(base/"regions.csv"), read(check/"photos.csv"), read(check/"regions.csv")
assert [int(r["order"]) for r in rs] == list(range(1,93))
assert len(set(r["image_id"] for r in rs)) == 70
assert [int(r["rank"]) for r in bs] == list(range(1,16))
assert len(set(r["image_id"] for r in bs)) == 15 and len(ts)==19
assert len(set(r["region_id"] for r in rs+ts)) == 111
assert Counter(r["review"] for r in rs)=={"Possible lesion":84,"Unsure":8}
dt = drafts("A") + drafts("B")
db = drafts("Blast")
assert [d["region_id"] for d in dt] == [r["region_id"] for r in rs]
assert [d["image_id"] for d in db] == [r["image_id"] for r in bs]
blast_polys = {(r["image_id"],r["polygon_id"]):r for r in read(out/"Blast/polygons.csv")}
blast_triggers = {r["region_id"]:r for r in read(out/"Blast/triggers.csv")}
assert set(blast_triggers)=={r["region_id"] for r in ts}
photos, trigger_ids = {}, set()
prior = defaultdict(list)
occupied = defaultdict(set)
cases, polygons, regions, blast = [], [], [], []
for r,d in zip(rs+bs,dt+db,strict=True):
    uid = r["image_id"]
    healthy = "region_id" in r
    case = r.get("region_id",uid)
    root = base if healthy else check
    assert uid == d["image_id"] and d["observation"].strip(), case
    assert d["status"] in ("outlined","unsure","no_lesion") and d["confidence"] in ("high","medium","low")
    assert bool(d["polygons"]) == (d["status"]=="outlined"), case
    file = root/r["original"]
    size = w,h = int(r["width"]),int(r["height"])
    if uid not in photos:
        with Image.open(file) as im:
            im = ImageOps.exif_transpose(im)
            im.load()
            assert im.size==size, case
        photos[uid] = file.resolve(),sha(file),size
    assert photos[uid] == (file.resolve(),r["image_sha256"],size), case
    if healthy:
        for field in ("clean_crop","trigger_sheet"):
            assert (root/r[field]).is_file(), case
        sources = [r]
        x,y,s = (int(r[k]) for k in ("crop_x","crop_y","crop_size"))
        crop = (x,y,x+s,y+s)
    else:
        assert (out/"Blast/QC"/(uid+".png")).is_file()
        sources = [a for a in ts if a["image_id"]==uid]
        assert len(sources)==int(r["regions"])
        assert [a["region_id"] for a in sources]==[a["region_id"] for a in d["triggers"]]
    masks, alerts = {}, []
    grid = np.zeros((128,128),dtype=bool)
    for idx,a in enumerate(sources):
        rid = a["region_id"]
        assert rid.startswith(uid+"-") and rid not in trigger_ids
        trigger_ids.add(rid)
        assert (root/a["original"]).resolve() == file.resolve(), rid
        mask_path = root/a["trigger_mask" if healthy else "mask"]
        digest = sha(mask_path)
        with Image.open(mask_path) as mask:
            assert mask.size==(128,128) and set(np.unique(np.asarray(mask.convert("L"))))=={0,255}, rid
            mask = mask.convert("L")
            cell = np.asarray(mask)>0
            assert not (grid & cell).any()
            grid |= cell
            up = mask.resize(size, Image.Resampling.NEAREST)
            bbox = [int(a[("trigger_" if healthy else "")+k]) for k in ("x0","y0","x1","y1")]
            assert all(abs(i-j)<=1 for i,j in zip(bbox,up.getbbox())), rid
            masks[rid] = np.asarray(up)>0
        item = dict(region_id=rid,mask=relative(mask_path),mask_sha256=digest,area_128=int(cell.sum()))
        if healthy:
            assert digest==r["mask_sha256"], rid
        else:
            assert int(a["area_128"])==int(cell.sum()), rid
            assert all((root/a[key]).is_file() for key in ("clean","marked","overview")), rid
            item.update(d["triggers"][idx])
        alerts.append(item)
    if not healthy:
        with Image.open(root/r["trigger"]) as im:
            assert np.array_equal(np.asarray(im.convert("L"))>0,grid), case
    marks,flags = [],[]
    if d["confidence"]=="low": flags.append("low_confidence")
    if not d["polygons"]: flags.append("no_outline")
    if len(d["polygons"])>1: flags.append("multiple")
    union = np.zeros((h,w),dtype=bool)
    for i,points in enumerate(d["polygons"],1):
        pid = f"P{i:02d}"
        label = case+"/"+pid
        area = verify(points,size,label,prior[uid])
        raster = Image.new("1",size)  # Pillow clips fills at the last pixel.
        ImageDraw.Draw(raster).polygon([tuple(p) for p in points],fill=1)
        pixels = np.asarray(raster)
        assert pixels.any() and not (union & pixels).any(), label
        flat = set(np.flatnonzero(pixels))
        assert occupied[uid].isdisjoint(flat), label
        occupied[uid].update(flat)
        union |= pixels
        px = int(pixels.sum())
        hits = {k:int((pixels & v).sum()) for k,v in masks.items()}
        overlap = sum(hits.values())
        linked = "|".join(k for k,v in hits.items() if v)
        if healthy:
            assert overlap>0, label
            if any(not (crop[0]<=a<=crop[2] and crop[1]<=b<=crop[3]) for a,b in points):
                flags.append("beyond_crop")
            visibility = d["confidence"]
        else:
            bp = blast_polys[uid,pid]
            assert json.loads(bp["points"])==points and int(bp["draft_px"])==px and int(bp["inside_trigger_px"])==overlap, label
            assert linked == bp["intersecting_triggers"]
            visibility = bp["visual_status"]
        if any(a<=1 or b<=1 or a>=w-1 or b>=h-1 for a,b in points):
            flags.append("photo_edge")
        polygons.append(dict(case_id=case,image_id=uid,polygon_id=pid,vertices=len(points),area_px2=area,
            draft_px=px,inside_alert_px=overlap,fraction_inside_alert=round(overlap/px,6),triggers=linked,visual_status=visibility))
        marks.append(dict(id=pid,visual_status=visibility,points=points,intersecting_triggers=[k for k,v in hits.items() if v]))
    flags = list(dict.fromkeys(flags))
    review = "Review.html#"+case
    for a in alerts:
        rid = a["region_id"]
        alert_px = int(masks[rid].sum())
        hit = int((union & masks[rid]).sum())
        a.update(alert_px=alert_px,inside_draft_px=hit)
        common = dict(image_id=uid,region_id=rid,open_case=review)
        if healthy:
            regions.append(dict(order=r["order"],**common,previous=r["review"],draft=d["status"],confidence=d["confidence"],
                polygons=len(marks),flags="|".join(flags),observation=d["observation"],
                fraction_alert_on_draft=round(hit/alert_px,5) if marks else "",
                fraction_draft_on_alert=round(hit/int(union.sum()),5) if marks else ""))
        else:
            prev = blast_triggers[rid]
            assert (int(prev["trigger_px"]),int(prev["inside_draft_px"]),prev["assessment"])==(alert_px,hit,a["assessment"])
            assert (a["assessment"]=="miss")==(hit==0)
            def select(mode):
                return "|".join(m["id"] for m in marks if m["visual_status"]==mode and rid in m["intersecting_triggers"])
            blast.append(dict(rank=r["rank"],**common,assessment=a["assessment"],distinct_hit=select("distinct"),
                tentative_hit=select("tentative"),distinct_outside_all="|".join(m["id"] for m in marks if m["visual_status"]=="distinct" and not m["intersecting_triggers"]),
                fraction_alert_on_draft=round(hit/alert_px,5),trigger_note=a["observation"],photo_note=d["observation"],dropped_by=r["dropped_by"],
                closeups=f"Blast/QC/{uid}.png"))
    cases.append(dict(case_id=case,group="regions" if healthy else "blast",image_id=uid,original=relative(file),
        width=w,height=h,image_sha256=r["image_sha256"],source_label="Healthy" if healthy else "Blast",
        previous_review=r.get("review"),draft_status=d["status"],confidence=d["confidence"],flags=flags,
        observation=d["observation"],polygons=marks,alerts=alerts,**({} if healthy else dict(dropped_by=r["dropped_by"].split("|"),loss_reason=d["loss_reason"]))))
assert len(trigger_ids)==111 and len(photos)==85 and len(cases)==107
assert len(blast_polys)==sum(len(d["polygons"]) for d in db)
stats = dict(photos=len(photos),unique_photo_digests=len({f[1] for f in photos.values()}),cases=len(cases),
    alerts=len(trigger_ids),polygons=len(polygons),smallest_area_px2=min(p["area_px2"] for p in polygons),
    largest_area_px2=max(p["area_px2"] for p in polygons),
    region_status=Counter(d["status"] for d in dt),region_polygons=sum(len(d["polygons"]) for d in dt),
    region_flags=Counter(k for c in cases if c["group"]=="regions" for k in c["flags"]),
    blast_assessment=Counter(t["assessment"] for t in blast),
    blast_polygons=Counter(p["visual_status"] for p in blast_polys.values()),
    blast_polygons_outside=Counter(p["visual_status"] for p in blast_polys.values() if not p["intersecting_triggers"]),
    photos_with_untriggered_distinct=sorted({p["image_id"] for p in blast if p["distinct_outside_all"]}),
    boundary_vertices=sum(int(x==c["width"] or y==c["height"]) for c in cases for p in c["polygons"] for x,y in p["points"]),
    out_of_bounds=0,self_intersections=0,sibling_intersections=0,degenerate=0)
print(json.dumps(stats,indent=2))
bundle = dict(schema="leafy-drafts-v1",state="pending",
    coordinates="EXIF-oriented original pixel-edge coordinates [x,y] from upper left, right and down positive, 0 <= x <= width and 0 <= y <= height. Clip raster indices to width-1 and height-1. Each polygon closes last to first. No holes. Paths relative to Outputs/25_Draft_Review.",
    scope="Partial visual candidates. Untraced pixels are unknown. No approvals or confirmed diagnoses.",
    cases=cases)
(qa/"drafts.json").write_text(json.dumps(bundle,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
(qa/"validation.json").write_text(json.dumps(stats,indent=2)+"\n",encoding="utf-8")
write(out/"regions.csv",regions)
write(out/"blast.csv",blast)
write(qa/"polygons.csv",polygons)

