"""Score corrected colour and optional fixed embeddings on identical plant folds."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score, root_mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from leafy_ai.validation import grouped_folds

RGB = ["red", "green", "blue", "lab_l", "lab_a", "lab_b"]
KEYS = ["sample_id", "plant_id", "leaf_id", "day", "date"]


def features(photo, mask):
    """Calculate mean sRGB and CIELAB only inside approved leaf mask."""
    import cv2
    from PIL import Image

    x = np.asarray(Image.open(photo).convert("RGB"), dtype=np.float32) / 255
    m = np.asarray(Image.open(mask).convert("L")) >= 128
    if m.shape != x.shape[:2] or not m.any():
        raise ValueError("Invalid approved leaf mask")
    return np.r_[x[m].mean(0), cv2.cvtColor(x, cv2.COLOR_RGB2Lab)[m].mean(0)]


def evaluate(views, lab):
    if views.empty or lab.empty:
        raise ValueError("Supply matched measurements")
    for table in [views, lab]:
        if table[KEYS].isna().any().any() or table[KEYS].eq("").any().any():
            raise ValueError("Missing identity")
    if (
        views.duplicated(["sample_id", "angle"]).any()
        or lab.sample_id.duplicated().any()
        or views.groupby("sample_id").angle.nunique().ne(3).any()
    ):
        raise ValueError("Need 3 distinct angles and 1 lab row per sample")
    if (
        not views.reviewer_status.isin(["Accept", "Edit"]).all()
        or not views.source.eq("study").all()
    ):
        raise ValueError("Only approved study rows")
    sets = {"colour": RGB}
    for tag in ("imagenet", "plantvillage"):
        cols = [k for k in views.columns if k.startswith(tag + "_")]
        if cols:
            sets[tag] = cols
    cols = sum(sets.values(), [])
    if not np.isfinite(views[cols].to_numpy(float)).all():
        raise ValueError("Missing image features")
    group = views.groupby(KEYS, as_index=False)[cols].mean()
    df = group.merge(lab, on=KEYS, how="outer", validate="one_to_one", indicator=True)
    if not df["_merge"].eq("both").all() or len(df) != len(lab) or df.treatment_n_pct.isna().any():
        raise ValueError("Unmatched sample, plant, leaf, stage or date")
    df["fold"] = -1
    for i, (_, held) in enumerate(grouped_folds(df.treatment_n_pct, df.plant_id, 5, 42)):
        df.loc[held, "fold"] = i
    stats = []
    for target in ["tissue_n", "chlorophyll"]:
        if target not in df:
            continue
        observed = df[target].notna()
        if not observed.any():
            continue
        sub = df[observed]
        if (
            sub[target + "_unit"].replace("", np.nan).nunique() != 1
            or sub[[target + "_unit", "reference_method"]].replace("", np.nan).isna().any().any()
        ):
            raise ValueError("Check lab units and methods")
        for name, columns in sets.items():
            key = name + "_" + target
            for i in range(5):
                train = sub[sub.fold != i]
                held = sub[sub.fold == i]
                if held.empty:
                    continue
                model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
                model.fit(train[columns], train[target])
                df.loc[held.index, key] = model.predict(held[columns])
            for day, block in df[observed].groupby("day"):
                y, p = block[target], block[key]
                stats.append(
                    dict(
                        day=day,
                        outcome=target,
                        model=name,
                        n=len(y),
                        unit=block[target + "_unit"].iloc[0],
                        r2=r2_score(y, p) if y.nunique() > 1 else None,
                        rmse=root_mean_squared_error(y, p),
                    )
                )
    if not stats:
        raise ValueError("Missing independent reference values")
    return df.drop(columns=cols + ["_merge"]), pd.DataFrame(stats)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("views", type=Path)
    p.add_argument("lab", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    ids = {k: str for k in KEYS}
    views = pd.read_csv(args.views, dtype=ids)
    views[RGB] = np.stack(
        [features(r.corrected_photo, r.approved_mask) for r in views.itertuples()]
    )
    pred, metrics = evaluate(views, pd.read_csv(args.lab, dtype=ids))
    args.out.mkdir(parents=True, exist_ok=False)
    pred.to_csv(args.out / "held_out.csv", index=False)
    metrics.to_csv(args.out / "by_stage.csv", index=False)


if __name__ == "__main__":
    main()
