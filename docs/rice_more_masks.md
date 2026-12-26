# Extra rice masks and draft outlines

Fixed recipe, 24 epochs, final epoch, threshold 0.85, seeds 0, 1 and 2. No setting was picked on validation scores. Means below come from [results](../data/rice_more_masks_results.csv).

| Setup | Training photos | Internal IoU, n=25 | External IoU, n=14 |
|---|---:|---:|---:|
| A existing photos | 180 | 60.0% | 36.5% |
| B plus screened PlantSeg and RBNet training masks | 221 | 61.7% | 55.2% |
| C as B, 384 pixels | 221 | 63.7% | 53.0% |
| D as B, later encoder blocks trained | 221 | 63.2% | 48.1% |
| E as B, plus unreviewed Bangladesh drafts | 310 | 61.4% | 54.6% |

Saved checkpoint scores 62.00% and 38.83%. Its epoch and threshold were chosen on the same 25 internal photos. The encoder in every run comes from that checkpoint and is ImageNet trained and frozen, except in D.

External validation photos share sources with extra masks in B to E, so gains can include source style. Reserved test photos were not opened. Validation sets are small. Test on another source before claiming field accuracy.

## Rotated boxes in RiceLeafDiseaseBD previews

Many YOLO boxes ignore camera rotation, so they land on blank leaf or background in the compact previews. `scripts/rice_draft_spots.py` scores four turns by brown contrast. Of 1,322 usable photos, 995 have a clear turn and 459 of those need rotating. Another 327 are unclear. [Estimated turns](../data/rice_box_orientation.csv) are automatic. In 100 selected clear photos, visual check found 6 still wrong. Do not train on these boxes without this correction.

## Draft outlines

[Drafts](../data/rice_spot_drafts.csv) hold 255 spots in 94 photos after dropping those 6. Coordinates use 384 pixel compact previews. `ai_check` is an AI visual check, never a diagnosis: 213 good, 36 redraw, 5 uncertain, 1 misplaced. `decision` stays `pending` until a person reviews it. Outlines aim for dark spot and pale centre without yellow ring. Boxes miss some small spots, so pixels outside boxes are unlabeled and carry no loss in E.

```bash
python scripts/rice_draft_spots.py PATH_TO_BOXES OUT
python scripts/rice_spot_review.py data/rice_spot_drafts.csv OUT/photos Rice_spot_review.html
python scripts/rice_more_masks.py results.csv --setups ABCD
python scripts/rice_more_masks.py e.csv --setups E --drafts data/rice_spot_drafts.csv --draft-photos OUT/photos --allow-unreviewed
```

Run training inside extracted Rice_handoff folder with `PYTHONPATH=src:scripts`. Published drafts include a stricter second pass on loose outlines, so script output alone differs for those spots.

Photos and boxes come from Mohammad Mehedi Hasan Munna et al., [RiceLeafDiseaseBD v3](https://doi.org/10.17632/86s4jzj2m4.3), CC BY 4.0. Photos and weights stay outside Git.

## Bangladesh single reviewer workflow

[Revised proposals](../data/rice_proposals_v2.csv) cover 94 photos. 255 source boxes and 42 extra proposals had 138 redraw flags and 3 split requests. Visual review separated 3 further pairs, giving 303 polygons. Each second component uses parent_line plus 2000. Audit pass means unchanged geometry. All public decisions remain pending. Private review page preserves prior decisions and notes.

Use Leafy_review.html from private review package. One reviewer checks pending outlines and downloads Leafy_reviewed.csv. Check dark rim and pale centre without yellow halo. H toggles outlines. Hold O for prior geometry. Resolve redraw requests before training. Never use public proposals as approved labels. Reject and uncertain rows stay excluded. No diagnosis follows from these visual marks.

Verify [PNG hashes](../data/rice_review_png_sha256.csv) against supplied Photos folder. Keep original orientation. Check overlap with reserved validation and test photos. Keep near duplicates together, including possible pairs BD0382 with BD0386 and BD0532 with BD0538.

## Next experiment

After review, run from Rice_handoff environment with updated scripts. Use fresh output path.

```bash
PYTHONPATH=src:scripts python scripts/rice_more_masks.py reviewed_results.csv --setups BE --drafts Leafy_reviewed.csv --draft-photos PATH_TO_PHOTOS
```

B uses 221 training photos. E adds photos with accepted or manually redrawn spots. Training compares predicted pixel masks against filled outlines and updates model weights. Bangladesh loss only counts selected regions around approved spots. Rejected and uncertain boxes are masked out. Check missing spots near accepted ones before training.

Run 24 epochs with seeds 0, 1 and 2. Compare mean IoU, recall and precision on same internal and external validation sets. IoU divides shared spot area by combined spot area. Neither validation set measures Bangladesh performance. Prior results use unreviewed drafts. Use --allow-unreviewed only for historical reproduction. Results CSV contains metrics. Deployment requires separate model weight export.
