# Leafy AI | Seven preprocessing experiments

Interactive comparison (local) · Side-by-side inputs (local) · Full frames (local) · Predictions (local) · All 14 small-region photos (local) · PS80 (local)

## Results

| Model | Small / 116 ↑ | Tiny / 52 ↑ | Unmatched ↓ | IoU ↑ | Healthy alerts / 420 ↓ | Blast alerts / 474 ↑ |
|---|---:|---:|---:|---:|---:|---:|
| Encoder | 7 | 0 | 108 | 32.50% | 83 | 402 |
| All95 | 9 | 0 | 96 | 29.95% | 71 | 400 |
| Reviewed RGB 256 | 8 | 0 | 93 | 30.18% | 54 | 363 |
| Reviewed RGB 512 | 27 | 2 | 129 | 30.80% | 136 | 456 |
| A · RGB 256 | 10 | 1 | 98 | 26.15% | 34 | 303 |
| B · RGB 512 | 25 | 2 | 137 | 28.17% | 114 | 445 |
| C · CLAHE | 23 | 1 | 146 | 28.22% | 109 | 441 |
| D · Scharr | 23 | 2 | 137 | 28.29% | 117 | 447 |
| E · Lab | 26 | 2 | 138 | 39.66% | 117 | 445 |
| F · Black-hat | 24 | 2 | 137 | 28.35% | 116 | 448 |
| G · Scharr + black-hat | 24 | 2 | 137 | 28.47% | 117 | 451 |

E trades one fewer small match for 19 fewer healthy alerts than the reviewed RGB 512 checkpoint. A has fewer false alarms than either original model, but also loses 97 blast alerts relative to All95. None of B through G simultaneously beat both original models on small matches and healthy false alarms.

Small regions occupy 1–31 pixels on the fixed 128-square grid. Tiny means 1–4 pixels. Region matching uses eight-connected masks, one-to-one maximum total IoU assignment, then a minimum IoU of 0.50. Unmatched predictions include inaccurate outlines, fragments, splits and possible unlabelled marks on the 30 blast-labelled photos. They are a different measurement from healthy alerts. The latter count photos with at least one predicted region of eight pixels or more on a separate screen of 420 healthy-labelled and 474 blast-labelled photos. A blast-photo alert may be in the wrong place. These are image-level source labels, with no independent diagnostic confirmation.

## Interpretation

Moving from A to B increased strict matches by 15. On the same resolution and training recipe, E gained just one small region over B, losing none. The paired photo bootstrap interval for this difference spans 0.0 to 3.8 percentage points. Versus the unmodified reviewed 512 model, E gained two regions but lost three, with an interval of −6.4 to +4.7 points. Only 14 photographs contain small regions. Two of them contribute 51 of the 116 small targets. Only two of the 52 tiniest regions were matched by E. These results do not establish a general advantage for preprocessing.

The strongest pooled mask IoU, 39.66% for Lab, comes largely from a single yellow leaf photograph, PS80. It contains no small targets on this grid. Against B, E added 3,255 correctly covered pixels on this photo alone. Excluding PS80 as a sensitivity check, E scores 37.35% and B scores 36.58%. The full benchmark retains it. The 512 reviewed model beats E on small matches and has fewer unmatched predictions on the mask set. The alert trade-off on healthy-labelled photos is shown separately above. No existing checkpoint was replaced.

## Design

- A and B are matched RGB controls for the additional prediction layer. The two historical references are Encoder and All95. The unmodified reviewed RGB models at both resolutions are also reported to separate the effect of fitting the additional layer.
- All 7 experiments use the pre-existing resolution-matched reviewed SegFormer B0 plus Pyramid models from [the paired 256 and 512 study](../09_Reviewed/Training). Those weights are frozen. I fitted a separate 25-input, 16-hidden-unit residual neural network for each variant. It adjusts the RGB model's pixel logit using that logit, all 16 logits in the same 4 × 4 output tile, RGB and five slots for supplementary feature values. Inactive slots are zero. This tests late fusion. The extra channels do not change the pretrained encoder input.
- Both source models used the same 240 photos. Each correction layer saw all 240 photos and 1,024 sampled pixels per image for 12 passes with a fixed sample and seed. The split was 71 blast masks, 93 brown-spot photos and 76 approved target masks with explicit clear patches. Unknown areas in the 76 contribute no label loss. Sampling upweights smaller components by inverse square root of area per foreground pixel. Background includes difficult pixels selected from RGB logits on training images. The correction uses weighted binary cross entropy and AdamW. No full-backbone retraining was done here.
- The development set alone selected cutoffs over 0.10 through 0.95 in steps of 0.05. The score weights small recall 40%, region precision 30%, pooled IoU 30% and subtracts half the marked brown-spot overlap. G combines the two highest-ranked individual feature sets on the 30 development photos. The selected threshold was 0.90 for each new experiment. Development contained only 21 small regions. All choices were saved before evaluating the reused benchmark. The reserved test set was untouched.
- C uses contrast-limited adaptive histogram equalization of Lab lightness, with 8 × 8 tiles, 256 bins and twice-uniform clipping. D uses Scharr gradient magnitude after Gaussian smoothing. E adds Lab a* and b* under D65. F uses a 15 × 15 grayscale closing minus lightness. G adds D and F independently. In the viewer E has constant display lightness, and G uses cyan and red for its two channels. These are displays of features, not predicted masks.
- The fixed benchmark includes the original 48 photos, with 18 brown-spot controls. For the 894-photo screen the study reused the exact photo IDs and reduced JPEG decoding of the earlier comparison. All95 and Encoder use their archived predictions and alert records. The two unmodified reviewed models were rerun and checked against their original outputs. The paired uncertainty calculations resample whole photographs 10,000 times. They do not cover differences across seeds, locations or plants.
- Baseline differences relative to Encoder and All95 include reviewed data, training procedure and resolution. Compare C through G with B to isolate the added feature channels. Higher input resolution can retain existing detail but cannot restore detail lost in compressed previews.

## Files

Summary CSV (local) · Per-photo mask results (local) · All screen decisions (local) · Matched target identities (local) · Photo bootstrap (local) · PS80 sensitivity (local) · Parameter and threshold records (local)

Use the project Python environment and the existing RicePilot/Training modules. From this study folder, run Code/common.py 256 512, Code/fit_heads.py, Code/score.py and Code/verify.py in order. The first step recreates feature caches. Code/figures.py, Code/predictions.py and Code/compare.py generate the figures and offline viewer. The adapter files require the corresponding reviewed checkpoint. Source credits are in [the project register](../01_Report/Journals.md). This is local research on visible symptoms. Real-world infection status cannot be inferred from these benchmarks alone.
