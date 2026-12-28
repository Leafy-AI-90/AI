# Round 14 frozen comparison

Recorded before the first encoder checkpoint. All learning and checkpoint choice are restricted to training and development examples. The primary comparison is FT dual against A filtered. Raw, filtered, suppress, recover, both control arms and both extra-source continuations are diagnostics. The final predictor accepts only A filtered or FT dual from the release file.

## What changes

Both arms start from the same verified A state. The treatment enables gradient updates to every SegFormer B0 stage. AdamW uses peak rates 0.4, 0.7, 1 and 1.5 times 10⁻⁶ in ascending stage order, plus 15 times 10⁻⁶ on the Pyramid decoder, weight decay .01 and cosine decay toward 10% of peak. The control updates the same decoder with all encoder parameters fixed. Encoder eval mode disables stochastic depth. Gradient tracking and optimization remain enabled throughout the FT encoder. The decoder uses training mode. Accumulate one supervised microbatch and one healthy microbatch before clipping the parameter norm at 5 and updating once.

The 445-photo set includes 71 dense blast positives, 93 marked brown-spot competitors, 95 partially annotated positives, 132 earlier healthy originals and 54 additional verified healthy originals. Train three complete epochs of 33 updates per arm at 512 pixels, seed 1407. Log exact transformed input hashes. Training uses six CPU threads. Model selection occurs independently within each arm, so the selected duration may differ.

A secondary continuation starts from each selected checkpoint and trains one fixed epoch, 33 updates, fresh optimizer, same objective and peak rates, seed 2407 and four CPU threads. Use the 445 originals plus all 32 AACS source-labelled healthy field photographs from the locked additional manifest, respecting their EXIF orientation. Secondary results combine extra examples with another training pass and cannot isolate the effect of the source by itself.

## Labels, augmentation and optimization

Apply one random quarter-turn and optional reflection to original and target maps together. Per-image gain, gamma and RGB channel gains range from .95 to 1.05, .96 to 1.04 and .98 to 1.02 for annotated inputs. Retain every foreground and known-clear pixel. Healthy photos receive an in-frame square crop with side 434–512 on the 512 grid, bilinear scaling to 512, exposure .87–1.13, gamma .88–1.12, channel gains .945–1.055 and a 15% chance of mild 3 × 3 mean blur. One transformed exposure per original per pass. No synthetic padding enters the labels.

Dense positives receive weighted BCE (positive factor 3), soft Dice and a .045-weighted component term. A component gets weight 1 for 512 pixels or more, 2 below 512 and 2.5 at 64 pixels or less. Divide that weight equally over the component and normalize by the photo total. The partial term has weight .05 and mixes .4 foreground pixel BCE with .6 component-balanced BCE plus 1.25 reviewed clear BCE. All unreviewed partial pixels are excluded. The two related approved views retain half weight.

Apply a one-sided retention loss where a confirmed target pixel had probability at least .90 under the frozen unaugmented A prediction. Transform the teacher map with the same geometry. Penalize mean squared drops with weight 1.5 split equally between dense and partial positives. Negative losses use .15 BCE within marked brown-spot regions, .055 BCE across healthy images and .012 BCE on the top 2,621 current healthy logits per photo.

## Model selection

Use the earliest maximum of the fixed dev score over completed epochs. Score raw masks on the 128 grid with cutoff .90. Start from pooled blast IoU and subtract .5 times the fraction of marked brown pixels predicted as blast. Add .15 times the fraction of small blast components matched. Subtract .2 times the fraction of prior A-alerted blast photos lost and .1 times the fraction of prior A small matches lost. Use maximum-weight one-to-one IoU matching, cutoff .5 and <32 pixels for small targets. An alert remains an eight-connected component of at least eight pixels on the 128 grid.

## Image-only operating rules

* Raw thresholds the student at .90. Filtered applies the previous guard, chromatic and debris rules to the student and frozen 256 context.
* Suppress starts from A filtered. Require activity at 128, no raw student alert at 128 and student peak below .90 throughout the two-pixel dilation of all A activity. Veto the frame on both grids only if the local 256 context peak is below .85 or prior rim, green or streak evidence exists.
* Recover starts from A filtered and only acts on photos already carrying an A alert. Accept isolated student-filtered components with sizes 1–31 at 128 or 8–511 at 512. Each needs teacher peak at least .70 inside and no contact with A after a one-pixel dilation at 128 or four pixels at 512. No existing boundaries are replaced.
* Dual combines the two, applying recovery only if the frame survives suppression. No fitted decision threshold, file identity or source metadata enters inference.

