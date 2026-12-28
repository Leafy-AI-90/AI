# Rice leaf visual screening | Local inference

**bright_union_debris** is the selected exploratory filter. It uses the two standing 512 and 256 vision checkpoints. No neural weights changed in this experiment. All decisions operate on photograph pixels and the model maps. Evaluation labels, filenames and IDs never enter the decision function.

## Use

Run in PowerShell from the Leafy AI project folder. Supply a fresh output filename.

```powershell
.\Outputs\11_Suppression\Engine\predict.ps1 -Image '.\Outputs\02_Sources\JournalData\Rifat\Healthy\HL_134.jpg' -Output '.\Outputs\11_Suppression\example.png' -Grid 128 -Decode screen
```

- [PowerShell runner](predict.ps1) loads the current project's Python environment. [Python entry point](infer.py) accepts input path, output PNG path, --grid 128 or 512 and --decode native or screen. The script refuses to overwrite an output. The saved mask is square with 255 for candidate pixels. The terminal prints JSON with the reason, largest connected area and alert. The alert uses the same eight-pixel rule at 128 even for a 512 output, so individual fine-grid pixels should not be used to reconstruct the alert.
- **screen** requests the benchmark JPEG draft decode toward 480 × 480, then converts to RGB. Use this to reproduce the 894-image screen. **native** is the ordinary default, applying EXIF orientation and full decoding before resizing. Full decoding can change edges, probabilities and masks. Full-screen counts here refer only to the benchmark decode.
- Two original CPU checkpoints under Outputs/09_Reviewed/Training/res512 and res256 are loaded with hash checks by the existing eval_fixed loader. The runner also uses the prior 09_Reviewed/Code, 10_Round2/Code, 06_Code and RicePilot/Training modules and the existing PostTraining environment. No online inference or data uploads.

## Filter

1. Invoke the exact round 10 guard with the 512 model as both teacher and candidate, and the 256 branch for context. Keep its native-grid morphology and thresholds unchanged.
2. For narrow margin or green-only signals, inspect the reconstructed 128 evidence and the RGB image rendered at 512. Strong warm groups, real local darkening or absence of reliable nearby green tissue protect potential lesions. [Glare rule](glare.py) combines the margin and [chromatic protection](optical.py) over [coarse checks](chroma.py). The same frame decision applies to both grids.
3. [Detached-object check](debris.py) removes only a whole predicted component unsupported by the dominant and secondary plant-coloured objects against an extensive bright neutral backdrop. Any contact with the protected blade area keeps the component. The same geometric test runs on both output grids. In the example, the largest connected area falls from 51 to 3 pixels. The three on-blade pixels remain.
4. The alert is true if the largest 8-connected region on the 128 grid has at least eight pixels. No special cases based on source images, filenames, label or subject identity.

## Checks

Inference checks (local) compare fresh decoded JPEGs against cached results. The sample includes all 15 screen images with frame or component interventions, including seven that were already below the alert area threshold, and five blast-labelled images that earlier RGB rules incorrectly suppressed. All 20 matched the saved screen outputs under compact decoding. Native decoding changed six pixels in Rifat0198 and eleven in Healthy0567, with unchanged alert status in this selected sample. The original BLAST2_001.jpg benchmark mask matched pixel-for-pixel at 128 and 512. The PowerShell wrapper produced the same PNG hash as the direct screen CLI on HL_134.jpg. Verification used [verify_cli.py](verify_cli.py) with fresh output files in checks.

The screen has 115 remaining healthy-labelled alerts out of 420 versus 123 previously. All 452 previously flagged blast photos remained flagged. The separate paired check retained the 27 and 23 prior small-region hits at 128 and 512, respectively. The native unmatched count remained 136. These results apply to a reused exploratory benchmark. The choice of optical cues was informed by inspection of its mistakes. They require fresh validation. This is not diagnostic evidence.

## Failure modes

A faint mark against a bright background or a genuinely diseased small detached leaf can be suppressed. Yellow or pale spots may have little darkening. Other lighting, plant colour, camera processing, backgrounds and unknown health labels can invalidate the assumptions. Whole-frame suppression can remove small secondary predicted pixels even on non-alert frames. The independent screen does not carry complete human pixel masks, so retaining a photo alert cannot prove that the correct region was found. There is no demonstrated production benefit beyond the tested data.

## Candidate protocols

The [map-only checks](protocol_maps.md) and [first RGB tests](protocol_rgb.md) either lost at least one blast flag or produced no gain. [Pigment protection](protocol_optical.md), [local brightness](protocol_glare.md) and [component-level rejection](protocol_debris.md) were frozen separately before scoring each family. The [mirror check](protocol_mirror.md) added no new benefit, so inference does not need another network pass. Early RGB regressions (local) and brightness interventions (local) are visual diagnostics. The paired benchmark and sensitivity tables are one folder up under Benchmark.
