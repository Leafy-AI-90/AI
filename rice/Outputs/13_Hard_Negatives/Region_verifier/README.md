# Frozen encoder features for rejecting false alerts

**Rejected.** The exploratory verifier removed 10 of 115 healthy-labelled alerts but also lost five of 452 previous blast-labelled alerts. All 48 annotated photos retained every baseline pixel on both grids. The primary result and A_filtered default are unchanged.

## Independent results

| Measure | A_filtered | Regional verifier |
|---|---:|---:|
| Healthy-labelled alerts | 115 / 420 | 105 / 420 |
| Blast-labelled alerts | 452 / 474 | 447 / 474 |
| Small reference matches, 128 | 27 / 116 | 27 / 116 |
| Small reference matches, 512 | 23 / 133 | 23 / 133 |
| Tiny reference matches, 128 and 512 | 2 / 52 and 2 / 67 | 2 / 52 and 2 / 67 |
| Unmatched predictions on blast masks, 512 | 136 | 136 |
| Single-pixel unmatched predictions, 512 | 0 | 0 |

Blast-labelled photos **Rifat0047, Rifat0133, Rifat0198, Rifat0208 and Rifat0696** lost their entire prediction. These are image-level labels, so the screen cannot identify which of those predictions localized disease. The classifier leaves all components of a retained photo unchanged. It cannot rescue prior misses. On the mask comparison 153 of 220 reference regions at 128 and 176 of 239 at 512 still lacked a match at 0.50 IoU. That includes 89 and 110 missed small references, respectively. All matched identities and pixels were preserved. The 894-photo screen and 48-image segmentation benchmark were reused after the main experiment. No additional external validation was used for this follow-up.

Decision row (local) · Screen by ID (local) · Small region identities (local) · Independent pixel comparison (local) · [Scoring code](../Benchmark/regional13.py)

## What the verifier learned

The [protocol](Protocol.md) uses 1,024 values per candidate from the four frozen SegFormer levels. It combines mean activations inside each proposal with their difference from a two-to-five-pixel surrounding band. A regularized logistic classifier sees only these activations. Training labels use a projected positive mark or a mark touching the same 512 component after closing. This native closing accounts for the difference from the separate audit verifier's 436 positive proposals. The 440 positive examples here comprise 340 dense and 100 approved proposals. Of 50 negatives, 41 were on Islam healthy-labelled photos and nine on RiceSeg brown-spot photos. No unmarked region on a positive photo was used as negative evidence. The 194 ambiguous training proposals have target −1 and contribute only to photo-level safety checks.

Five training folds hold out whole image groups for the classifier. The underlying frozen detector had already seen training data. Calibration used raw A alerts before frame guards and before detached-component removal. Counts below concern those raw alerts, which differ from A_filtered. The 30 development images include no healthy-labelled photos. All healthy training examples come from one source. Acquisition cues in the embeddings may therefore be confounded with health status despite the absence of explicit metadata.

| Calibration set | Photos with raw alerts | Removed in grouped training or development | Removed by full fit |
|---|---:|---:|---:|
| Train, dense blast | 70 | 0 | 0 |
| Train, partially approved | 93 | 0 | 0 |
| Train, healthy | 31 | 25 | 31 |
| Train, brown spot | 4 | 0 | 4 |
| Development, blast | 13 | 0 | 0 |
| Development, brown spot | 2 | 0 | 0 |

The protected quantity is the highest score on each alerting positive photo, including two approved photos without a proposal touching a mark. Its lowest observed value was 0.7013. The predeclared cap fixed the cutoff at **0.35**. Six of 440 marked training proposals in grouped predictions and two of 55 marked development proposals scored below the cutoff. All survived because another candidate on the same photo scored higher. This safeguard applies to the observed calibration photos. A new photo loses all predictions if A_filtered alerts and every raw alert proposal scores below cutoff.

Source checks (local) · Photo scores (local) · Component scores (local) · Hashes recorded before scoring (local) · Frozen parameters (local) · [Inference rule](regional.py)

## Reproduction

From the Leafy AI project root in PowerShell, the explicit experimental predictor reads both existing reference weights, reuses activations during the 512 forward pass and writes an unused PNG. The default decoder handles native images. For the historical photo screen use `--decode screen --grid 128`.

```powershell
$py = ".\PostTraining\.venv\Scripts\python.exe"
$env:PYTHONPATH = "$pwd\RicePilot\Training;$pwd\RicePilot\Training\.deps"
$env:OPENBLAS_NUM_THREADS = "1"
$env:HF_HUB_OFFLINE = "1"
$env:PYTHONDONTWRITEBYTECODE = "1"
$dir = ".\Outputs\13_Hard_Negatives\Region_verifier"
& $py "$dir\region_live.py" ".\leaf.jpg" ".\regional-mask.png" --grid 512
```

[Smoke checks](smoke.py) on three training photos exercised retention, an earlier guard failure and a new rejection on both grids. Recorded output (local) contains the six results. The [fit script](fit.py) uses the original local environment with scikit-learn 1.8.0, the [training cache](../Training/README.md), the source manifests and the development masks from Rice_handoff.zip. For reproduction copy only fit.py, regional.py and Protocol.md into a fresh sibling directory under 13_Hard_Negatives and run that copy of fit.py with the same interpreter and environment. It refuses to replace a locked run. The frozen inference path does not require this cache or any reference masks.
