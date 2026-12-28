# Shape verifier

**Rejected for use.** This experiment removed four existing alerts on Blast-labeled photos and one on a photo whose false-positive designation was rejected. The threshold and weights remain unchanged after scoring.

## Paired comparison

All counts use the same photos before and after applying Shape to joint_veto. See summary.csv, changes.csv, retention.csv and scored.json.

| Cohort | Photos | Baseline alerts | Shape alerts |
| --- | ---: | ---: | ---: |
| Approved false alerts, reserved | 11 | 11 | 9 |
| Other reserved alerts, hold, mixed or rejected | 15 | 15 | 15 |
| Blast screen | 474 | 451 | 447 |
| Excluded rejected false alerts | 35 | 35 | 34 |
| Benchmark Blast | 30 | 28 | 28 |
| Archive Blast | 17 | 17 | 17 |
| Approved false alerts used to train | 26 | 26 | 21 |

The two reserved removals were Healthy0277 and Healthy0555. The lost Blast alerts were Rifat0166, Rifat0218, Rifat0300 and Rifat0316. Healthy0367 was the excluded reject_fp removal. Photo labels do not establish whether the detected pixels contained a lesion.

The benchmark masks were unchanged. At 128, both runs matched 80/220 targets, including 39/116 small and 7/52 tiny. At 512, both matched 73/239 targets, including 33/133 small and 6/67 tiny. Small and tiny overlap.

## Method

Training used only the 46 approved masks on 26 training photos and 689 lesion components on 164 original fit photos. Positive masks were pooled to occupied 128-grid cells, expanding very small masks to eight cells to approximate minimum-size proposals. These synthetic shapes can differ from the actual model responses.

The 23-parameter logistic verifier measures elongation, width, pigment variation and opposing transverse color profiles. Every retained component must be narrow and have a consistent neutral flank opposite green tissue. The entire photo is protected on strong context, excessive support or coherent pigmentation beyond fixed limits. Every component must score below the locked 0.22 cutoff. Geometry and profile checks alone protected all 689 simulated training lesions. The fit simulation did not guarantee retention on real proposals.

## Research replay

Run from the Shape folder in the original workspace. Scoring verifies the lock and regenerates comparison files. Prediction writes to a fresh PNG path. The model was never deployed.

~~~powershell
./run.ps1 -Task score
./run.ps1 -Task predict -Image <source.jpg> -Output <fresh.png> -Grid 128
~~~

The inference smoke test on training photo Healthy0135 cleared all three regions, yielding fit_0135.png. To repeat the fit, copy run.ps1, score.py, train.py, verifier.py and predict24.py into a fresh sibling folder and execute ./run.ps1 -Task train there. Training refuses to replace a locked model.
