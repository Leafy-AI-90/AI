# Local colour verifier

Primary research result at 0.25. The verifier cleared **3/11 reserved unanimous false alarms** but lost **9/451 prior blast alerts**. The [prespecified stricter cutoff](fallback.md) cleared 2/11 and lost 4/451. These sensitivity losses preclude promotion. A_filtered and joint_veto remain untouched.

| Cohort | Photos | joint_veto | Verifier | Stricter |
|---|---:|---:|---:|---:|
| Reserved, all triggers marked No lesion | 11 | 11 | 8 | 9 |
| Reserved, all marked Possible lesion | 5 | 5 | 3 | 5 |
| All Possible lesion only, diagnostic | 40 | 40 | 31 | 37 |
| Mixed reviews, diagnostic | 26 | 26 | 22 | 26 |
| All Unsure, diagnostic | 4 | 4 | 2 | 4 |
| Training, all No lesion | 26 | 26 | 18 | 22 |
| Rifat blast | 474 | 451 | 442 | 447 |
| Archive blast | 17 | 17 | 17 | 17 |
| Archive healthy | 11 | 3 | 3 | 3 |

Diagnostic rows overlap the reserved cohort. The 312 previously quiet healthy-labelled images stay quiet by construction. The 48 paired mask images retained identical masks at 128 and 512, including 7/52 and 6/67 tiny matches. The verifier can only remove entire alerts. It cannot add lesions. A photo label does not confirm the marked location.

## Training

[Training code](train.py) reads 46 approved component masks on 26 training photos, comprising 1,443 labelled 128-grid cells. Each region has a single negative target. A surrounding ring supplies colour context without additional targets. The positive replay comprises every component from 164 prior fit photos with dense or approved partial blast masks, checked against the Round 17 cache. There are 689 components including 378 under 512 cells and 69 at most 64 cells on the 512 grid. All 735 regions enter every full-batch update. No held-out, mixed, rejected or uncertain decision supplies a target.

The 20 trainable coefficients include a bias and 19 local colour and contrast features. A weighted mean and standard deviation fitted only on training data standardize the features. The score is a sigmoid output, without probability calibration. Positive terms have twice the aggregate loss weight of negatives. Weights scale by inverse square root of the number of regions in a photo. Tiny components get a factor of two and other small components a factor of 1.5 before class normalization. PyTorch Adam ran 120 steps at 0.04 with a 0.02 squared weight penalty. The terminal checkpoint (local) was reloaded and reproduced all training scores.

A veto requires the largest score among all filtered eight-connected triggers of at least eight pixels to fall below the threshold. Images with over 1,024 cells at A ≥ 0.90 or a context peak ≥ 0.97 are protected. The first candidate cutoff 0.25 already cleared at least four fit photos. The [secondary rule](fallback.md) was fixed before the first evaluation, using the same learned weights. Fit diagnostics (local) and training losses (local) describe training data only.

## Local reproduction

From this directory, run PowerShell in the existing project environment. Supply a fresh output PNG path.

~~~powershell
.\run.ps1 -Task predict -Image 'C:\path\leaf.jpg' -Output 'C:\path\mask.png' -Grid 512
.\run.ps1 -Task predict -Conservative -Image 'C:\path\leaf.jpg' -Output 'C:\path\stricter.png' -Grid 128
~~~

For a separate reproduction, copy the Python files, run.ps1 and fallback.md to a fresh sibling folder. Run `.\run.ps1 -Task train`, then `.\run.ps1 -Task score`, then `.\run.ps1 -Task fallback` there. Training refuses an existing checkpoint. Scoring rewrites its own derived results. Preserve the prior source tree, environment and probability caches. Reusing the previously screened photos limits generalization.

Model lock (local) · Scoring hashes (local) · Paired summaries (local) · Changed IDs (local) · Target identities (local) · Stricter results (local)
