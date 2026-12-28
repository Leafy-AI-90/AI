# Independent data audit and proposal verifier

**Keep the incumbent over this secondary verifier.** The conservative verifier tied the incumbent in the independent comparison (local) and screen counts (local). The reduction on training photos did not carry over. The separately trained neural hard-negative candidate is evaluated by the benchmark team.

## Data protection

Split checks (local) · [Input audit](data_audit.py) · [Prior healthy-source audit](../../12_Augmentation/Healthy/README.md)

- Matched every cached ID and image SHA-256 to 164 inherited fit records, 95 approved records and 132 source-labelled healthy photographs. Independently read all 391 training and 30 development image files and verified the SHA-256 values. Confirmed zero training hash intersection with 30 development, 48 segmentation evaluation, ten quarantined, 22 reserved test, 894 screen and 86 unique independent-source files. The last set includes 23 evaluation representatives. The reserved entries were checked through metadata only. The earlier 95 approvals include Rifat training images outside the 894 screen. No screen photos entered training.
- Checked group separation for the inherited split, integrity of both teacher caches, 512 mark and clear areas, zero mark–clear overlap and empty healthy masks. No held-out images or probabilities entered verifier training or threshold choice. File-level separation does not establish plant independence. Several collections use similar capture setups.
- Verified [equal component weights](trust.py) in the neural training cache against all 730 connected positive target regions, including 415 below 512 pixels and 80 at most 64 pixels at native resolution. Each region receives an equal part of its image's auxiliary positive term. The [neural objective](../Training/mine.py) also discourages reducing previously confident annotated positives. These terms provide incentives, not hard preservation guarantees.

## How many negative examples were available?

Projected alerts (local) · Native eligible pixels (local) · Exposure and mining checks (local) · [Replay script](log_check.py)

| Training source | Images | Native images with a trusted activation | Native trusted pixels at or above 0.90 | Raw 128 whole-photo alerts | Selected pixels per epoch |
|---|---:|---:|---:|---:|---:|
| Healthy | 132 | 69 | 24,739 | 31 | 345,972 |
| Brown spot | 93 | 5 | 2,968 | 4 | 4,792 |

Raw projected alerts require eight connected pixels at 0.90. The neural miner uses all pixels of source-labelled healthy photos and only marked brown-spot pixels. It excludes the other 1,359 native high-scoring pixels in brown-spot photos. The selected budget covers approximately the top 1% of each eligible image region, using the average of teacher and current student probability. It includes many easy pixels and repeated locations across epochs. Counts do not represent unique mistakes or unique lesions. Healthy labels remain provisional.

The log checker verifies all complete epochs listed in the linked CSV. Checks cover one exposure per training ID, 33 update indices, finite mean losses, snapshot SHA-256, 225 mining records, selection size, and the logged peak coordinate inside each brown-spot mask. Only peak coordinates are logged. The code masks ineligible pixels and asserts that all selected priorities are nonnegative. It is impossible to replay every selected coordinate from the compact logs. An earlier region touch disappearing on development is recorded separately from matched lesion loss in the protected benchmark.

## Secondary component verifier

[Protocol frozen before fitting](Protocol.md) · [Feature and inference code](verifier.py) · [Training code](fit_proposals.py) · Scores (local) · Frozen decision trees (local)

Fit 96 extremely randomized trees with maximum depth seven on training-only proposals. Features describe colour relative to surrounding blade pixels, brightness, gradients, nearby neutral background, green coverage and component shape. No image ID, coordinates, source or network confidence enter the feature vector. The 0.90 raw teacher supplies the components. Every eligible component touching a projected positive or a native component connected to a positive was protected. Unmarked portions of partially labelled positive images were ignored. For the secondary classifier only, the brown-spot class is an image-level non-blast label. This differs from the neural miner's restricted pixel masks.

Five deterministic folds grouped by photo gave 436 protected training proposals and 50 negatives. The lowest positive cross-fold score was 0.06090047. The locked cutoff was 0.01090047 after the 0.05 safety margin, below the cap of 0.40 and every fitted and development positive score. The verifier rejected only three of 50 negatives out of fold, versus 27 in sample. All 55 development positives and all five brown-spot development proposals were retained. Classifier scores are not calibrated disease probabilities.

Training and development replay (local) applied the frozen verifier to raw projected proposals and native closed masks without the upstream context and image vetoes. It preserved every touched positive target pixel at both resolutions. The count of in-sample healthy alerts fell from 31 to 14. Development brown-spot alerts stayed at two. Median component-processing time at 128 was 2.76 ms and the 95th percentile 12.30 ms on the local CPU, excluding segmentation inference. These are development checks. The final benchmark applies the verifier after A_filtered.

The verifier never adds pixels and leaves sub-eight-pixel components at 128 unchanged. At native resolution it removes a whole connected component only if a majority of its area maps to rejected proposals and none touches a retained proposal. The frozen inference hashes are f0afeb3c4a6547c286872d3b7663d34e608f46baab78ef02ceb18db986aaefc8 for verifier.py and 20aafb695fcd7f651ed0704f0fd7ee2186f6674f8e9741eb80c36153c8e051ac for frozen.json.
