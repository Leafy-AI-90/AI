# Independent encoder review

**Retain A_filtered.** The predeclared FT_dual (local) kept every previous blast flag and small match, including two tiny matches on each grid. It failed to reduce healthy alerts or improve either small count. Unmatched regions at 512 rose from 136 to 142, above the [release limit](../Benchmark/protocol.md). Both configurations had zero unmatched singleton pixels.

The recovery rule added ten pixels at 128, two inside marked blast regions. At 512 it added 81 pixels, 52 inside marked blast regions. It removed no mask pixels. The resulting four and six additional components respectively did not produce any new matches at IoU ≥ 0.50. A higher 512 pooled IoU therefore did not translate into more matched lesions.

## Paired results

Each cell shows the count followed by **prior identities lost / new identities gained** relative to A_filtered. Small components at the two resolutions are distinct sets.

| Configuration | Healthy of 420 | Blast of 474 | Small of 116 at 128 | Small of 133 at 512 |
|---|---:|---:|---:|---:|
| A_filtered | 115 | 452 | 27 | 23 |
| FT_dual | 115 (0/0) | 452 (0/0) | 27 (0/0) | 23 (0/0) |
| FT_filtered | 113 (2/0) | 451 (1/0) | 26 (2/1) | 23 (0/0) |
| Control filtered, epoch 1 | 121 (0/6) | 453 (0/1) | 26 (2/1) | 23 (0/0) |
| Control filtered, epoch 2 | 120 (0/5) | 453 (0/1) | 26 (2/1) | 23 (0/0) |
| FTplus_dual | 115 (0/0) | 452 (0/0) | 27 (0/0) | 23 (0/0) |
| FTplus_filtered | 113 (2/0) | 451 (1/0) | 25 (2/0) | 24 (0/1) |
| Controlplus filtered | 120 (0/5) | 453 (0/1) | 26 (2/1) | 23 (0/0) |

The direct filtered replacement removed healthy flags Healthy0290 and Healthy0545 along with blast flag Rifat0198. At 128 it lost PS78 region 3 and PS81 region 5 and gained Blast/BLAST2_031.JPG region 2. See individual photo records (local) and small target records (local).

FTplus_filtered (local) gained PS79 region 12 at 512 relative to A_filtered. It retained the same three photo losses and two 128-grid losses as FT_filtered without the new 128 match. The same-epoch control (local) is separate from checkpoint selection and the historical comparison.

## Training evidence

- The [primary evaluation protocol](../Benchmark/protocol.md) predates training. The [training protocol](../Training/protocol.md) was recorded before the first checkpoint. Only FT_dual can replace A_filtered.
- Both main arms completed 99 updates. Their exposure logs match byte for byte, including 1,335 distinct transformed input hashes. Replayed the augmentation draws for every logged ID. Verified that the code applies the same geometric transform to supervised images, masks, component weights and frozen teacher maps.
- Compared tensor bytes and values for all three checkpoints per arm. All four encoder stages changed after each FT epoch. The number of encoder tensors changing from the preceding state was 192, 191 and 187 respectively. No control encoder tensor changed. All 23 decoder tensors changed in each arm after each epoch.
- Recalculated all selection scores from logged development metrics. FT selected epoch 2 (local), with all nine previous small matches and 13 alerts retained. Control (local) selected epoch 1 on an exact tie with epoch 2. The primary comparison therefore uses 66 versus 33 updates. The separate [same-epoch diagnostic](../Benchmark/same_epoch.md) compares 66 updates in both arms.
- The continuations started from those selected checkpoints. Both logged identical 477-row exposure files for the extra pass. All 192 encoder tensors changed in FTplus and zero changed in controlplus. All 23 decoder tensors changed in both. Training replay (local) confirms 558 healthy views in the first stage and 218 in the second. Added data, a fresh augmentation seed and another epoch are inseparable in this comparison.
- Verified the 445 main originals and 32 additional field photographs (local) against their source hashes. The main set includes 54 previously unused RiceLeafBD files (local). All 1,567 hashes were distinct across the 477 training files, 30 development, 48 mask evaluation, 894 screen, ten quarantine, 22 sealed and 86 independent healthy files. Checked sealed entries through metadata only. File hashes cannot establish plant independence. Healthy labels are provisional and the evaluation sets have been reused.

## Verification method

The [read-only checker](recheck.py) loads the saved tensor bytes and training logs without importing the training or scoring implementation. It compares the 894 photo identities and eight-pixel flags with the recorded component sizes and prior flags, and reconstructs raw flags from the probability maps. It rescores saved segmentation masks against the archive using eight-neighbor connectivity, maximum summed IoU matching and a 0.50 cutoff. It checks every previous small and tiny identity, both blast IoUs, native fragment counts and selection criteria.

Verified 22 configurations (local) and both separate epoch 2 diagnostics. None satisfied even the partial improvement criteria. The combined table (local) retains all 103 earlier configurations and adds 20. The selection file (local) and evaluation protocol hashes match the release record (local).

Each configuration recorded zero alerts on the 23 external healthy representatives (local). This reused set contains no blast cases.

