# Leafy AI | Rice blast research archive

**Research snapshot · 28 December 2026 · Version 1**

[Latest comparison](Outputs/34_Benchmark/README.md) · [Grouped counts](Outputs/34_Benchmark/grouped_counts.csv) · [Study map](#study-map) · [Coverage](coverage.csv) · [Integrity manifest](MANIFEST.csv)

This branch collects the local SegFormer-B0 rice study, its review tools, and the earlier rice sensor fixture code. The study scores visible marks on rice leaves. A positive mask alone cannot establish disease identity or field performance. The existing GitHub [rice benchmark](https://github.com/Leafy-AI-90/AI/tree/f85ab7f54c27e84d9cb7673435127393de369558/bench) and [tap selection experiments](https://github.com/Leafy-AI-90/AI/tree/8a71edcd01d297b8a9d281530b4e6214233e82ad/bench) remain separate experiments.

## Decision record

The local study retained **A_filtered** for its default predictor. **Joint_veto** remained the reference for research comparisons. The later two-verifier filter removed alerts from 26 healthy-labelled photos, 22 of which contributed training data. The improvement weakened when the scored groups were excluded from training. These checks reuse a photo collection and do not estimate error in new field sessions.

| Evaluation on the same 894 photos | Healthy-labelled alerts out of 420 | Blast-labelled alerts out of 474 |
| --- | ---: | ---: |
| Joint_veto | 108 | 451 |
| Two-verifier filter, exploratory fit | 82 | 451 |
| Group partition 1 | 103 | 451 |
| Group partition 2 | 106 | 450 |
| Group partition 3 | 108 | 451 |

The [aggregate alert table](Outputs/34_Benchmark/alert_counts.csv) counts positive decisions by supplied photo label in the local screen. The [original audit script](Outputs/34_Benchmark/audit.py) documents the per-photo inputs. [Mask scores](Outputs/17_Multiscale/Benchmark/metrics.csv) use a separate evaluation set. The [selection file](Outputs/17_Multiscale/selected.json) preserves the default.

## Study map

| Stage | Records and code |
| --- | --- |
| 01–07 | [Early benchmark](Outputs/01_Report/Benchmark.md) · [Sources and attribution](Outputs/01_Report/Journals.md) · [Annotations](Outputs/03_Annotations/) · [Training and inference](Outputs/06_Code/) |
| 08–10 | [Small lesions](Outputs/08_Small_Lesions/) · [Reviewed labels](Outputs/09_Reviewed/) · [Second review](Outputs/10_Round2/) |
| 11–14 | [Suppression](Outputs/11_Suppression/) · [Augmentation](Outputs/12_Augmentation/) · [Hard negatives](Outputs/13_Hard_Negatives/) · [Encoder study](Outputs/14_Encoder/) |
| 15–17 | [Boundaries](Outputs/15_Boundaries/) · [Diagnosis](Outputs/16_Diagnosis/) · [Multiscale](Outputs/17_Multiscale/) · [Paired scores](Outputs/17_Multiscale/Benchmark/comparison.csv) |
| 18–21 | [Healthy photo review](Outputs/18_Healthy_Review/) · [Single leaves](Outputs/19_Single_Leaf/) · [Multiple leaves](Outputs/20_Multileaf/) · [Joint challenge](Outputs/21_Joint_Challenge/) |
| 22–25 | [False alarms](Outputs/22_FP_Review/) · [Examples](Outputs/23_Training_Examples/) · [Vetted training](Outputs/24_Vetted_Training/) · [Draft review](Outputs/25_Draft_Review/) |
| 26–27 | [Review builder](Outputs/26_Teammate_Handoff/) · [Review QA](Outputs/26_Teammate_QA/) · [Outline editor](Outputs/27_Editable_Review/) · [Package builder](Outputs/27_Editable_Package/) · [Editor QA](Outputs/27_Editable_QA/) |
| 28–30 | [Accuracy audit](Outputs/28_Accuracy_Audit/) · [Cache recovery](Outputs/29_Cache_Recovery/) · [Review import](Outputs/30_Review_Import/) |
| 31–34 | [Encoder trial](Outputs/31_Encoder_Trial/) · [Verifier trial](Outputs/32_Review_Trial/) · [Paired regions](Outputs/33_Pair_Trial/) · [Final comparison](Outputs/34_Benchmark/) |
| Additional work | [Preprocessing experiments](Outputs/Preprocessing_Study/) · [Rice fixture design source](Handoff/Rice_Sensor_Kit/) |

## Scope and verification

The inventory covered 18,217 paths under the local RicePilot, Outputs and Handoff/Rice_Sensor_Kit folders, excluding installed dependencies and Python bytecode. They represent 15,714 distinct SHA-256 values. The archive carries 673 of those paths. It preserves source and report layout, with references to unavailable local materials marked “local” in the Markdown copies. Git stores identical content once even where a script needs the same bytes under more than one path. [Coverage](coverage.csv) lists counts by section. A file can appear in multiple sections, so the distinct counts cannot be added together.

The full file ledger stays with the project owner. The private RicePilot bundle and its duplicate code stay local. Other local-only items include source photos and masks, third-party files, review exports, individual result records, scripts containing embedded trace data, generated previews, model weights, arrays, caches and fabrication exports. Historic source code may depend on these inputs. The source projects and datasets retain their own terms. See the [attribution ledger](Outputs/01_Report/Journals.md).

From this directory, run `python -B verify.py` with Python 3.11 or newer. The check reads the public manifest, verifies byte counts and SHA-256 digests, checks syntax without importing the archived training code, and cross-checks the two summary tables. The manifest excludes itself.

For a historical rerun, work in a fresh copy, reconstruct the original sibling directories, restore the authorized inputs and models from the local project, and follow the [run guide](Outputs/06_Code/README.md). Some historical commands write to their own experiment folders. No model was retrained or promoted during archiving.
