# Lost blast alerts | Visual audit

**All 15 photos had prior alerts and at least one visible, distinct candidate mark.** On 12 photos an original trigger reached a distinct mark. On two the only trigger missed the mark, and on one the only trigger covered ambiguous edge colour. The eight candidate rules removed 37 alerts across these 15 photos. Each loss was a recorded whole-photo veto following a positive A_filtered and joint_veto decision.

These are AI-assisted visual drafts from a set selected for lost alerts. The source class describes the photo. Visible streaks, spots and discoloured margins have several possible causes. Neither the class nor these outlines establish a diagnosis, a complete lesion inventory or a screening error rate. No training, rule changes or original review edits were made.

## What was missed

The original 19 regions include **14 clear overlaps, one partial overlap, two uncertain regions and two misses**. Of 45 traced marks, 33 were visually distinct and 12 tentative. The original masks completely missed 17 distinct marks on seven photos. Four of those photos also had a clear hit elsewhere on the blade. Ten additional tentative marks lay outside every trigger.

- Rifat0204 (local) fired on a continuous pale vein. Its dark spindle near (405, 1084) sits below and to the right.
- Rifat0696 (local) fired at a rounded object at the bottom of the image. A vertical brown streak near (311, 401) lies above it.
- Rifat0198 (local) fired on a blurred brown margin near the tip. The distinct lower-right spindle had zero trigger coverage. Rifat0133 (local) also has one uncertain cropped edge trigger, plus a second trigger on a distinct mark.
- Rifat0295 (local) demonstrates why coverage in both directions matters. A long streak occupies 87% of R01, yet R01 covers just 34% of that streak. Conversely, the broad Rifat0353 (local) trigger encloses the whole lower mark, which occupies only 7.5% of the trigger.
- Rifat0665 (local) has two separate streaks under one trigger. A region count therefore cannot substitute for a lesion count.

## Which rules removed which alerts

The columns partition vetoed photos according to the best original trigger on that photo. Each row counts a rule independently. Conservative reuses Training scores with a tighter cutoff. The seven vetoes on Rifat0166 represent six distinct methods. The audit verifies each veto against the saved reason and its applied cutoff in rule_audit.csv (local). The scores have different meanings across rules.

| Locked rule | Cutoff | Lost | Clear hit | Only uncertain | Only miss |
|---|---:|---:|---:|---:|---:|
| [Training](../../24_Vetted_Training/Training/README.md) | 0.25 | 9 | 6 | 1 | 2 |
| [Conservative](../../24_Vetted_Training/Training/fallback.md) | 0.10 | 4 | 2 | 1 | 1 |
| Edge (local) | 0.10 | 3 | 3 | 0 | 0 |
| [Shape](../../24_Vetted_Training/Shape/README.md) | 0.22 | 4 | 4 | 0 | 0 |
| [Context](../../24_Vetted_Training/Context/README.md) | 0.45 | 2 | 1 | 1 | 0 |
| [Safe](../../24_Vetted_Training/Safe/README.md) | 1.0 | 6 | 5 | 1 | 0 |
| [Global](../../24_Vetted_Training/Global/README.md) | 0.02 | 6 | 6 | 0 | 0 |
| [Deep](../../24_Vetted_Training/Deep/README.md) | 0.085535731 | 3 | 0 | 1 | 2 |
| **Rule decisions** | | **37** | **27** | **5** | **5** |

Every loss had a score below cutoff and passed the rule's veto eligibility checks. Training, Conservative, Edge, Shape, Context and Deep require every active proposal to pass. Safe uses the highest normalized risk across its checks. Global uses a whole-photo score. The Edge photo lock supersedes its initial training diagnostic. The recorded photo score and reason show the decision path. They cannot establish which pixels caused a low score.

All three Deep losses occurred on the three photos with only missed or ambiguous original triggers. The four Shape losses all had clear margin hits. The six Global losses all had a clear hit, including the long spindle on Rifat0312. A rule that suppresses an off-target trigger can still remove the only photo alert despite visible evidence elsewhere.

## Photo index

Each sheet pairs clean detail crops with overlays. Pink outlines the frozen trigger. Cyan marks a distinct draft and amber a tentative one. P numbers follow the polygon array order. The last column counts distinct marks completely outside all triggers.

| Sheet | Original triggers in order | Distinct outside |
|---|---|---:|
| Rifat0166 (local) | Overlap | 2 |
| Rifat0198 (local) | Unsure | 1 |
| Rifat0316 (local) | Overlap | 1 |
| Rifat0402 (local) | Overlap | 0 |
| Rifat0204 (local) | Miss | 1 |
| Rifat0218 (local) | Overlap, overlap | 0 |
| Rifat0300 (local) | Overlap, overlap | 0 |
| Rifat0572 (local) | Overlap | 0 |
| Rifat0696 (local) | Miss | 1 |
| Rifat0133 (local) | Unsure, overlap | 8 |
| Rifat0295 (local) | Partial, overlap | 3 |
| Rifat0312 (local) | Overlap | 0 |
| Rifat0353 (local) | Overlap | 0 |
| Rifat0419 (local) | Overlap | 0 |
| Rifat0665 (local) | Overlap | 0 |

## Measurement and reproduction

All 15 original photos (local), 19 marked regions (local) and 15 generated review sheets were visually inspected. drafts.json (local) contains zero-based [x,y] vertices in EXIF-oriented original pixels, plus observations and loss reasons. photos.csv (local) lists summary findings, hashes and individual loss details. Confidence refers to visible marks at photo level. polygons.csv (local) distinguishes tentative marks individually. triggers.csv (local) records the original mask assessments.

The script projects the exact binary 128-grid masks to the oriented image size by nearest-neighbour sampling and fills each polygon using Pillow. Draft coverage divides intersection by polygon pixels. Trigger fraction divides intersection by trigger pixels. A clear hit follows the main part of a distinct mark. Partial denotes the short segment on Rifat0295. Unsure indicates uncertain visual evidence despite geometric intersection. Pixel fractions depend on rasterization, particularly for tiny marks.

audit.py (local) regenerates the tables, JSON and review sheets from visual_notes.json (local), the review queue and saved decision logs. It checks all eight sets of 474 blast-labelled screen rows, the 451 prior alerts per rule, loss identities, available score and lock digests, source hashes and dimensions, proposal areas, mask unions and polygon bounds. The original score files are relative to Outputs/24_Vetted_Training. Run from the project root with the project Python environment and Windows Arial fonts.

```powershell
$env:PYTHONPATH = 'RicePilot/Training/.deps'
.\PostTraining\.venv\Scripts\python.exe -B .\Outputs\25_Draft_Review\Blast\audit.py
```
