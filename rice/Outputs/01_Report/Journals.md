# What was annotated

25 December 2026 · Visible marks on rice leaves · Research only

| Journal | Original material examined | New annotations | Training use |
|---|---|---:|---|
| [Data in Brief](https://doi.org/10.1016/j.dib.2025.111977) | Hasan et al. (2025), photographs from the associated [Rifat et al. collection](https://data.mendeley.com/datasets/vwv3nry3wr/1) | 22 photos | 15 partial masks accepted. Seven withheld. |
| [Frontiers in Plant Science](https://pmc.ncbi.nlm.nih.gov/articles/PMC9295741/) | Zhou et al. (2022), Figure 1A and 1B | 2 panels, 9 polygons | Review only. Partial field traces. |
| [PeerJ Computer Science](https://peerj.com/articles/cs-1384/) | Li et al. (2023), Figure 1A | 1 panel, 3 polygons | Review only. Printed detection boxes. |
| [Scientific Reports](https://doi.org/10.1038/s41598-019-38966-0) | Liang et al. (2019), Figure 1a | 2 panels, 2 polygons | Review only. Small crops and possible repeats. |

The first row uses the article's data deposit. The other three rows are actual paper figures. All new traces were made by AI from visual inspection. The journal authors did not review our masks. None of the five figure panels entered training, model selection or evaluation. [Figure records and exclusions](../03_Annotations/JournalFigures/REPORT.md) include attribution and source URLs.

## Other collections

- [Hasan et al.](https://data.mendeley.com/datasets/hx6f852hw4/2) contributed 45 new partial traces. [RiceLeafDiseaseBD](https://data.mendeley.com/datasets/86s4jzj2m4/3) contributed 35. Those are data deposits. [Chaudhari](https://data.mendeley.com/datasets/z4hx2v3ywc/2) provided wide views without enough detail for this pass.
- [Sethy et al.](https://data.mendeley.com/datasets/fwcj7stb8r/1), linked to [Computers and Electronics in Agriculture](https://doi.org/10.1016/j.compag.2020.105527), supplied the underlying photos for [RiceSeg](https://data.mendeley.com/datasets/92jc6w6mcy/1). The 1,440 restored blast pairs are already in the source index, with only 79 pre-existing similarity groups. They contribute no newly drawn labels here. The original training and evaluation subsets remain fixed.
- [RiceLeafBD](https://data.mendeley.com/datasets/sjkptpgv79/1) is a different deposit from RiceLeafDiseaseBD. The 720 files in its Blast folder disagree with the stated 339. Source ledger (local) records the hold, terms and credits.

## What was downloaded

The bulk pass transferred about 446 MB from public repositories. It extracted 3,459 photos and 1,440 corresponding mask files across the four downloads. The 3,459 photos comprise 1,440 indexed Sethy entries, 720 RiceLeafBD files and 1,299 original-folder photos linked to Data in Brief. These counts exclude paper figures. The 1,299 include 696 labelled blast and 603 labelled healthy. After exact deduplication and removing an identical photograph under opposing labels, 673 and 595 remain. The file pair RB_361.jpg and HL_56.jpg is excluded. Source labels and distinct file hashes do not establish independent plants.

[Acquisition log](../02_Sources/JournalData/REPORT.md) · Photo inventory (local) · Conflict decisions (local) · Full pairing (local)

## Rights

The journal figure records include original attribution, licence evidence and trace coordinates. Preserve the separate licence and credit for each source. New masks are local derivatives. PlantSeg material in the inherited model has noncommercial restrictions. The project has no clearance for redistribution or commercial deployment.
