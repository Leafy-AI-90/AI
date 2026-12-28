# Rifat image review

I inspected 36 crops selected at evenly spaced positions among the 696 blast-labelled photos in [Rifat et al.](https://data.mendeley.com/datasets/vwv3nry3wr/1), CC BY 4.0. See [Hasan et al., Data in Brief](https://doi.org/10.1016/j.dib.2025.111977). The source has image labels only. The reviewed areas were selected using local colour contrast and traced from the displayed photographs. They are approximate visual labels without plant pathologist verification.

I drew a polygon within a visible spot and a small rectangle on nearby apparently clear tissue for 22 photos. I checked the overlays. Three marks have unclear boundaries, one file duplicates another record and three photos tripped a similarity check. Fifteen entered the full-coverage run. The other photos received no training weight.

- Inspection grid (local) and checked labels (local). Magenta covers a selected spot and cyan marks local clear tissue.
- Trace data (local) and crop origins (local). The originals are resized to 1,000 square. Polygon coordinates are relative to the 200-square review tile. Each training sample has a 400-square context window.
- Files in masks use 255 for the spot interior. Files in valid use 255 for reviewed pixels. Everywhere else is unknown. Never score an entire leaf from these small fragments.
- Accepted and excluded IDs (local) include the reason and similarity reference. [Selection code](../../06_Code/rifat.py) and tracing code (local) reproduce the annotations.
