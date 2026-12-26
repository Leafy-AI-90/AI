# Rice photo expansion

Use [45 new visual outlines](../data/rice_expansion_outlines.csv) as proposals only. All human decisions remain pending. No model training or evaluation occurred. Original images and private review notes stay outside Git. Source ID mapping comes from [box orientation records](../data/rice_box_orientation.csv). Photos remain in original orientation. Polygon coordinates use 384 pixel views. No unmarked region implies healthy tissue.

[Box screening](../data/rice_expansion_screen.csv) covers 677 additional photos after project orientation and similarity filters. 45 have new partial labels, 557 have 1,938 box candidates only, and 75 are on hold. Screen used thumbnails to identify obvious placement errors. It does not confirm individual boundaries. [Normalized boxes](../data/rice_expansion_boxes.csv) include 45 boxes associated with new traces. Ignore these 45 when counting box only candidates. Box turns already applied. Class 0 corresponds to published Blast category. Keep all variants of each leaf together. Examples of similar screen indices include 0 and 1, 5 and 10, and 25, 43 and 45.

Private expansion package also contains 160 RiceSeg representative pairs from 1,440 files, 79 already matched by hash against rice_review.csv. RBNet preview has 5 train, 5 valid and 5 test pairs. Preserve existing exclusions and splits. Check full training and reserved manifests before inclusion. Baidu dataset was unavailable. No revised training count is claimed.

Bangladesh photos and original boxes by Mohammad Mehedi Hasan Munna et al., RiceLeafDiseaseBD v3, https://doi.org/10.17632/86s4jzj2m4.3 under CC BY 4.0 https://creativecommons.org/licenses/by/4.0/ . Changes include box coordinate corrections and visual outlines.
