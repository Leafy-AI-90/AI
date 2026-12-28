# Journal figure review for visible rice leaf blast

**14 polygons on five distinct published image panels, from three journals. Zero training or evaluation images accepted.** The polygons are approximate traces made by an AI assistant after inspecting each photograph and the resulting overlay. The original papers identify the disease at panel level. The authors did not supply or validate these pixel labels. The five panels do not establish five independent plants or sites.

| Journal and paper | Figure | Panels traced | Polygons | Decision |
|---|---|---:|---:|---|
| Frontiers in Plant Science, [Zhou et al. (2022)](https://doi.org/10.3389/fpls.2022.910878) | 1A chronic, 1B acute | 2 | 9 | Sharp field examples. Partial traces omit background leaves, ambiguous regions, some merged areas and yellow halos. |
| PeerJ Computer Science, [Li et al. (2023)](https://doi.org/10.7717/peerj-cs.1384) | 1A | 1 | 3 | Printed red boxes make the image unsuitable for unbiased measurement. Only three visible cores were traced. |
| Scientific Reports, [Liang et al. (2019)](https://doi.org/10.1038/s41598-019-38966-0) | 1a, column four in rows one and two | 2 | 2 | Each crop is 79 by 78 pixels, with soft edges and possible overlap with the Liang reference data. |
| Frontiers in Bioengineering and Biotechnology, [Lu et al. (2022)](https://doi.org/10.3389/fbioe.2022.855667) | 1A | 0 | 0 | Reviewed and withheld. Tiny markings lack clear boundaries. |
| Frontiers in Plant Science, Zhou et al. above | 4 | 0 | 0 | Heatmaps change the source colours. |
| Scientific Reports, [Pai et al. (2025)](https://doi.org/10.1038/s41598-025-13079-z) | 1a | 0 | 0 | Caption cites an external source. Excluded before image retrieval. |

## Reading the annotations

- Manifest (local) lists the five traced panels and three excluded records. It includes article titles, credits, DOI, licence evidence, image URLs, file hashes and pixel counts. Lower-resolution mirrors are retained only for provenance.
- Polygons (local) contains zero-based x and y coordinates in both panel and original figure space. The crop excludes the right and bottom edges. Two Frontiers previews were traced at half size, then coordinates doubled. All masks have the original crop dimensions.
- Panels (local) contain unretouched figure crops. Overlays (local) show cyan marks. Masks (local) are single-channel PNG files. **1 means a traced positive region and 255 means ignored. No pixel is labelled as a confirmed negative.** Never convert these masks using a greater-than-zero threshold. They cannot support full-image overlap, false-positive or severity estimates.
- Review (local) contains inspection previews. All five overlays were inspected for alignment. Rebuild script (local) uses Python and Pillow and checks mask dimensions and values. Each polygon covers one marked area, which can include adjoining symptoms. Polygon count is not a biological lesion count.
- Sources (local) and retrieval URLs (local) record the downloaded figures and article metadata. Adaptations consist of crops, resized review copies, traced polygons and coloured overlays. Original authors retain credit. The CC BY 4.0 terms are [here](https://creativecommons.org/licenses/by/4.0/). Zhou's article XML names CC BY without a version.

## Separate repository record

The PeerJ article links to a [Figshare archive](https://doi.org/10.6084/m9.figshare.21514515.v1) of 2,098,353,332 bytes. The versioned metadata (local) returns null licence fields. Only the metadata was downloaded. The article's licence was not assumed to cover that archive.

## Source credits

- Huiru Zhou, Jie Deng, Dingzhou Cai, Xuan Lv, Bo Ming Wu (2022). [Effects of Image Dataset Configuration on the Accuracy of Rice Disease Recognition Based on Convolution Neural Network](https://doi.org/10.3389/fpls.2022.910878). *Frontiers in Plant Science*. [CC BY](https://pmc.ncbi.nlm.nih.gov/articles/PMC9295741/).
- Ke Li, Xiao Li, Bingkai Liu, Chengxin Ge, Youhua Zhang, Li Chen, Abdel Hamid Soliman (2023). [Diagnosis and application of rice diseases based on deep learning](https://doi.org/10.7717/peerj-cs.1384). *PeerJ Computer Science*. [CC BY 4.0](https://pmc.ncbi.nlm.nih.gov/articles/PMC10280640/).
- Wan-jie Liang, Hong Zhang, Gu-feng Zhang, Hong-xin Cao (2019). [Rice Blast Disease Recognition Using a Deep Convolutional Neural Network](https://doi.org/10.1038/s41598-019-38966-0). *Scientific Reports*. [CC BY 4.0](https://pmc.ncbi.nlm.nih.gov/articles/PMC6393546/).
- Prameetha Pai, S Amutha, Seema Patil, T Shobha, Mustafa Basthikodi, B M Ahamed Shafeeq, Ananth Prabhu Gurpur (2025). [Deep learning-based automatic diagnosis of rice leaf diseases using ensemble CNN models](https://doi.org/10.1038/s41598-025-13079-z). *Scientific Reports*. [CC BY 4.0 article only, external figure excluded](https://pmc.ncbi.nlm.nih.gov/articles/PMC12307908/).
- Yang Lu, Jiaojiao Du, Pengfei Liu, Yong Zhang, Zhiqiang Hao (2022). [Image Classification and Recognition of Rice Diseases: A Hybrid DBN and Particle Swarm Optimization Algorithm](https://doi.org/10.3389/fbioe.2022.855667). *Frontiers in Bioengineering and Biotechnology*. [CC BY 4.0](https://www.frontiersin.org/journals/bioengineering-and-biotechnology/articles/10.3389/fbioe.2022.855667/full).
