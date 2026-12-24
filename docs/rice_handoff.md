# Rice segmentation handoff

Use [training notes](rice_transfer.md) and [external source notes](datasets.md#external-rice-images) for background. Shared Rice_handoff.zip contains selected project code, model, photos, annotations and saved results for private research. Start with Rice_context.md inside that archive. Git excludes original photos and trained weights. Downloading repository source alone cannot restore those files.

## Check saved runs

Extract into a fresh directory outside any working tree. Use Python 3.12. From folder containing SHA256SUMS.txt run

```bash
python -m pip install -r requirements.txt
python scripts/rice_handoff.py
```

Runner verifies files against packaged checksums, rebuilds training selection and compares pixel counts on CPU. It does not train or run test inference. Only open trusted archives. Checkpoints load with weights_only enabled.

| Run | Records | Pooled IoU | Recall |
| --- | ---: | ---: | ---: |
| runs/rice_pyramid and runs/rice_compare | 25 | 62.00% | 74.62% |
| external/validation.csv | 14 | 38.83% | 41.31% |

Pyramid checkpoint SHA256 is `8de1ddd62638918490c95719a95697c283ad654acd70806d9e2d8c1b49b3b9d5`. See [replay code](../scripts/rice_handoff.py) and [validation procedure](datasets.md#validation-procedure). Use checksums before editing. Preserve original files in clean copy. When comparing changes, keep source splits fixed and record new outputs separately.

## Annotation work

Start with external/masks.csv and review only training candidates. Reserve validation and test groups. Test image bytes are deliberately absent from handoff. Check related views across groups and record exclusions. Central outlines in external/Drafts cover only one mark per crop. They do not supply complete masks. Collection metadata cannot establish spot diameter, diagnosis or independence between plants. Keep research data out of Git.
