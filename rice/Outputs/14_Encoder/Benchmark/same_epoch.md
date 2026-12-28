# Same-epoch checkpoint diagnostic

Set while the decoder-only arm was still training and before reviewing its evaluation results. If development selection chooses any decoder-only checkpoint other than epoch 2, also compare its saved epoch 2 against FT epoch 2, using the unchanged filtered and dual rules. Both checkpoints then represent exactly 66 updates and 890 presentations from the same source images, order and augmentation draws. Score without changing selection or the separate external evaluation. If both selections already match epoch 2 the primary comparison serves this purpose.
