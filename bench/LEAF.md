# Tap based leaf selection

[Open Colab notebook](https://colab.research.google.com/github/Leafy-AI-90/AI/blob/leaf-click-v1/bench/Leaf.ipynb)

## Research design

Each example uses one target instance, keyed by photo ID and spot number. Do not merge unrelated subjects into one target. Existing rice labels describe one selected blade per photograph. These data cannot establish whether two taps on adjacent rice blades isolate both correctly. Additional independent annotations of multiple visible blades per photo are needed. Shanghai labels refer to whole plants. They do not constitute choy sum blade labels.

The model is a compact convolutional encoder with skip connections, bilinear output and three spatial channels derived from squared distance to a tap. Train a matched fixed centre control. Both arms see the same RGB images, targets, flips, shuffle order and initial weights. Validation samples three reproducible interior taps from reference masks. These are simulated taps, not independent user input. Evaluate using identical tap identities across models. Keep all observations for one group together when estimating uncertainty. Compare each source separately. Test images from previously unseen field sessions are still needed.

Read ../leaf/SOURCES.md for label limitations. Experiments use unrotated originals and shared bench/common.py grouping. 24 former rice training images also occur in lesion holdout. Exclude all locked groups and all images without known lesion split assignments. This leaves 94 RiceBD and 63 Paddy Doctor training subjects plus 25 and 20 validation subjects respectively. Shanghai retains 725 training and 184 validation plant instances on 460 and 115 photographs. No lesion mask is used to train this selector.

## Running

Use Python 3.12, PyTorch, NumPy, SciPy, Pillow, ONNX and ONNX Runtime from repository root. Skip downloads where photos already exist. Use fresh output paths. Downloads need approximately 17 GB free space. RiceLeafDiseaseBD comes from Mendeley 86s4jzj2m4.3, Paddy Doctor from gouranshagarwal/paddy-disease on Kaggle, Shanghai from Mendeley 84z7hs67fm.1. The Paddy Doctor mirror differs from prior leaf experiments. Equivalence with IEEE release is unverified.

```
python bench/fetch.py rice bok
python bench/checks.py
python bench/leaf_click.py --photos photos --out runs/rice --export
python bench/leaf_click.py --photos photos --out runs/centre --control
python bench/leaf_click.py --photos Bok_Choy_Dataset/images --crop bok --out runs/bok --size 128 --epochs 3 --export
python bench/leaf_click.py --photos Bok_Choy_Dataset/images --crop bok --out runs/bokcentre --size 128 --epochs 3 --control
python bench/pack_leaf.py runs/rice
```

validation.json contains config and rows ordered by photo ID, instance ID, source, split, group, tap replicate, intersection pixels and union pixels. Input photos are stretched to square resolution. Masks use nearest neighbour sampling. Pixel counts refer to model resolution. Fixed threshold 0.5 is provisional. The notebook defaults to 12 epochs at 256 px for both crops. Reduced Shanghai pilot settings above are intended for CPU work.

## App testing

RiceTapPilot.zip targets leafy-rgb-v2 frame mode in app-leaf-selection. It accepts RGB floats in [0,1] and normalized pixel centre coordinates in x,y order. It outputs one probability plane. Export compares PyTorch with ONNX Runtime on two inputs. Packaging checks click response, shape, names and probability bounds. Only package rice tap models. This is a development build for testing selection, without validated severity or field claims. Use original photographs, verify visible extent, and reject merged or incomplete masks.

## Paired blade challenge

I traced two visible blades per photograph in six additional RiceLeafDiseaseBD training pool photographs. These are preview traces on 320 px views, mapped back to 1024 px native coordinates. I checked both outlines together and verified that no two raster masks share pixels. Treat these as provisional research annotations. All six photographs were absent from initial leaf training. These records remain separate from original labels.

```
python bench/switch.py runs/rice
python bench/refine.py --photos photos --base runs/rice --out runs/strong
python bench/refine.py --photos photos --base runs/rice --out runs/soft --lr .0003 --steps 120 --penalty .12
python bench/refine.py --photos photos --base runs/rice --out runs/wide --lr .0005 --steps 180 --penalty .15 --context
python bench/switch.py runs/wide
```

Each corrective update pairs two prompts on one photograph with four examples sampled from original training labels. The additional penalty averages foreground probability on the other blade. WideContext uses two dilated convolutions at the lowest resolution. Compare these as exploratory recipes because both update length and learning rate change. The last two photographs, blast_106 and blast_17, do not enter corrective updates. These were visually inspected and should not be used for independent evaluation.

In switch.png the left column shows the input. Middle and right columns show different red taps on that same photograph. Cyan displays model output. Magenta traces mark intended visible extent. Inspect omitted ends and selection of neighbouring blades. Do not infer field readiness from successful ONNX export.

## Pilot status

Both original and wide rice exports passed ONNX numerical checks and fed the app branch's TypeScript mask functions on four shared validation photographs. These were desktop integration checks. Android inference, camera behaviour, manual tap usability and severity remain unvalidated. The wider model can still omit ends, miss secondary blades and include neighbouring tissue. Reject those masks during testing.

Shanghai training used 128 px and three epochs for each arm after memory pressure. Rice used 256 px and twelve epochs for each initial arm. Development evaluation includes 45 selected rice blades and 184 Shanghai plants at three simulated taps each. Corrective variants ran separately. No original model file was replaced.
