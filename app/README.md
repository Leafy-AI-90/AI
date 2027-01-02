# Leafy AI

**Android reliability development branch.** The downloads below are earlier builds. This branch has no public release.

**[Download the leaf selection preview](https://leafy-ai-selection.workspace-249734.chatgpt.site/)** · Android 1.1.0 (4) · 64-bit Android 7 or newer

[Previous Android build](https://leafy-ai-android.workspace-249734.chatgpt.site/) · 1.0.0 (3)

Both APKs share an application ID and signing certificate. The preview updates the previous app in place. Back up original photos and export history first. Android may require uninstalling to downgrade, which removes local data. Neither APK includes trained models. This preview needs field validation with your own models.

## Development

This is a standalone Expo SDK 54 and React Native app for Android and iOS. **Expo Go cannot run it.** ONNX Runtime and Bluetooth require native modules. Use `expo-dev-client` with EAS Build for development. The preview APK runs independently without Metro, a sign-in or an internet connection.

## Field workflow

1. Tap the green scanner or **Camera**, or choose an image from **Library**. Use one rice leaf, even light and a steady frame. The Android system picker grants access only to the selected photo. iOS requests photo access when you choose the library.
2. Photos and thumbnails are saved locally. Use the **Models** badge or **Device → Analysis models** to install a leaf ZIP and a lesion ZIP independently. v1 lesion installations survive the upgrade. Reopen an unanalysed photo from History.
3. Tap inside the desired leaf. Inspect the green outline and tap again to change selection. If it includes another leaf, do not confirm. Use **Confirm and analyse** only when the visible mask is correct. The cyan overlay, opacity control, 8-connected count and area in original image pixels refer only to lesions inside that mask. Affected area is 100 × intersecting lesion pixels / visible selected leaf pixels. No extrapolation is made for hidden tissue. Cancelling keeps the photo. Previous whole-image results are preserved without an inferred percentage.
4. **History** is newest first. Tap a row to review it or delete it using the trash button. **Export CSV** opens the system share sheet for the entire table, with timestamps in UTC. Missing measurements are empty cells. Photos, masks and location data are excluded from the CSV. Choose a local destination to keep it offline. Removing the app removes its local history.
5. **Device → Connect** requests Bluetooth access and searches for an advertising ESP32 for up to 12 seconds. Android 11 and earlier require location permission and may need system location enabled for discovery. The app does not collect location. Confirm the provisional service and characteristic in `src/ble.ts` with the firmware team. Connection verifies both UUIDs. The AS7265x transport remains isolated in `src/ble.ts`. There is no readings protocol or simulated data.

This research tool measures model output and cannot confirm a disease diagnosis. The app uses no analytics or remote API. The release manifest removes Android INTERNET permission and disables Android app backup. System file pickers, OS backups and share destinations are controlled by the device owner. Scans are ordinary files and SQLite records in the app sandbox. Use a secured device.

## Build

Run commands **inside app/**. Use Node 22.18+ or 24, npm and a recent EAS CLI. Use JDK 17 and Android SDK 36 for local Android builds. The research environment is independent.

```sh
npm ci
npm run check
npm test
npx eas-cli build --platform android --profile development
npx eas-cli build --platform ios --profile development
npx expo start --dev-client
```

Sign in to your own Expo account and link a project when prompted. EAS is a hosted build service. Keep datasets, credentials and private weights out of the upload. Apple device builds require Apple signing and device registration. EAS development enables LEAFY_DEV=1 so the dev client can reach Metro. The phone's standalone preview does not need development network access.

```sh
npx eas-cli build --profile preview --platform android
```

For a local dev client, set LEAFY_DEV=1 before running `npx expo prebuild --clean` then `npx expo run:android` or `npx expo run:ios` on macOS. For a local release-style test APK, unset LEAFY_DEV and use the commands below. Clean prebuild replaces generated native folders, so keep changes in TypeScript or Expo configuration. Never distribute the default debug key as a production credential.

```sh
npx expo prebuild --clean --platform android
cd android
NODE_ENV=production ./gradlew :app:assembleRelease -PreactNativeArchitectures=arm64-v8a,x86_64
```

The build output is under `android/app/build/outputs/apk/release/`. The app uses the SDK 54 legacy bridge for the ONNX JSI helper and the matching slider. The Expo config registers the package and pins the Android runtime. Regenerate the native projects when changing native dependencies or permissions.

## Model package contract

Use any encoder and decoder that export a self-contained ONNX graph compatible with the bundled mobile CPU runtime. Package each separately with `python tools/package_model.py graph.onnx metadata.json output.zip`. The ZIP must use stored entries named `model.onnx` and `metadata.json`, under 32 MiB combined with metadata under 4096 bytes. Use trusted graphs only. Import checks names and loads the graph before switching the slot. Actual shape and probability checks run on the first photo. Keep previous ZIPs to restore a model if those checks fail.

For `leafy-rgb-v2`, provide the following JSON fields.

| Field | Meaning |
| --- | --- |
| format, role | `leafy-rgb-v2` and either `leaf` or `lesion` |
| version, trained, threshold | Version string, actual YYYY-MM-DD training date and validated probability cutoff strictly between 0 and 1 |
| size, mode | Square side 16–2048, default 256. Default `tiles` preserves native pixels with black right and bottom padding. `frame` stretches the entire photo to a square and restores the output to original resolution by nearest sampling. |
| input, output | Default `rgb` float32 [1,3,size,size] and `probability` float32 [1,1,size,size]. Include sigmoid or other calibration in the graph. |
| order, scale, mean, std | RGB or BGR, scalar default 1/255 (supply a JSON number), three means and three positive deviations in channel order. Default mean zero and std one. Formula is (byte × scale − mean) / std. |
| overlap, blend | Shared tile pixels per axis from zero (default) through 7/8 of size. Normalize sums with `uniform` (default) or separable `hann` weights floored at 0.001 per axis before inclusive thresholding. Frame requires zero overlap. |
| instances | Optional boolean for frame leaf graphs. Output [1,K,size,size] contains individual leaf probabilities. Select the highest scoring channel under the tap and retain all its visible regions. |
| click | Optional second input name for frame leaf graphs. Float32 [1,2] normalized x,y pixel centres from top left. A click-conditioned graph must return the selected leaf. |
| multiClick | Optional boolean, default false. With click and multiClick true the input becomes float32 [1,N,3], N from 1 to 16. Each row is normalized x, y, then 1 to include or 0 to exclude. Only enable it for graphs with this exact contract. |

Use **Include** or **Exclude**, then tap the photo. Instance models filter candidate channels by these constraints even without a prompt input. Scores within 0.05 of the best are ambiguous. **Restart** makes the next tap a new anchor. Single-click models keep their original input shape. A conflicting mask cannot be confirmed.

Unprompted single-channel leaf models use four-connectivity, reject diagonal joins and screen for forked sections, narrow joins or unusually broad components. This conservative geometry check can reject a valid curved blade. It cannot identify touching leaves with a continuous silhouette and no detectable seam. For those cases use individual masks or a trained click-conditioned graph. No lesion graph runs before confirmation. CSV appends visible pixel count, affected percent, leaf metadata and zero-based native tap coordinates. The exact indexed leaf PNG is retained at confirmation, even if lesion inference is later cancelled. History can toggle it separately from the lesion overlay. Previous scans without a saved mask are not reconstructed. The saved result includes the clipped lesion mask.

## Packages with several graphs

`leafy-rgb-v3` packages hold several ONNX graphs, up to 256 MB unpacked. Any ordinary ZIP works, stored or deflated. Import reads it in small chunks, checks free storage and CRC values, loads each graph once, then replaces the slot. v1 and v2 packages keep their original contract and 32 MiB limit.

Chat 95 archives import directly. Choose `MobileSAM95.zip` for the leaf slot and `Pair95.zip` for the lesion slot. The app recognises `encoder.onnx` with `decoder.onnx`, and uses only `LR_2027.onnx` from the pair. Import code accepted the original `Pair95.zip` in a desktop check. The original `MobileSAM95.zip` was not available for that check, so a rebuilt ZIP with the same two file names was used.

To add voting models, put the graphs in one ZIP with this `metadata.json`. A pixel counts when at least `votes` models mark it. Graphs take `rgb` [1,3,256,256] in 0 to 1 and return raw `logits` [1,1,256,256]. `threshold` is a logit cutoff per model.

```json
{
  "format": "leafy-rgb-v3",
  "role": "lesion",
  "version": "V4 vote",
  "votes": 2,
  "models": [
    { "file": "V4.onnx", "threshold": 5.5 },
    { "file": "V4_137.onnx", "threshold": 5.5 },
    { "file": "V4_2027.onnx", "threshold": 5.5 }
  ]
}
```

Add `"rescue": { "votes": 1, "models": [{ "file": "LR_2027.onnx", "threshold": 4 }] }` for a second model family. Its marks are closed, filled and added whole only when they sit more than 12 px from every agreed mark. On saved masks for 123 photos this step matched the desktop detector exactly.

`"trim": 0.4` drops the thin brown rim. Each mark keeps pixels at least 40% as far from surrounding leaf colour as its own core, and no mark is removed. `"pale": true` adds a notice when a large pale patch is seen inside the leaf. The notice never changes affected area. It is stored in history and in the last CSV column. Optional fields are `trained`, `size`, `overlap`, `minPixels`, `leafWidth` and `photoSize`. Defaults live in `src/pack.ts`.

The leaf step resizes the longest side to 1024 px, pads the rest, takes the best mask and fills enclosed holes before the outline appears. A second tap reuses the encoder result. Leaf graphs are released before the lesion scan. That scan reads only the box around the confirmed leaf and skips tiles outside it. Photos are analysed with a longest side of 1024 px, the scale used to check the lesion model. Only a leaf narrower than 137 px at that scale is analysed larger, up to original pixels.

**Untested on a real phone.** These packages have run only in desktop checks. Import, speed, memory use, camera and Bluetooth still need a phone test. On 5 development photos at 1024 × 1024 px, this code with LR ASPP 2027 gave the same affected area as the Chat 95 desktop run. These photos were used during development, so that result shows matching code and says nothing about accuracy on new leaves. Two photos enlarged to 12 MP changed affected area by at most 0.2 percentage points.

For a private test APK beside the released app, set `LEAFY_TEST=1` for both prebuild and Gradle. It installs as Leafy Test with ID `sg.leafyai.field.test`.

## Legacy v1 lesion checkpoint exporter

Use a trusted checkpoint from native-resolution training. The exporter mirrors the feature taps, ImageNet normalization, PixelUnshuffle and Pyramid head in the research branch at `b017ee0`. It accepts a raw Pyramid state dict or a dict with `decoder` and `encoder` keys. For a decoder alone it uses TorchVision MobileNetV3-Large IMAGENET1K_V2 features through index 15. This can download encoder weights **on the export computer**. For offline export, supply `--encoder /path/to/features.pt` containing the matching features[:16] state dict, or use the combined checkpoint.

Use Python 3.12 in a separate environment. Set the checkpoint path, actual model version, actual training date (YYYY-MM-DD) and validated probability threshold. The research branch uses 0.85 for one evaluation. Confirm the threshold for the final run.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r tools/requirements.txt
python tools/export_onnx.py "$CHECKPOINT" --out "$HOME/leafy-export" \
  --version "$VERSION" --trained "$TRAINED_DATE" --threshold "$THRESHOLD"
```

The script directly exports an opset 17 FP16 ONNX graph with float32 I/O, checks the graph and compares a deterministic input with the PyTorch output on CPU. It writes `model.onnx`, `metadata.json` and an uncompressed `leafy-model.zip`. Copy only that ZIP to the phone and select it in Leafy. No rebuild is required. Import only trusted files under 32 MiB. The model stays on the device across restarts. Earlier results retain their original version, training date and threshold.

The graph takes `rgb` in NCHW [1,3,256,256], RGB values in [0,1], and returns sigmoid `probability` [1,1,256,256]. The app decodes the original at native size, crops non-overlapping tiles, pads the right and bottom edges with black, and discards padding after prediction. Only the thumbnail is resized. ORT executes asynchronously on its native module queue. The app yields between tiles and periodically while counting components. A 4032 × 3024 input needs 192 tiles. The decoded image and binary result require memory proportional to image size. Test high-resolution captures on target phones.

Before research use, compare actual camera and library images against the training pipeline, including rotated photos, edge tiles, empty masks and joined lesions. Check FP16 differences near the threshold and verify results on the intended phones. Import and file format validation do not establish clinical or field accuracy.

## Android reliability checks

Use a fresh Android prebuild after changing native/LeafPixels.kt. The app config copies and registers the native module. It reads EXIF-oriented regions from private files and returns RGB bytes directly. Image display, normalized prompts, tap markers and stored masks use upright source coordinates. Frame models still resize according to their contract. iOS retains the Expo image path. On Android a downsampled preview also supplies the thumbnail. More than 75% near-black or near-white pixels or mean squared Laplacian below 18 blocks analysis and retains the photo with a warning. These are screening heuristics, not validated optical quality scores.

With overlap the two accumulated float bands occupy at most 8 × image width × tile side bytes. At 4032 × 3024 and 256 px this is 7.875 MiB instead of 93.02 MiB. Non-overlapping tiles bypass both bands. The byte masks, display textures, graph and native runtime still require memory. This calculation does not measure process RSS.

Run npm run check and npm test. For private gallery checks, extract the input JPEGs outside the repository and install Pillow on the test computer. The following command uses transient resized samples and degraded copies without modifying originals.

```sh
python tests/gallery_check.py "$GALLERY_DIR" | node --experimental-strip-types tests/gallery_check.mjs
```

For API 24/25 restart testing, use a disposable emulator. Install both packages, replace each independently, force-stop the app without clearing storage, disable networking and relaunch. Verify the same versions, history and mask toggles. Repeat after interrupting replacement. The installer validates staging, renames directories on the same filesystem, reopens the final location and preserves the previous slot for recovery. The v1 app may have already lost both copies. In that case reimport the original package. Never substitute a test graph for a trained model in field analysis.

## Repository boundaries

Keep this development work on `android-reliability-v1` in `app/`. Do not commit captures, datasets, checkpoints, model ZIPs, native build outputs or signing keys. No research build step is required to compile the app.
