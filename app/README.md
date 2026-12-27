# Leafy AI

**[Download Leafy AI for Android](https://leafy-ai-android.workspace-249734.chatgpt.site/)** · 52 MB · 64-bit Android 7 or newer

Tap **Download APK** and open `Leafy-AI.apk` from Downloads. No sign-in is needed. This preview saves photos offline. Lesion analysis requires a separately trained model.

## Development

This is a standalone Expo SDK 54 and React Native app for Android and iOS. **Expo Go cannot run it.** ONNX Runtime and Bluetooth require native modules. Use `expo-dev-client` with EAS Build for development. The preview APK runs independently without Metro, a sign-in or an internet connection.

## Field workflow

1. Tap the green scanner or **Camera**, or choose an image from **Library**. Use one rice leaf, even light and a steady frame. The Android system picker grants access only to the selected photo. iOS requests photo access when you choose the library.
2. Leafy saves a private copy of the photo and a thumbnail. Without a model, the result has empty measurements. Use **Device → Lesion model** or the badge on Scan to import a model. Return to the saved result and tap **Analyse photo**. Subsequent photos are analysed automatically. Cancelling inference keeps the original in History.
3. On an analysed result, toggle the cyan overlay or change its opacity. Count is the number of eight-connected foreground regions after stitching. Area is the total positive pixel count at source resolution. Touching lesions can merge. There is no minimum area filter or biological size estimate. Affected leaf area stays blank because no leaf segmentation is available.
4. **History** is newest first. Tap a row to review it or delete it using the trash button. **Export CSV** opens the system share sheet for the entire table, with timestamps in UTC. Missing measurements are empty cells. Photos, masks and location data are excluded from the CSV. Choose a local destination to keep it offline. Removing the app removes its local history.
5. **Device → Connect** requests Bluetooth access and searches for an advertising ESP32 for up to 12 seconds. Android 11 and earlier require location permission and may need system location enabled for discovery. The app does not collect location. Confirm the provisional service and characteristic in `src/ble.ts` with the firmware team. Connection verifies both UUIDs. There is no readings protocol or simulated data.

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

## Convert and install a checkpoint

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

## Repository boundaries

Keep app work on `app-v1` in `app/`. Do not commit captures, datasets, checkpoints, model ZIPs, native build outputs or signing keys. No research build step is required to compile the app.
