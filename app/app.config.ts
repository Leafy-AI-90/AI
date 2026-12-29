import { copyFileSync } from "node:fs";
import { join } from "node:path";
import type { ExpoConfig, ConfigContext } from "expo/config";
import {
  withProjectBuildGradle,
  withMainApplication,
  withAppBuildGradle,
} from "expo/config-plugins";

export default ({ config }: ConfigContext): ExpoConfig => {
  const app = config as ExpoConfig;
  if (process.env.LEAFY_DEV !== "1") {
    app.android!.blockedPermissions!.push("android.permission.INTERNET");
  }
  // Restrict packaged prebuilt libraries to the same ABIs as the native bridge.
  withAppBuildGradle(app, (mod) => {
    const marker = "defaultConfig {";
    const constraint =
      'ndk { abiFilters(*project.property("reactNativeArchitectures").split(",")) }';
    if (!mod.modResults.contents.includes(constraint)) {
      mod.modResults.contents = mod.modResults.contents.replace(
        marker,
        marker + "\n        " + constraint,
      );
    }
    return mod;
  });
  // Expo treats the binding as a legacy unimodule, skipping RN package registration.
  withMainApplication(app, (mod) => {
    const marker = "PackageList(this).packages.apply {";
    const root = mod.modRequest.projectRoot;
    copyFileSync(
      join(root, "native/LeafPixels.kt"),
      join(root, "android/app/src/main/java/sg/leafyai/field/LeafPixels.kt"),
    );
    if (!mod.modResults.contents.includes("add(LeafPixelsPackage())"))
      mod.modResults.contents = mod.modResults.contents.replace(
        marker,
        marker + "\n              add(LeafPixelsPackage())",
      );
    const pkg = "ai.onnxruntime.reactnative.OnnxruntimePackage";
    if (!mod.modResults.contents.includes(marker))
      throw Error("Missing Android package list");
    if (!mod.modResults.contents.includes(pkg)) {
      mod.modResults.contents = mod.modResults.contents.replace(
        marker,
        marker +
          "\n              if (none { it is " +
          pkg +
          " }) add(" +
          pkg +
          "())",
      );
    }
    return mod;
  });
  // Upstream RN binding requests latest.integration. Keep it paired with the JS runtime.
  return withProjectBuildGradle(app, (mod) => {
    if (
      mod.modResults.contents.includes(
        "com.microsoft.onnxruntime:onnxruntime-android:1.23.2",
      )
    )
      return mod;
    mod.modResults.contents += `
allprojects {
  configurations.configureEach {
    resolutionStrategy.force "com.microsoft.onnxruntime:onnxruntime-android:1.23.2"
  }
}
`;
    return mod;
  });
};
