import React, { useState } from "react";
import {
  View,
  ScrollView,
  Pressable,
  ActivityIndicator,
  Alert,
  Platform,
} from "react-native";
import { Button, Header, T, Icon, s, muted, mint } from "./ui";
import { sensor } from "./ble";
import type { Model } from "./model";
import { getDocumentAsync } from "expo-document-picker";
import { File } from "expo-file-system";
import { installModel } from "./model";

export function useSensor() {
  const [device, setDevice] = useState<string | null>(null),
    [searching, setSearching] = useState(false);
  const [note, setNote] = useState("");
  async function toggle() {
    if (device) {
      await sensor.disconnect();
      setDevice(null);
      return;
    }
    if (searching) return;
    setNote("");
    setSearching(true);
    try {
      setDevice(
        await sensor.connect(() => {
          setDevice(null);
          setNote("Connection lost.");
        }),
      );
    } catch (e) {
      setNote(e instanceof Error ? e.message : "Unable to connect.");
    } finally {
      setSearching(false);
    }
  }
  function connect() {
    if (Platform.OS === "android" && Number(Platform.Version) < 31 && !device) {
      Alert.alert(
        "Search for a sensor",
        "This Android version requires location permission for Bluetooth scans. Leafy does not read your location.",
        [{ text: "Cancel" }, { text: "Continue", onPress: toggle }],
      );
    } else void toggle();
  }
  return { device, note, searching, connect };
}

export function DevicePage({
  ble,
  model,
  open,
}: {
  ble: ReturnType<typeof useSensor>;
  model: Model | null;
  open: () => void;
}) {
  const { device, note, searching, connect } = ble;
  return (
    <ScrollView contentContainerStyle={s.page}>
      <Header title="Device" />
      <View style={[s.flex, s.center, { gap: 10, paddingVertical: 24 }]}>
        <View
          style={[
            s.center,
            {
              width: 138,
              height: 138,
              borderRadius: 69,
              borderWidth: 1,
              borderColor: "#1a3826",
              backgroundColor: "#08170e",
              marginBottom: 14,
            },
          ]}
        >
          <View
            style={[
              s.center,
              {
                width: 102,
                height: 102,
                borderRadius: 51,
                borderWidth: 1,
                borderColor: "#275739",
                backgroundColor: "#112c1d",
              },
            ]}
          >
            {searching ? (
              <ActivityIndicator color={mint} size="large" />
            ) : (
              <Icon name="bluetooth" color={mint} size={48} />
            )}
          </View>
        </View>
        <T size={26} bold center>
          Nutrient sensor
        </T>
        <T size={17} bold color={device || searching ? mint : muted} center>
          {device
            ? "Connected to " + device
            : searching
              ? "Searching nearby…"
              : "Sensor not connected"}
        </T>
        <T color={muted} size={16} center style={{ maxWidth: 320 }}>
          The ESP32 hardware is in development. Nutrient readings are
          unavailable.
        </T>
        {!!note && (
          <T center color={mint} size={15}>
            {note}
          </T>
        )}
      </View>
      <Pressable
        accessibilityRole="button"
        onPress={open}
        style={[s.card, s.row]}
      >
        <Icon name="layers" color={mint} size={25} />
        <View style={s.flex}>
          <T bold>Lesion model</T>
          <T color={muted} size={14}>
            {model?.meta.version ?? "Not installed"}
          </T>
        </View>
        <Icon name="right" color={muted} />
      </Pressable>
      <Button
        icon="bluetooth"
        title={device ? "Disconnect" : searching ? "Searching…" : "Connect"}
        disabled={searching}
        press={connect}
      />
    </ScrollView>
  );
}

export function ModelPage({
  back,
  model,
  update,
}: {
  back: () => void;
  model: Model | null;
  update: (m: Model) => void;
}) {
  const [busy, setBusy] = useState(false);
  async function choose() {
    setBusy(true);
    try {
      const result = await getDocumentAsync({
        type: "*/*",
        copyToCacheDirectory: true,
      });
      if (result.canceled) return;
      const file = new File(result.assets[0].uri);
      try {
        const installed = await installModel(file);
        update(installed);
        if (model) void model.session.release().catch(() => {});
      } finally {
        if (file.exists) file.delete();
      }
    } catch {
      Alert.alert(
        "Model could not be loaded",
        "Choose a trusted leafy-model.zip made with the Leafy exporter. Check the model and metadata, then try again.",
      );
    } finally {
      setBusy(false);
    }
  }
  return (
    <ScrollView contentContainerStyle={s.page}>
      <Header title="Lesion model" back={back} />
      <View style={s.card}>
        <T size={21} bold>
          {model ? "Model installed" : "No model installed"}
        </T>
        <T color={muted}>
          {model
            ? "New scans will run on this device. Open an unanalysed photo in History to run it manually."
            : "You can save rice leaf photos now and analyse them from History after you install the model."}
        </T>
        <View style={s.rule} />
        <View style={s.spread}>
          <T color={muted}>Version</T>
          <T style={{ flexShrink: 1 }}>{model?.meta.version ?? "—"}</T>
        </View>
        <View style={s.spread}>
          <T color={muted}>Trained on</T>
          <T>{model?.meta.trained ?? "—"}</T>
        </View>
      </View>
      <T bold size={20}>
        Import from files
      </T>
      <T color={muted}>
        Choose the leafy-model.zip file created by the Leafy exporter. It
        contains the ONNX model and its training details. Only open models you
        trust.
      </T>
      <View style={s.flex} />
      <Button
        icon="upload"
        title={busy ? "Loading…" : model ? "Replace model" : "Choose model ZIP"}
        press={choose}
        disabled={busy}
      />
    </ScrollView>
  );
}
