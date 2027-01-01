import React, { useState } from "react";
import {
  View,
  ScrollView,
  Pressable,
  ActivityIndicator,
  Alert,
  Platform,
  useWindowDimensions,
} from "react-native";
import { Button, Orb, Header, T, Icon, s, muted, mint } from "./ui";
import { sensor } from "./ble";
import type { Model, Models } from "./model";
import { getDocumentAsync } from "expo-document-picker";
import { File } from "expo-file-system";
import { installModel, release, StorageError } from "./model";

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
  model: Models;
  open: () => void;
}) {
  const { device, note, searching, connect } = ble;
  const { width, height } = useWindowDimensions();
  return (
    <ScrollView contentContainerStyle={s.page}>
      <Header title="Device" />
      <View style={[s.center, { flexGrow: 1, gap: 6, paddingVertical: 4 }]}>
        <Orb size={Math.min(288, width * 0.8, Math.max(156, height - 560))}>
          {searching ? (
            <ActivityIndicator color={mint} size="large" />
          ) : (
            <Icon name="bluetooth" color={mint} size={48} />
          )}
        </Orb>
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
          <T bold>Analysis models</T>
          <T color={muted} size={14}>
            {model.leaf && model.lesion
              ? "Both installed"
              : model.leaf || model.lesion
                ? "One installed"
                : "Not installed"}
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
  model: Models;
  update: (m: Model) => void;
}) {
  const { height } = useWindowDimensions();
  const [busy, setBusy] = useState(false),
    [installing, setInstalling] = useState<"leaf" | "lesion" | null>(null);
  async function choose(role: "leaf" | "lesion") {
    setBusy(true);
    try {
      const result = await getDocumentAsync({
        type: "*/*",
        copyToCacheDirectory: true,
      });
      if (result.canceled) return;
      const file = new File(result.assets[0].uri);
      setInstalling(role);
      try {
        const installed = await installModel(file, role);
        update(installed);
        void release(model[role]).catch(() => {});
      } finally {
        if (file.exists) file.delete();
      }
    } catch (e) {
      Alert.alert(
        "Model could not be loaded",
        e instanceof StorageError
          ? e.message
          : "Choose a trusted model ZIP for this step. Check the model and metadata, then try again.",
      );
    } finally {
      setInstalling(null);
      setBusy(false);
    }
  }
  return (
    <ScrollView contentContainerStyle={s.page}>
      <Header title="Analysis models" back={busy ? undefined : back} />
      <Orb size={Math.min(170, Math.max(112, height - 680))}>
        <Icon name="layers" color={mint} size={36} />
      </Orb>
      {(["leaf", "lesion"] as const).map((role) => {
        const m = model[role]?.meta;
        return (
          <View key={role} style={s.card}>
            <T size={20} bold>
              {role === "leaf" ? "Leaf segmentation" : "Lesion segmentation"}
            </T>
            <T color={muted}>
              {m
                ? [
                    m.version,
                    m.trained,
                    "models" in m
                      ? m.models.length +
                        (m.models.length === 1 ? " model" : " models")
                      : null,
                    m.size + " px",
                  ]
                    .filter(Boolean)
                    .join(" · ")
                : "Not installed"}
            </T>
            {installing === role ? (
              <View style={[s.row, s.center, { minHeight: 56 }]}>
                <ActivityIndicator color={mint} />
                <T color={muted}>Installing. Keep app open.</T>
              </View>
            ) : (
              <Button
                secondary={!!m}
                icon="upload"
                disabled={busy}
                title={(m ? "Replace " : "Install ") + role + " model"}
                press={() => choose(role)}
              />
            )}
          </View>
        );
      })}
      <T color={muted} size={14}>
        Choose a trusted model ZIP for each step. Both are required to measure a
        leaf. Older v1 packages belong in the lesion slot.
      </T>
    </ScrollView>
  );
}
