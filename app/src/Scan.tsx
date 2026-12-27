import React, { useState, useRef } from "react";
import {
  View,
  ScrollView,
  Pressable,
  useWindowDimensions,
  StyleSheet,
  Alert,
} from "react-native";
import { CameraView } from "expo-camera";
import { Brand, Round, Orb, T, Icon, s, mint, muted, white } from "./ui";

export type Photo = { uri: string; width: number; height: number };
type Actions = {
  pick: () => void;
  open: () => void;
  model: () => void;
  installed: boolean;
};

export function Home({ pick, open, model, installed }: Actions) {
  const { width, height } = useWindowDimensions();
  const size = Math.min(width * 1.03, 440, Math.max(225, height - 380));
  return (
    <ScrollView
      contentContainerStyle={[s.page, { gap: 10 }]}
      showsVerticalScrollIndicator={false}
    >
      <View style={[s.spread, { paddingTop: 14 }]}>
        <Brand />
        <Pressable
          onPress={model}
          accessibilityRole="button"
          style={s.pill}
          hitSlop={6}
        >
          <View
            style={{
              width: 7,
              height: 7,
              borderRadius: 4,
              backgroundColor: installed ? mint : "#a5afa8",
            }}
          />
          <T size={14} color={installed ? mint : "#e2e7e4"}>
            {installed ? "Model ready" : "No model"}
          </T>
          <Icon name="right" size={14} color={muted} />
        </Pressable>
      </View>
      <View
        style={[s.center, { flexGrow: 1, paddingBottom: 12, paddingTop: 12 }]}
      >
        <Pressable
          accessibilityRole="button"
          accessibilityLabel="Start camera scan"
          onPress={open}
          style={({ pressed }) => ({
            opacity: pressed ? 0.84 : 1,
            transform: [{ scale: pressed ? 0.97 : 1 }],
          })}
        >
          <Orb size={size} />
        </Pressable>
        <T bold size={24} center>
          Rice leaf scan
        </T>
        <T
          center
          color={muted}
          size={15}
          style={{ marginTop: 5, maxWidth: 310 }}
        >
          Fill the frame with one rice leaf.{"\n"}Avoid shadows and hold steady.
        </T>
        <View
          style={[
            s.row,
            { marginTop: 20, flexWrap: "wrap", justifyContent: "center" },
          ]}
        >
          <Pressable
            accessibilityRole="button"
            onPress={open}
            style={({ pressed }) => [
              s.pill,
              {
                minHeight: 48,
                paddingHorizontal: 19,
                opacity: pressed ? 0.68 : 1,
              },
            ]}
          >
            <Icon name="camera" color={mint} size={20} />
            <T bold>Camera</T>
          </Pressable>
          <Pressable
            accessibilityRole="button"
            onPress={pick}
            style={({ pressed }) => [
              s.pill,
              {
                minHeight: 48,
                paddingHorizontal: 19,
                opacity: pressed ? 0.68 : 1,
              },
            ]}
          >
            <Icon name="photo" size={20} />
            <T bold>Library</T>
          </Pressable>
        </View>
      </View>
    </ScrollView>
  );
}

export function CameraScreen({
  back,
  pick,
  capture,
}: {
  back: () => void;
  pick: () => void;
  capture: (p: Photo) => void;
}) {
  const ref = useRef<CameraView>(null);
  const [ready, setReady] = useState(false),
    [busy, setBusy] = useState(false),
    [torch, setTorch] = useState(false);
  async function take() {
    if (!ready || busy) return;
    setBusy(true);
    try {
      const photo = await ref.current?.takePictureAsync({
        quality: 1,
        exif: false,
      });
      if (!photo) throw Error();
      capture(photo);
    } catch {
      setBusy(false);
      Alert.alert("Could not take photo", "Hold steady and try again.");
    }
  }
  return (
    <View style={[s.page, { flex: 1, paddingTop: 10, gap: 12 }]}>
      <View style={s.spread}>
        <Round icon="close" label="Close camera" press={back} />
        <T size={18} bold>
          Leaf scan
        </T>
        <Round
          icon="flash"
          label="Toggle torch"
          active={torch}
          press={() => setTorch(!torch)}
        />
      </View>
      <View
        style={{
          flex: 1,
          overflow: "hidden",
          borderRadius: 26,
          backgroundColor: "#121612",
        }}
      >
        <CameraView
          ref={ref}
          style={StyleSheet.absoluteFill}
          facing="back"
          enableTorch={torch}
          onCameraReady={() => setReady(true)}
          onMountError={() => {
            back();
            Alert.alert("Camera unavailable", "Try a photo from your library.");
          }}
        />
        <View
          pointerEvents="none"
          style={{
            position: "absolute",
            left: 22,
            right: 22,
            top: 28,
            bottom: 28,
          }}
        >
          {[0, 1, 2, 3].map((i) => (
            <View
              key={i}
              style={{
                width: 40,
                height: 40,
                position: "absolute",
                borderColor: mint,
                borderLeftWidth: 3,
                borderTopWidth: 3,
                borderTopLeftRadius: 18,
                ...(i === 0 || i === 3 ? { left: 0 } : { right: 0 }),
                ...(i < 2 ? { top: 0 } : { bottom: 0 }),
                transform: [{ rotate: i * 90 + "deg" }],
              }}
            />
          ))}
        </View>
      </View>
      <T size={15} center color={muted}>
        Fill the frame with one leaf. Avoid shadows and hold steady.
      </T>
      <View style={[s.spread, { paddingHorizontal: 12 }]}>
        <Round icon="photo" label="Choose from library" press={pick} />
        <Pressable
          accessibilityRole="button"
          accessibilityLabel="Capture leaf"
          disabled={!ready || busy}
          onPress={take}
          style={[
            s.center,
            {
              width: 80,
              height: 80,
              borderWidth: 3,
              borderColor: mint,
              borderRadius: 40,
              opacity: ready && !busy ? 1 : 0.45,
            },
          ]}
        >
          <View
            style={{
              width: 64,
              height: 64,
              borderRadius: 32,
              backgroundColor: white,
            }}
          />
        </Pressable>
        <View style={{ width: 46 }} />
      </View>
    </View>
  );
}
