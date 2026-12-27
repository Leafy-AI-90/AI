import React, { useState, useEffect } from "react";
import {
  ActivityIndicator,
  Alert,
  FlatList,
  Pressable,
  ScrollView,
  StyleSheet,
  Switch,
  View,
  useWindowDimensions,
} from "react-native";
import { Image } from "expo-image";
import Slider from "@react-native-community/slider";
import { type Scan } from "./csv";
import { type Model } from "./model";
import { photoFile, history, exportHistory } from "./history";
import {
  Button,
  Header,
  Orb,
  Round,
  Icon,
  T,
  s,
  mint,
  cyan,
  muted,
  panel,
} from "./ui";

function date(time: string) {
  return new Date(time).toLocaleString("en-GB", {
    day: "numeric",
    month: "short",
    year: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
}
export function History({
  select,
  home,
}: {
  select: (s: Scan) => void;
  home: () => void;
}) {
  const { width, height } = useWindowDimensions();
  const [rows, setRows] = useState<Scan[] | null>(null);
  const [failed, setFailed] = useState(false);
  useEffect(() => {
    history()
      .then(setRows)
      .catch(() => setFailed(true));
  }, []);
  return (
    <View style={[s.page, s.flex]}>
      <Header title="History" />
      {!rows?.length ? (
        <View style={[s.center, s.flex, { gap: 10 }]}>
          {failed ? (
            <T>Could not open local history.</T>
          ) : rows === null ? (
            <ActivityIndicator color={mint} />
          ) : (
            <>
              <Orb size={170}>
                <Icon name="History" color={mint} size={36} />
              </Orb>
              <T size={24} bold>
                No scans yet
              </T>
              <T color={muted} center>
                Take a photo or choose one from your library. Your scans stay on
                this device.
              </T>
            </>
          )}
        </View>
      ) : (
        <FlatList
          data={rows}
          keyExtractor={(r) => r.id}
          contentContainerStyle={{ gap: 10, paddingBottom: 8 }}
          ListHeaderComponent={
            <View style={{ gap: 14, paddingBottom: 4 }}>
              <Orb
                size={Math.min(
                  width * 0.82,
                  280,
                  Math.max(205, height * 0.345),
                )}
              >
                <T size={13} color={muted}>
                  Saved scans
                </T>
                <T bold size={38}>
                  {rows.length}
                </T>
              </Orb>
              <View style={s.spread}>
                <T bold size={19}>
                  Recent scans
                </T>
                <T size={13} color={muted}>
                  On this device
                </T>
              </View>
            </View>
          }
          renderItem={({ item: r }) => (
            <Pressable
              accessibilityRole="button"
              style={({ pressed }) => [
                s.row,
                s.card,
                { padding: 10, borderRadius: 20, opacity: pressed ? 0.68 : 1 },
              ]}
              onPress={() => select(r)}
            >
              <Image
                source={photoFile(r.thumb).uri}
                style={{ width: 74, height: 80, borderRadius: 12 }}
              />
              <View style={[s.flex, { gap: 5 }]}>
                <T size={16} bold>
                  {date(r.time)}
                </T>
                <T size={14} color={r.mask ? mint : muted}>
                  {r.count === null
                    ? "Not analysed"
                    : r.count +
                      " lesion" +
                      (r.count === 1 ? "" : "s") +
                      "  ·  " +
                      r.area?.toLocaleString() +
                      " px"}
                </T>
              </View>
              <Icon name="right" size={18} color={muted} />
            </Pressable>
          )}
        />
      )}
      {rows?.length ? (
        <Button
          secondary
          title="Export CSV"
          icon="download"
          press={() =>
            exportHistory().catch(() =>
              Alert.alert(
                "Could not share CSV",
                "Check storage and sharing options.",
              ),
            )
          }
        />
      ) : (
        <Button title="New scan" icon="Scan" press={home} />
      )}
    </View>
  );
}

function Metric({ label, value }: { label: string; value?: string | null }) {
  return (
    <View style={[s.flex, { gap: 3 }]}>
      <T color={muted} size={14}>
        {label}
      </T>
      <T bold size={23} color={value ? mint : muted}>
        {value ?? "—"}
      </T>
    </View>
  );
}

export function Result({
  scan: r,
  model,
  back,
  del,
  install,
  run,
  home,
}: {
  scan: Scan;
  model: Model | null;
  back: () => void;
  del: () => void;
  install: () => void;
  run: () => void;
  home: () => void;
}) {
  const [mask, setMask] = useState(true),
    [opacity, setOpacity] = useState(0.65);
  const { width, height } = useWindowDimensions();
  return (
    <ScrollView contentContainerStyle={[s.page, { gap: 14 }]}>
      <Header
        title="Scan result"
        back={back}
        end={<Round label="Delete scan" icon="trash" press={del} />}
      />
      <View
        style={{
          height: Math.min(
            410,
            height * 0.43,
            ((Math.min(width, 590) - 42) * r.height) / r.width,
          ),
          borderRadius: 23,
          backgroundColor: panel,
          overflow: "hidden",
        }}
      >
        <Image
          source={photoFile(r.photo).uri}
          style={StyleSheet.absoluteFill}
          contentFit="contain"
          cachePolicy="none"
        />
        {r.mask && mask && (
          <Image
            source={photoFile(r.mask).uri}
            style={[StyleSheet.absoluteFill, { opacity }]}
            contentFit="contain"
            cachePolicy="none"
          />
        )}
      </View>
      <View style={s.spread}>
        <T color={muted} size={13}>
          {date(r.time)}
        </T>
        <T color={muted} size={13}>
          {r.width} × {r.height} px
        </T>
      </View>
      {r.mask ? (
        <View style={s.card}>
          <View style={s.spread}>
            <View style={s.row}>
              <View
                style={{
                  height: 11,
                  width: 11,
                  borderRadius: 6,
                  backgroundColor: cyan,
                }}
              />
              <T bold>Lesion mask</T>
            </View>
            <Switch
              accessibilityLabel="Show lesion mask"
              value={mask}
              onValueChange={setMask}
              trackColor={{ true: "#177584" }}
              thumbColor={mask ? cyan : "#aaa"}
            />
          </View>
          {mask && (
            <View style={s.row}>
              <T size={15}>Opacity</T>
              <Slider
                accessibilityLabel="Mask opacity"
                style={s.flex}
                value={opacity}
                onValueChange={setOpacity}
                minimumTrackTintColor={cyan}
                maximumTrackTintColor="#415054"
                thumbTintColor={cyan}
              />
            </View>
          )}
        </View>
      ) : (
        <View style={{ gap: 5 }}>
          <T size={20} bold>
            {model ? "Ready for analysis" : "No model installed"}
          </T>
          <T color={muted} size={15}>
            {model
              ? "Your photo is saved. Run the installed model to measure lesions."
              : "Photo saved to History. Import the trained model to measure lesions."}
          </T>
        </View>
      )}
      <View style={s.card}>
        <View style={s.row}>
          <Metric label="Lesion count" value={r.count?.toLocaleString()} />
          <Metric
            label="Lesion area"
            value={r.area === null ? null : r.area.toLocaleString() + " px"}
          />
        </View>
        <View style={s.rule} />
        <View style={s.spread}>
          <T>Affected leaf area</T>
          <T color={muted} bold>
            —
          </T>
        </View>
        <T color={muted} size={14}>
          Affected leaf area requires leaf segmentation, which is not yet
          available.
        </T>
      </View>
      <View style={{ gap: 6 }}>
        <View style={s.spread}>
          <T size={15} color={muted}>
            Model version
          </T>
          <T size={15} style={{ flexShrink: 1 }}>
            {r.version ?? "—"}
          </T>
        </View>
        <View style={s.spread}>
          <T size={15} color={muted}>
            Trained on
          </T>
          <T size={15}>{r.trained ?? "—"}</T>
        </View>
      </View>
      <View style={{ flexGrow: 1 }} />
      {!r.mask && (
        <Button
          title={model ? "Analyse photo" : "Import model"}
          secondary={!model}
          icon={model ? "Scan" : "upload"}
          press={model ? run : install}
        />
      )}
      <Button
        title="New scan"
        icon="camera"
        press={home}
        secondary={!!model && !r.mask}
      />
    </ScrollView>
  );
}
