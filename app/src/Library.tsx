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
import {
  point,
  selectLeaf,
  SelectionError,
  type Prompt,
  type Selection,
} from "./segmentation";
import { File, Paths } from "expo-file-system";
import { type Models, type Job, inferLeaf, release, Cancelled } from "./model";
import { summary } from "./pack";
import { inspectLegacy, photoFile, history, exportHistory } from "./history";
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
              onPress={() =>
                inspectLegacy(r)
                  .then(select)
                  .catch(() =>
                    Alert.alert(
                      "Unable to check this photo",
                      "Choose the original photo again.",
                    ),
                  )
              }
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
  model: Models;
  back: () => void;
  del: () => void;
  install: () => void;
  run: (selection: Selection) => void;
  home: () => void;
}) {
  const [mask, setMask] = useState(true),
    [opacity, setOpacity] = useState(0.65);
  const { width, height } = useWindowDimensions();
  const [selected, setSelected] = useState<
    (Selection & { uri: string }) | null
  >(null);
  const [status, setStatus] = useState("");
  const task = React.useRef<Job | null>(null);
  const [view, setView] = useState({ width: 0, height: 0 });
  const scale = Math.min(view.width / r.width, view.height / r.height);
  const ready = !!model.leaf && !!model.lesion;
  const selectable = !!model.leaf && !r.mask && !r.warning;
  const [showLeaf, setShowLeaf] = useState(true);
  const [points, setPoints] = useState<Prompt[]>([]);
  const [mode, setMode] = useState<"new" | "include" | "exclude">("new");
  const leaf = model.leaf,
    single = leaf && "session" in leaf ? leaf.meta : null;
  const correctable = single?.instances || single?.multiClick;

  useEffect(
    () => () => {
      if (task.current) task.current.cancelled = true;
      if (leaf && "engine" in leaf) void release(leaf).catch(() => {});
    },
    [leaf],
  );
  useEffect(
    () => () => {
      if (selected) {
        const file = new File(selected.uri);
        if (file.exists) file.delete();
      }
    },
    [selected],
  );
  async function choose(x: number, y: number) {
    if (!model.leaf || task.current) return;
    const location = point(x, y, view.width, view.height, r.width, r.height);
    if (!location) return;
    const next: Prompt[] =
      mode === "new" || !points.length
        ? [location]
        : [...points, { ...location, negative: mode === "exclude" }];
    if (next.length > 16) {
      Alert.alert("Start a new selection", "Up to 16 points are supported.");
      return;
    }
    const [tap, ...corrections] = next;
    setPoints(next);
    setShowLeaf(false);
    setMode("new");

    const job: Job = {
      cancelled: false,
      progress: (p) =>
        setStatus("Finding leaf · " + (p.done + 1) + " / " + p.total),
    };
    task.current = job;
    setSelected(null);
    setStatus("Finding leaf…");
    try {
      const data = await inferLeaf(
        photoFile(r.photo).uri,
        model.leaf,
        job,
        r.width,
        r.height,
        tap,
        corrections,
      );
      const leaf = await selectLeaf(
        data,
        r.width,
        r.height,
        tap,
        !single || single.instances || !!single.click,
        () => {
          if (job.cancelled) throw new Cancelled();
        },
      );
      if (job.cancelled) return;
      const out = new File(Paths.cache, "outline-" + Date.now() + ".png");
      out.write(leaf.png);
      setSelected({ ...leaf, uri: out.uri });
    } catch (e) {
      if (!job.cancelled)
        Alert.alert(
          "Could not select leaf",
          e instanceof SelectionError
            ? e.message
            : "Check the leaf model and photo, then try again.",
        );
    } finally {
      task.current = null;
      setStatus("");
    }
  }
  return (
    <ScrollView contentContainerStyle={[s.page, { gap: 14 }]}>
      <Header
        title="Scan result"
        back={back}
        end={<Round label="Delete scan" icon="trash" press={del} />}
      />
      <Pressable
        disabled={!selectable || !!status}
        accessibilityLabel="Tap a leaf in the photo"
        onLayout={(e) => {
          setView(e.nativeEvent.layout);
        }}
        onPress={(e) =>
          choose(e.nativeEvent.locationX, e.nativeEvent.locationY)
        }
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
        <View pointerEvents="none" style={StyleSheet.absoluteFill}>
          <Image
            source={photoFile(r.photo).uri}
            style={StyleSheet.absoluteFill}
            contentFit="contain"
            cachePolicy="none"
          />
          {r.outline && showLeaf && !selected && (
            <Image
              source={photoFile(r.outline).uri}
              style={StyleSheet.absoluteFill}
              contentFit="contain"
              cachePolicy="none"
            />
          )}
          {r.mask && mask && (
            <Image
              source={photoFile(r.mask).uri}
              style={[StyleSheet.absoluteFill, { opacity }]}
              contentFit="contain"
              cachePolicy="none"
            />
          )}
          {selected && (
            <Image
              source={selected.uri}
              style={StyleSheet.absoluteFill}
              contentFit="contain"
              cachePolicy="none"
            />
          )}
          {correctable &&
            !r.mask &&
            points.map((p, i) => (
              <View
                key={i}
                style={{
                  position: "absolute",
                  width: 14,
                  height: 14,
                  borderWidth: 2,
                  borderColor: "#fff",
                  borderRadius: 7,
                  backgroundColor: p.negative ? "#c63770" : mint,
                  left:
                    (view.width - r.width * scale) / 2 +
                    (p.x + 0.5) * scale -
                    7,
                  top:
                    (view.height - r.height * scale) / 2 +
                    (p.y + 0.5) * scale -
                    7,
                }}
              />
            ))}
        </View>
      </Pressable>
      {r.outline && !points.length && (
        <View style={s.spread}>
          <T>Confirmed leaf</T>
          <Switch
            accessibilityLabel="Show confirmed leaf"
            value={showLeaf}
            onValueChange={setShowLeaf}
          />
        </View>
      )}
      {correctable && points.length > 0 && !status && (
        <View style={{ gap: 6 }}>
          <T color={mint} size={14}>
            {points.length} taps ·{" "}
            {mode === "new"
              ? "Next tap starts over"
              : mode === "include"
                ? "Tap inside the desired blade"
                : "Tap the unwanted blade"}
          </T>
          <View style={s.row}>
            {(["new", "include", "exclude"] as const).map((k) => (
              <Pressable
                key={k}
                style={[s.pill, { borderColor: k === mode ? mint : panel }]}
                onPress={() => setMode(k)}
              >
                <T size={14}>
                  {k === "new"
                    ? "Restart"
                    : k === "include"
                      ? "+ Include"
                      : "− Exclude"}
                </T>
              </Pressable>
            ))}
          </View>
        </View>
      )}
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
            {status ||
              r.warning ||
              (selected
                ? "Check the outlined leaf"
                : selectable
                  ? "Tap one leaf"
                  : "Leaf model required")}
          </T>
          <T color={muted} size={15}>
            {r.warning
              ? "Photo saved without analysis. Retake in even light and hold steady."
              : !selectable
                ? "Photo saved. Install both models to measure a leaf."
                : selected
                  ? "Confirm only if the outline covers one visible leaf. Tap again to change it."
                  : "Tap inside the leaf you want to inspect."}
          </T>
          {status ? (
            <Button
              secondary
              title="Cancel"
              press={() => {
                if (task.current) task.current.cancelled = true;
              }}
            />
          ) : r.warning ? null : !ready ? (
            <Button
              secondary
              icon="upload"
              title="Manage models"
              press={install}
            />
          ) : selected ? (
            <Button
              title="Confirm and analyse"
              icon="Scan"
              press={() => run(selected)}
            />
          ) : null}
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
        {r.affected != null && r.count !== null ? (
          <T bold size={18}>
            {summary(r.affected, r.count)}
          </T>
        ) : (
          <View style={s.spread}>
            <T>Suspected affected area</T>
            <T color={muted} bold>
              —
            </T>
          </View>
        )}
        {r.notice ? <T size={15}>{r.notice}</T> : null}
        <T color={muted} size={14}>
          {r.leafPixels
            ? r.leafPixels.toLocaleString() +
              " visible leaf pixels · Leaf model " +
              [r.leafVersion, r.leafTrained].filter(Boolean).join(" · ")
            : r.mask
              ? "Legacy scan without a selected leaf."
              : "Requires both models and a confirmed leaf."}
        </T>
      </View>
      <View style={{ gap: 6 }}>
        <View style={s.spread}>
          <T size={15} color={muted}>
            Lesion model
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
      <Button title="New scan" icon="camera" press={home} secondary={!r.mask} />
    </ScrollView>
  );
}
