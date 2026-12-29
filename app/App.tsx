import React, { useEffect, useRef, useState } from "react";
import {
  ActivityIndicator,
  Alert,
  BackHandler,
  Linking,
  Platform,
  Pressable,
  View,
} from "react-native";
import { SafeAreaProvider, SafeAreaView } from "react-native-safe-area-context";
import { StatusBar } from "expo-status-bar";
import { useFonts } from "expo-font";
import { Camera } from "expo-camera";
import * as Picker from "expo-image-picker";
import { File, Paths } from "expo-file-system";
import { Home, CameraScreen, type Photo } from "./src/Scan";
import { History, Result } from "./src/Library";
import { DevicePage, ModelPage, useSensor } from "./src/Device";
import {
  type Models,
  type Progress,
  type Job,
  loadModel,
  Cancelled,
} from "./src/model";
import { confirmLeaf, savePhoto, analyse, remove } from "./src/history";
import type { Scan } from "./src/csv";
import {
  Button,
  T,
  Icon,
  Sky,
  Horizon,
  bg,
  s,
  line,
  mint,
  muted,
} from "./src/ui";

const tabs = ["Scan", "History", "Device"] as const;
type Tab = (typeof tabs)[number];

export default function App() {
  const [fonts, error] = useFonts({
    Medium: require("@expo-google-fonts/manrope/500Medium/Manrope_500Medium.ttf"),
    Bold: require("@expo-google-fonts/manrope/800ExtraBold/Manrope_800ExtraBold.ttf"),
  });
  const [tab, setTab] = useState<Tab>("Scan");
  const [camera, setCamera] = useState(false),
    [modelPage, setModelPage] = useState(false);
  const [model, setModel] = useState<Models>({ leaf: null, lesion: null }),
    [loaded, setLoaded] = useState(false);
  const [scan, setScan] = useState<Scan | null>(null);
  const [progress, setProgress] = useState<Progress | null>(null);
  const job = useRef<Job | null>(null);
  const ble = useSensor();
  useEffect(() => {
    Promise.all(
      (["leaf", "lesion"] as const).map(async (role) => {
        try {
          const loaded = await loadModel(role);
          setModel((old) => ({ ...old, [role]: loaded }));
        } catch {
          Alert.alert(
            "Model unavailable",
            "Reinstall the " + role + " model. Saved scans are safe.",
          );
        }
      }),
    ).finally(() => setLoaded(true));
  }, []);
  function home() {
    setTab("Scan");
    setScan(null);
    setCamera(false);
  }
  function cancel() {
    if (job.current) job.current.cancelled = true;
  }
  useEffect(() => {
    const sub = BackHandler.addEventListener("hardwareBackPress", () => {
      if (progress) cancel();
      else if (modelPage) setModelPage(false);
      else if (camera) setCamera(false);
      else if (scan) setScan(null);
      else if (tab !== "Scan") home();
      else return false;
      return true;
    });
    return () => sub.remove();
  }, [tab, scan, camera, modelPage, progress]);
  async function processPhoto(
    input: Photo | Scan,
    selection?: import("./src/segmentation").Selection,
  ) {
    if (job.current) return;
    const task: Job = { cancelled: false, progress: setProgress };
    job.current = task;
    setCamera(false);
    setProgress({ step: "Preparing photo", done: 0, total: 0 });
    let saved: Scan | undefined;
    try {
      saved =
        "id" in input
          ? input
          : await savePhoto(input.uri, input.width, input.height, task);
      setScan(saved);
      if (
        selection &&
        model.leaf &&
        model.lesion &&
        !saved.warning &&
        !task.cancelled
      ) {
        saved = await confirmLeaf(saved, selection);
        setScan(saved);
        if (task.cancelled) throw new Cancelled();
        setScan(
          await analyse(saved, model.lesion, model.leaf, selection, task),
        );
      }
    } catch (e) {
      if (!(e instanceof Cancelled))
        Alert.alert(
          saved ? "Analysis failed" : "Photo could not be saved",
          saved
            ? "Your photo is still in History. Check the model and try again."
            : "Check free storage and choose a readable photo.",
        );
    } finally {
      job.current = null;
      setProgress(null);
      if ("uri" in input && input.uri.startsWith(Paths.cache.uri)) {
        const temp = new File(input.uri);
        if (temp.exists) temp.delete();
      }
    }
  }
  function denied(reason: string) {
    Alert.alert("Permission needed", reason, [
      { text: "Cancel" },
      { text: "Settings", onPress: () => void Linking.openSettings() },
    ]);
  }
  async function startCamera() {
    try {
      if (!(await Camera.requestCameraPermissionsAsync()).granted)
        return denied(
          "Allow camera access to photograph a rice leaf on this device.",
        );
      setCamera(true);
    } catch {
      Alert.alert("Camera unavailable", "Choose a photo from your library.");
    }
  }
  async function pick() {
    try {
      // Android grants access only to the image the user chooses in the system picker.
      if (
        Platform.OS === "ios" &&
        !(await Picker.requestMediaLibraryPermissionsAsync()).granted
      )
        return denied(
          "Allow access to the rice leaf photo you want to analyse.",
        );
      const result = await Picker.launchImageLibraryAsync({
        mediaTypes: ["images"],
        quality: 1,
        allowsEditing: false,
      });
      if (!result.canceled) await processPhoto(result.assets[0]);
    } catch {
      Alert.alert(
        "Could not open photo",
        "Choose a photo stored on this device.",
      );
    }
  }
  function confirmDelete(r: Scan) {
    Alert.alert(
      "Delete this scan?",
      "This permanently removes the saved photo and analysis from Leafy.",
      [
        { text: "Cancel", style: "cancel" },
        {
          text: "Delete",
          style: "destructive",
          onPress: async () => {
            try {
              await remove(r);
              setScan(null);
              setTab("History");
            } catch {
              Alert.alert("Could not delete the scan.");
            }
          },
        },
      ],
    );
  }
  const openModel = () => setModelPage(true);
  const showTabs = !camera && !modelPage && !scan && !progress;
  return (
    <SafeAreaProvider>
      <StatusBar style="light" />
      <SafeAreaView style={[s.flex, { backgroundColor: bg }]}>
        {!loaded || (!fonts && !error) ? (
          <View style={[s.flex, s.center]}>
            <ActivityIndicator color={mint} />
          </View>
        ) : (
          <>
            {showTabs && <Sky />}
            {progress ? (
              <View style={[s.page, s.flex]}>
                <View style={[s.flex, s.center, { gap: 18 }]}>
                  <ActivityIndicator size="large" color={mint} />
                  <T size={24} bold center>
                    {progress.step}
                  </T>
                  {progress.total > 0 && (
                    <>
                      <View
                        style={{
                          width: "100%",
                          height: 6,
                          backgroundColor: line,
                          borderRadius: 4,
                          overflow: "hidden",
                        }}
                      >
                        <View
                          style={{
                            height: 6,
                            backgroundColor: mint,
                            width: `${(100 * progress.done) / progress.total}%`,
                          }}
                        />
                      </View>
                      <T color={muted}>
                        {progress.done} of {progress.total} tiles
                      </T>
                    </>
                  )}
                </View>
                <Button title="Cancel" secondary press={cancel} />
              </View>
            ) : modelPage ? (
              <ModelPage
                model={model}
                back={() => setModelPage(false)}
                update={(m) => {
                  setModel((old) => ({ ...old, [m.meta.role]: m }));
                }}
              />
            ) : camera ? (
              <CameraScreen
                pick={pick}
                back={() => setCamera(false)}
                capture={processPhoto}
              />
            ) : scan ? (
              <Result
                scan={scan}
                model={model}
                back={() => setScan(null)}
                del={() => confirmDelete(scan)}
                install={openModel}
                run={(selection) => processPhoto(scan, selection)}
                home={home}
              />
            ) : tab === "History" ? (
              <History select={setScan} home={home} />
            ) : tab === "Device" ? (
              <DevicePage model={model} open={openModel} ble={ble} />
            ) : (
              <Home
                open={startCamera}
                installed={!!model.leaf && !!model.lesion}
                pick={pick}
                model={openModel}
              />
            )}
            {showTabs && (
              <View style={s.bar}>
                <Horizon />
                {tabs.map((t) => (
                  <Pressable
                    key={t}
                    onPress={() => setTab(t)}
                    accessibilityRole="tab"
                    accessibilityState={{ selected: tab === t }}
                    style={[s.center, s.flex, { gap: 3, minHeight: 62 }]}
                  >
                    <Icon name={t} color={t === tab ? mint : muted} size={22} />
                    <T
                      size={13}
                      bold={t === tab}
                      color={t === tab ? mint : muted}
                    >
                      {t}
                    </T>
                  </Pressable>
                ))}
              </View>
            )}
          </>
        )}
      </SafeAreaView>
    </SafeAreaProvider>
  );
}
