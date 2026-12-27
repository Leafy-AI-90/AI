import { PermissionsAndroid, Platform } from "react-native";
import {
  BleManager,
  State,
  type Device,
  type Subscription,
} from "react-native-ble-plx";

// Provisional. Confirm both UUIDs against the ESP32 firmware before field use.
export const SERVICE_UUID = "16d65570-9ee3-44ac-83ea-5bc4b7309600";
export const NUTRIENT_UUID = "16d65571-9ee3-44ac-83ea-5bc4b7309600";
export interface Transport {
  connect: (lost: () => void) => Promise<string>;
  disconnect: () => Promise<void>;
}
async function permission() {
  if (Platform.OS !== "android") return;
  const p = PermissionsAndroid.PERMISSIONS;
  const wanted =
    Number(Platform.Version) >= 31
      ? [p.BLUETOOTH_SCAN, p.BLUETOOTH_CONNECT]
      : [p.ACCESS_FINE_LOCATION];
  const grants = await PermissionsAndroid.requestMultiple(wanted);
  if (wanted.some((k) => grants[k] !== PermissionsAndroid.RESULTS.GRANTED))
    throw Error("Bluetooth scanning permission was denied.");
}

class Sensor implements Transport {
  private manager?: BleManager;
  private device?: Device;
  private listener?: Subscription;
  private cancel?: () => void;
  async disconnect() {
    this.cancel?.();
    this.listener?.remove();
    this.listener = undefined;
    const device = this.device;
    this.device = undefined;
    if (device) await device.cancelConnection().catch(() => {});
  }
  async connect(lost: () => void) {
    await permission();
    const manager = (this.manager ??= new BleManager());
    let state = await manager.state();
    for (
      let i = 0;
      i < 10 && (state === State.Unknown || state === State.Resetting);
      i++
    ) {
      await new Promise((resolve) => setTimeout(resolve, 250));
      state = await manager.state();
    }
    if (state !== State.PoweredOn)
      throw Error(
        state === State.PoweredOff
          ? "Turn on Bluetooth and try again."
          : "Bluetooth is unavailable. Check device support and permissions.",
      );
    const device = await new Promise<Device>((resolve, reject) => {
      let settled = false;
      const finish = (result: Device | string) => {
        if (settled) return;
        settled = true;
        clearTimeout(timeout);
        this.cancel = undefined;
        void manager.stopDeviceScan().catch(() => {});
        if (typeof result === "string") reject(Error(result));
        else resolve(result);
      };
      this.cancel = () => finish("Search cancelled.");
      const timeout = setTimeout(
        () => finish("No sensor found nearby."),
        12000,
      );
      manager
        .startDeviceScan([SERVICE_UUID], null, (error, d) => {
          if (error)
            finish("Bluetooth scan failed. Check permissions and try again.");
          else if (d) finish(d);
        })
        .catch(() => finish("Unable to start Bluetooth scan."));
    });
    this.device = device;
    try {
      const linked = await device.connect({ timeout: 12000 });
      await linked.discoverAllServicesAndCharacteristics();
      const chars = await linked.characteristicsForService(SERVICE_UUID);
      if (!chars.some((c) => c.uuid.toLowerCase() === NUTRIENT_UUID))
        throw Error("Unexpected firmware");
      this.listener = linked.onDisconnected(() => {
        this.device = undefined;
        lost();
      });
      return linked.localName || linked.name || "Leafy sensor";
    } catch {
      await this.disconnect();
      throw Error("Could not connect to a compatible sensor.");
    }
  }
}
export const sensor: Transport = new Sensor();
