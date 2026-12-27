import React from "react";
import {
  Pressable,
  StyleSheet as S,
  Text,
  View,
  type TextProps,
  type ViewStyle,
} from "react-native";
import Svg, {
  Circle,
  Defs,
  LinearGradient,
  Path,
  RadialGradient,
  Stop,
} from "react-native-svg";

export const bg = "#040605",
  mint = "#71f8aa",
  white = "#f6f9f7",
  muted = "#aeb7b1",
  line = "#272e29",
  panel = "#111512",
  cyan = "#00e1ff";
export const s = S.create({
  flex: { flex: 1 },
  center: { alignItems: "center", justifyContent: "center" },
  row: { flexDirection: "row", alignItems: "center", gap: 10 },
  spread: {
    flexDirection: "row",
    alignItems: "center",
    justifyContent: "space-between",
    gap: 10,
  },
  page: {
    flexGrow: 1,
    paddingHorizontal: 21,
    paddingBottom: 20,
    gap: 18,
    width: "100%",
    alignSelf: "center",
    maxWidth: 590,
  },
  card: {
    backgroundColor: panel,
    borderColor: line,
    borderWidth: 1,
    borderRadius: 24,
    padding: 18,
    gap: 11,
  },
  round: {
    width: 46,
    height: 46,
    borderRadius: 23,
    borderColor: line,
    borderWidth: 1,
    alignItems: "center",
    justifyContent: "center",
    backgroundColor: panel,
  },
  bar: {
    height: 71,
    flexDirection: "row",
    alignItems: "center",
    borderTopColor: "#1d241f",
    borderTopWidth: 1,
    justifyContent: "space-evenly",
  },
  tap: {
    minHeight: 56,
    paddingHorizontal: 18,
    paddingVertical: 12,
    alignItems: "center",
    justifyContent: "center",
    borderRadius: 30,
    flexDirection: "row",
    gap: 10,
    borderWidth: 1,
  },
  small: { fontSize: 14, color: muted, lineHeight: 21 },
  rule: { height: 1, backgroundColor: line },
  text: { color: white, fontFamily: "Medium", fontSize: 16 },
  pill: {
    paddingHorizontal: 14,
    paddingVertical: 9,
    borderRadius: 24,
    borderColor: line,
    borderWidth: 1,
    backgroundColor: "#101411",
    alignItems: "center",
    flexDirection: "row",
    gap: 8,
  },
});

export function T({
  style,
  size = 16,
  color = white,
  bold,
  center,
  ...props
}: TextProps & {
  size?: number;
  color?: string;
  bold?: boolean;
  center?: boolean;
}) {
  return (
    <Text
      {...props}
      style={[
        s.text,
        {
          fontSize: size,
          lineHeight: Math.round(size * (size > 23 ? 1.24 : 1.44)),
          letterSpacing: size >= 23 ? -size * 0.042 : -0.18,
          fontFamily: bold ? "Bold" : "Medium",
          color,
          textAlign: center ? "center" : "auto",
        },
        style,
      ]}
    />
  );
}
const paths = {
  camera:
    "M8 5l1.4-2h5.2L16 5h3a3 3 0 013 3v10a3 3 0 01-3 3H5a3 3 0 01-3-3V8a3 3 0 013-3z M16.1 12.6a4.1 4.1 0 11-8.2 0 4.1 4.1 0 018.2 0",
  photo:
    "M6 3h12q3 0 3 3v12q0 3-3 3H6q-3 0-3-3V6q0-3 3-3 M3 17l5-5 4 4 4-5 5 5 M11 8a1.3 1.3 0 11-2.6 0 1.3 1.3 0 012.6 0",
  Scan: "M3 8V6q0-3 3-3h2m8 0h2q3 0 3 3v2M3 16v2q0 3 3 3h2m8 0h2q3 0 3-3v-2 M3 12h18",
  History: "M3 5v5h5 M3.3 10a9 9 0 119 11 9 9 0 01-8-4.5 M12 7v5l3 2",
  Device: "M8 2h8q2 0 2 2v16q0 2-2 2H8q-2 0-2-2V4q0-2 2-2 M10 6h4 M12 17h.01",
  bluetooth: "M5 6l13 12-6 4V2l6 4L5 18",
  back: "M15 5l-7 7 7 7",
  right: "M9 5l7 7-7 7",
  close: "M5 5l14 14M19 5L5 19",
  download: "M12 3v12m-5-5 5 5 5-5M3 15v3q0 3 3 3h12q3 0 3-3v-3",
  trash: "M3 6h18M9 6V3h6v3M6 6l1 15h10l1-15M10 10v7m4-7v7",
  layers: "M2 7l10-5 10 5-10 5zM2 12l10 5 10-5M2 17l10 5 10-5",
  flash: "M14 2L4 14h7l-1 8 10-12h-7z",
  arrow: "M4 12h16m-7-7 7 7-7 7",
  upload: "M12 16V3M6 9l6-6 6 6M3 15v3q0 3 3 3h12q3 0 3-3v-3",
};
type IconName = keyof typeof paths;
export function Icon({
  name,
  size = 22,
  color = white,
}: {
  name: IconName;
  size?: number;
  color?: string;
}) {
  return (
    <Svg width={size} height={size} viewBox="0 0 24 24" fill="none">
      <Path
        d={paths[name]}
        stroke={color}
        strokeWidth={1.8}
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </Svg>
  );
}
export function Round({
  icon,
  label,
  press,
  active = false,
}: {
  icon: IconName;
  label: string;
  press: () => void;
  active?: boolean;
}) {
  return (
    <Pressable
      accessibilityRole="button"
      accessibilityLabel={label}
      onPress={press}
      style={({ pressed }) => [s.round, { opacity: pressed ? 0.6 : 1 }]}
    >
      <Icon name={icon} color={active ? mint : white} />
    </Pressable>
  );
}
export function Button({
  title,
  icon,
  press,
  secondary,
  disabled,
  style,
}: {
  title: string;
  icon?: IconName;
  press: () => void;
  secondary?: boolean;
  disabled?: boolean;
  style?: ViewStyle;
}) {
  const color = secondary ? white : "#042211";
  return (
    <Pressable
      accessibilityRole="button"
      disabled={disabled}
      onPress={press}
      style={({ pressed }) => [
        s.tap,
        {
          borderColor: secondary ? line : mint,
          backgroundColor: secondary ? panel : mint,
          opacity: disabled ? 0.45 : pressed ? 0.74 : 1,
        },
        style,
      ]}
    >
      {icon && <Icon name={icon} color={color} />}
      <T color={color} bold size={17}>
        {title}
      </T>
    </Pressable>
  );
}

export function Brand() {
  return (
    <View style={[s.row, { gap: 7 }]}>
      <Svg width={32} height={34} viewBox="27 25 46 50">
        <Path
          fill={mint}
          d="M29 72Q39 53 59 42Q44 48 33 60C26 37 52 37 69 28Q73 71 39 65L33 74Z"
        />
      </Svg>
      <T size={25} bold>
        Leafy{" "}
        <T bold size={25} color={mint}>
          AI
        </T>
      </T>
    </View>
  );
}

// The illuminated ring is the camera control. The inner leaf is cut along its midrib.
export function Orb({ size }: { size: number }) {
  return (
    <Svg width={size} height={size} viewBox="0 0 360 360">
      <Defs>
        <RadialGradient id="mist" cx="0.5" cy="0.43" r="0.5">
          <Stop offset="0" stopColor="#00e968" stopOpacity="0.6" />
          <Stop offset="0.58" stopColor="#05c564" stopOpacity="0.24" />
          <Stop offset="1" stopColor="#009847" stopOpacity="0" />
        </RadialGradient>
        <LinearGradient id="glass" x1="0.2" y1="0" x2="0.63" y2="1">
          <Stop offset="0" stopColor="#d8ffe4" />
          <Stop offset="0.1" stopColor="#59ff98" />
          <Stop offset="0.33" stopColor="#129748" />
          <Stop offset="0.7" stopColor="#0d1d13" />
          <Stop offset="1" stopColor="#22372b" />
        </LinearGradient>
        <LinearGradient id="blade" x1="0.24" y1="0" x2="0.74" y2="1">
          <Stop offset="0" stopColor="#f1ffe9" />
          <Stop offset="0.5" stopColor="#8effaa" />
          <Stop offset="1" stopColor="#1cd870" />
        </LinearGradient>
        <RadialGradient id="core" cx="0.52" cy="0.68" r="0.71">
          <Stop offset="0" stopColor="#030705" />
          <Stop offset="0.54" stopColor="#040906" />
          <Stop offset="0.72" stopColor="#063419" />
          <Stop offset="0.86" stopColor="#0aa554" />
          <Stop offset="0.96" stopColor="#59ff95" />
          <Stop offset="1" stopColor="#daffda" />
        </RadialGradient>
        <RadialGradient id="rim" cx="0.50" cy="0.53" r="0.5">
          <Stop offset="0.84" stopColor="#39ff78" stopOpacity="0" />
          <Stop offset="1" stopColor="#7dffa7" stopOpacity="0.18" />
        </RadialGradient>
      </Defs>
      <Circle cx="180" cy="177" r="177" fill="url(#mist)" />
      {[161, 139, 118].map((r, i) => (
        <Circle
          key={r}
          cx="180"
          cy="180"
          r={r}
          fill="url(#rim)"
          fillOpacity={0.2 + i * 0.16}
          stroke="url(#glass)"
          strokeOpacity={0.14 + i * 0.13}
          strokeWidth={1.2}
        />
      ))}
      <Circle
        cx="180"
        cy="180"
        r="98"
        fill="url(#core)"
        stroke="url(#glass)"
        strokeWidth={2}
      />
      <Path
        d="M126 155v-9q0-13 13-13h9 M212 133h9q13 0 13 13v9 M126 211v9q0 13 13 13h9M212 233h9q13 0 13-13v-9"
        stroke="#f4fff5"
        strokeWidth="3.8"
        strokeLinecap="round"
        fill="none"
      />
      <Path
        fill="url(#blade)"
        d="M147 217Q163 187 196 168Q171 177 155 198C144 163 185 164 210 149Q216 215 163 206L153 220Z"
      />
      <Path
        fill="#ecfff1"
        opacity="0.45"
        d="M155 198Q158 181 176 173Q202 163 210 149Q199 157 175 163Q151 169 155 198"
      />
      {Array.from({ length: 36 }, (_, i) => {
        const a = i * 2.4,
          r = 105 + ((i * 43) % 72);
        return (
          <Circle
            key={i}
            cx={180 + r * Math.sin(a)}
            cy={180 + r * Math.cos(a)}
            r={i % 7 === 0 ? 1.6 : 0.8}
            fill="#b6ffce"
            opacity={0.22 + (i % 5) * 0.12}
          />
        );
      })}
    </Svg>
  );
}
export function Header({
  title,
  back,
  end,
}: {
  title: string;
  back?: () => void;
  end?: React.ReactNode;
}) {
  return (
    <View style={[s.spread, { paddingTop: 12, minHeight: 58 }]}>
      {back ? <Round icon="back" label="Back" press={back} /> : null}
      <T bold size={back ? 21 : 32} center={!!back} style={s.flex}>
        {title}
      </T>
      {end ?? (back ? <View style={{ width: 46 }} /> : null)}
    </View>
  );
}
