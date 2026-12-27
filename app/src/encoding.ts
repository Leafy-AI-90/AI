// Expo 54 supplies a UTF-8-only TextDecoder. fast-png instantiates a
// Latin-1 decoder for PNG tEXt chunks as soon as the module is imported.
const Original = globalThis.TextDecoder;
try {
  new Original("latin1");
} catch {
  class PngDecoder extends Original {
    private latin: boolean;
    constructor(
      label?: string,
      opts?: ConstructorParameters<typeof Original>[1],
    ) {
      super(label === "latin1" ? "utf-8" : label, opts);
      this.latin = label === "latin1";
    }
    override decode(
      ...args: Parameters<InstanceType<typeof Original>["decode"]>
    ): string {
      if (!this.latin) return super.decode(...args);
      const input = args[0];
      if (!input) return "";
      const bytes = ArrayBuffer.isView(input)
        ? new Uint8Array(input.buffer, input.byteOffset, input.byteLength)
        : new Uint8Array(input);
      let result = "";
      for (let i = 0; i < bytes.length; i += 4096)
        result += String.fromCharCode(...bytes.subarray(i, i + 4096));
      return result;
    }
  }
  globalThis.TextDecoder = PngDecoder;
}
if (!Array.prototype.at) {
  Object.defineProperty(Array.prototype, "at", {
    configurable: true,
    writable: true,
    value: function (this: unknown[], i: number) {
      const index = Math.trunc(i) || 0;
      return this[index < 0 ? this.length + index : index];
    },
  });
}
export {};
