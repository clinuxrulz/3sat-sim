import { defineConfig } from "vite";
import solid from "@solidjs/vite-plugin";

export default defineConfig({
  plugins: [solid()],
  // A relative base keeps the same build working at:
  //   https://<user>.github.io/3sat-sim/
  // a custom domain, and `vite preview`.
  base: "./",
  build: {
    target: "esnext",
  },
});
