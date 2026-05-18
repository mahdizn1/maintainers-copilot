import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import { resolve } from "path";

// Bundler config tuned for small embeddable footprint.
// `lib` mode emits a single IIFE so the widget can be dropped into any host
// page with a single <script> tag.
export default defineConfig({
  plugins: [react()],
  build: {
    target: "es2018",
    minify: "esbuild",
    sourcemap: false,
    lib: {
      entry: resolve(__dirname, "src/index.tsx"),
      name: "MaintainerCopilotWidget",
      formats: ["iife"],
      fileName: () => "widget.js",
    },
    rollupOptions: {
      output: {
        inlineDynamicImports: true,
      },
    },
  },
});
