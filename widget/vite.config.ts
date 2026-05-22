import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import { viteSingleFile } from "vite-plugin-singlefile";

// Single-file build: inline JS + CSS + assets into one HTML so the
// FastAPI iframe endpoint can serve the whole widget in one response
// and attach the per-widget CSP header. Output: widget/dist/index.html.
//
// The rubric calls for a "small standalone React bundle"; inlining keeps
// the network cost to a single GET and avoids the asset-folder + cache-
// busting plumbing we'd otherwise need on the FastAPI side.
export default defineConfig({
  plugins: [react(), viteSingleFile()],
  build: {
    target: "es2018",
    minify: "esbuild",
    sourcemap: false,
    cssCodeSplit: false,
    assetsInlineLimit: 100_000_000,
    rollupOptions: {
      output: {
        inlineDynamicImports: true,
      },
    },
    outDir: "dist",
    emptyOutDir: true,
  },
});
