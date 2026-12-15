import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

const api = process.env.SW_API ?? "http://127.0.0.1:8000";
const paths = ["/session", "/health", "/gate", "/demos", "/media", "/uploads", "/compile", "/runs"];

export default defineConfig({
  plugins: [react()],
  build: { outDir: "../spectra_live/static", emptyOutDir: true },
  server: {
    port: 5173,
    proxy: Object.fromEntries(paths.map((p) => [p, { target: api, ws: p === "/runs", changeOrigin: false }])),
  },
});
