import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// Frontend source lives in cipher-agent/frontend; the production bundle is
// emitted into cipher-agent/src/cipher_agent/web/static so that a single
// `python -B -m cipher_agent web` process serves the SPA and the API.
export default defineConfig({
  plugins: [react()],
  base: "/",
  build: {
    outDir: "../src/cipher_agent/web/static",
    emptyOutDir: true,
    sourcemap: false,
    assetsDir: "assets",
  },
  server: {
    host: "127.0.0.1",
    proxy: {
      "/api": {
        target: "http://127.0.0.1:8765",
        changeOrigin: true,
      },
    },
  },
});
