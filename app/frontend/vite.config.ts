import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// Dev: the UI runs on :5173 and forwards /api to the local FastAPI server on :8000.
// Prod: `npm run build` writes dist/, which the FastAPI server serves itself.
export default defineConfig({
  plugins: [react()],
  build: { chunkSizeWarningLimit: 1000 },
  server: { port: 5173, proxy: { "/api": "http://127.0.0.1:8000" } },
});
