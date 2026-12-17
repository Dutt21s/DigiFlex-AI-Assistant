import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// Proxies /api/* to the FastAPI backend so the frontend can just call
// fetch("/api/...") in dev, same as it will in prod behind one origin.
export default defineConfig({
  plugins: [react()],
  server: {
    proxy: {
      "/api": {
        // API_TARGET points the end-to-end tests at their own backend (DFX-104).
        target: process.env.API_TARGET ?? "http://127.0.0.1:8000",
        changeOrigin: true,
      },
    },
  },
});