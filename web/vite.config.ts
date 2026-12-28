import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// In development, /api goes to the Python function running locally (`python api/speak.py` from the repo
// root). On Vercel, /api/speak is the deployed function on the same domain.
export default defineConfig({
  plugins: [react()],
  server: {
    proxy: { "/api": "http://127.0.0.1:8000" },
  },
});
