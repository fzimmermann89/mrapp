import path from "node:path";
import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

export default defineConfig({
  base: "./",
  plugins: [react(), tailwindcss()],
  resolve: {
    alias: [
      { find: "@", replacement: path.resolve(import.meta.dirname, "src") },
      // Monaco imports a vendored copy in addition to declaring its npm dependency.
      { find: "./dompurify/dompurify.js", replacement: "dompurify" },
    ],
  },
});
