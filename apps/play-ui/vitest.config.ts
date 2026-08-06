import { resolve } from "node:path";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vitest/config";

export default defineConfig({
  plugins: [react()],
  resolve: {
    alias: {
      "@smear/web-core": resolve(__dirname, "../../packages/web-core/src"),
      "@letele/playing-cards": resolve(
        __dirname,
        "../../node_modules/@letele/playing-cards/dist/index.esm.js",
      ),
    },
  },
  test: {
    environment: "jsdom",
    setupFiles: ["./src/test/setup.ts"],
    exclude: ["e2e/**", "node_modules/**", "dist/**"],
    clearMocks: true,
    restoreMocks: true,
  },
});
