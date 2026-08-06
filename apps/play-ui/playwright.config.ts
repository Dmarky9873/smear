import { fileURLToPath } from "node:url";

import { defineConfig } from "@playwright/test";

const appDirectory = fileURLToPath(new URL(".", import.meta.url));
const repositoryDirectory = fileURLToPath(new URL("../..", import.meta.url));

export default defineConfig({
  testDir: "./e2e",
  outputDir: "./test-results",
  fullyParallel: false,
  retries: process.env.CI ? 2 : 0,
  reporter: process.env.CI ? "github" : "list",
  expect: {
    toHaveScreenshot: {
      animations: "disabled",
      caret: "hide",
      maxDiffPixelRatio: 0.01,
    },
  },
  use: {
    baseURL: "http://127.0.0.1:5174",
    channel: process.env.CI ? undefined : "chrome",
    colorScheme: "light",
    reducedMotion: "reduce",
    trace: "retain-on-failure",
  },
  webServer: [
    {
      command: "npm run dev -- --host 127.0.0.1 --port 5174",
      cwd: appDirectory,
      port: 5174,
      reuseExistingServer: !process.env.CI,
      timeout: 120_000,
    },
    {
      command:
        ".venv/bin/python -m uvicorn backend.server:app --host 127.0.0.1 --port 8000",
      cwd: repositoryDirectory,
      env: {
        ...process.env,
        SMEAR_STATE_DB_PATH: "none",
      },
      port: 8000,
      reuseExistingServer: !process.env.CI,
      timeout: 120_000,
    },
  ],
});
