import { defineConfig } from "@playwright/test";
export default defineConfig({
  testDir: "./tests", timeout: 90000, workers: 1,
  use: {
    baseURL: process.env.LAB_FRONTEND ?? "http://127.0.0.1:3000",
    launchOptions: { executablePath: process.env.CHROMIUM_PATH, args: ["--no-sandbox"] },
    viewport: { width: 1440, height: 900 },
  },
});
