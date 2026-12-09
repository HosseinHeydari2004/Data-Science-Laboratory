import { expect, test } from "@playwright/test";

test("upload, prepare, train, compare, ablate, register and predict", async ({ page }) => {
  const consoleErrors: string[] = [];
  page.on("pageerror", (error) => consoleErrors.push(error.message));
  const nonce = Date.now();
  const baseline = `Browser baseline ${nonce}`;
  const variant = `Browser variant ${nonce}`;
  const second = `Browser second run ${nonce}`;
  const model = `Browser pipeline ${nonce}`;
  const dataset = `browser-sample-${nonce}.csv`;
  const csv = [
    "temperature,load,label",
    ...Array.from({ length: 120 }, (_, i) => `${20 + i},${30 + (i % 9)},${i >= 60 ? "yes" : "no"}`),
  ].join("\n");
  const button = (name: string) => page.getByRole("button", { name, exact: true });
  await page.goto("/#datasets/upload");
  await page
    .getByLabel("Dataset file")
    .setInputFiles({ name: dataset, mimeType: "text/csv", buffer: Buffer.from(csv) });
  await button("Import file").click();
  await expect(page.getByRole("heading", { name: "Records", exact: true })).toBeVisible();
  await page.getByLabel("Rows per page").selectOption("100");
  const table = page.locator(".virtual-table");
  await expect(table).toBeVisible();
  expect(await table.locator("tbody tr[data-index]").count()).toBeLessThan(60);
  await table.evaluate((element) => {
    element.scrollTop = element.scrollHeight;
  });
  await expect(table.locator('tbody tr[data-index="99"]')).toBeVisible();
  await button("temperature").click();
  await expect(page.getByRole("heading", { name: "Column profile" })).toBeVisible();
  await button("Prepare").click();
  await button("Add operation").click();
  await button("Preview changes").click();
  await button("Commit version").click();
  await expect(page.getByRole("status").filter({ hasText: "Saved a new version" })).toBeVisible();
  await button("Train").click();
  await button("3 Features").click();
  await page.getByRole("combobox", { name: /Target column/ }).selectOption("label");
  await page.getByRole("combobox", { name: "Scaler" }).selectOption("standard");
  await button("7 Review").click();
  await page.getByLabel("Experiment name").fill(baseline);
  await button("Run experiment").click();
  await expect(page.getByRole("heading", { name: "Evaluation results" })).toBeVisible({
    timeout: 20000,
  });
  await button("Duplicate config").click();
  await button("5 Algorithm").click();
  await page.getByLabel("Estimator").selectOption("Decision Tree Classifier");
  await button("7 Review").click();
  await page.getByLabel("Experiment name").fill(second);
  await button("Run experiment").click();
  await expect(page.getByRole("heading", { name: "Evaluation results" })).toBeVisible({
    timeout: 20000,
  });
  await button("Experiments").click();
  await button("Compare runs").click();
  await page.getByLabel(baseline, { exact: true }).check();
  await page.getByLabel(second, { exact: true }).check();
  await expect(page.getByText("Comparable", { exact: true })).toBeVisible();
  await button("Ablation Lab").click();
  await page.getByLabel("Baseline experiment").selectOption({ label: baseline });
  await page.getByLabel("Variant value").selectOption("robust");
  await page.getByLabel("Variant name").fill(variant);
  await button("Run ablation").click();
  await expect(page.getByText("Comparable", { exact: true })).toBeVisible({ timeout: 20000 });
  await button("Model Registry").click();
  await page.getByLabel("Completed experiment").selectOption({ label: baseline });
  await page.getByLabel("Model name").fill(model);
  await button("Register pipeline").click();
  const modelRow = page.getByRole("row").filter({ hasText: model });
  await modelRow.getByRole("button", { name: "Predict", exact: true }).click();
  await page.getByLabel(/temperature/).fill("62");
  await page.getByLabel(/load/).fill("35");
  await button("Predict row").click();
  await expect(page.getByText("Latency ms", { exact: true })).toBeVisible();
  await button("Reports").click();
  const download = page
    .getByRole("row")
    .filter({ hasText: baseline })
    .getByRole("link", { name: "IPYNB" });
  const event = page.waitForEvent("download");
  await download.click();
  const notebook = await event;
  expect(notebook.suggestedFilename()).toBe("experiment.ipynb");
  expect(consoleErrors).toEqual([]);
});
