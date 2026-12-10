import { expect, test } from "@playwright/test";

test("EDA Studio profiles, filters, saves and exports a chart", async ({ page }) => {
  const errors: string[] = [];
  page.on("pageerror", (error) => errors.push(error.message));
  const csv = [
    "date,rate,region",
    ...Array.from(
      { length: 28 },
      (_, i) => `2025-01-${String(i + 1).padStart(2, "0")},${0.07 + i * 0.002},${i % 2 ? "EU" : "US"}`,
    ),
  ].join("\n");
  await page.goto("/#datasets/upload");
  await page.getByLabel("Dataset file").setInputFiles({
    name: `cloud-rates-${Date.now()}.csv`,
    mimeType: "text/csv",
    buffer: Buffer.from(csv),
  });
  await page.getByRole("button", { name: "Import file", exact: true }).click();
  await page.getByRole("button", { name: "Open in EDA Studio" }).click();
  await expect(page.getByRole("heading", { name: "Recommended charts" })).toBeVisible();
  await page.getByRole("button", { name: /Price step|Step price chart/ }).click();
  await expect(page.locator(".js-plotly-plot").first()).toBeVisible();

  await page.locator("summary").filter({ hasText: "Dataset filters" }).click();
  await page.getByRole("button", { name: "Add filter", exact: true }).click();
  await page.getByLabel("Filter 1 column").selectOption("region");
  await page.getByLabel("Condition").selectOption("eq");
  await page.getByLabel("Value", { exact: true }).fill("EU");
  await expect(page.getByText("14 filtered rows · 14 chart records")).toBeVisible();

  await page.getByRole("button", { name: "Add to dashboard", exact: true }).click();
  await page.getByRole("button", { name: "Saved Dashboards", exact: true }).click();
  await page.getByLabel("Dashboard name").fill("Filtered cloud rates");
  await page.getByRole("button", { name: "Save dashboard", exact: true }).click();
  await expect(page.getByRole("status").filter({ hasText: "Dashboard saved" })).toBeVisible();
  await page.getByLabel("Dashboard name").fill("Cloud rates renamed");
  await page.getByRole("button", { name: "Save dashboard", exact: true }).click();
  await expect(
    page.getByLabel("Open saved dashboard").locator("option").filter({ hasText: "Cloud rates renamed" }),
  ).toHaveCount(1);
  await page.reload();
  await page.getByRole("button", { name: "Saved Dashboards", exact: true }).click();
  await page.getByLabel("Open saved dashboard").selectOption({ label: "Cloud rates renamed" });
  await expect(page.getByText("14 filtered rows · 14 chart records")).toBeVisible();

  await page.getByRole("button", { name: "EDA Report", exact: true }).click();
  const download = page.waitForEvent("download");
  await page.getByRole("button", { name: "PDF", exact: true }).click();
  expect((await download).suggestedFilename()).toBe("eda-report.pdf");
  expect(errors).toEqual([]);
});
