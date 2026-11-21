import { expect, test } from "@playwright/test";
import { mkdir } from "node:fs/promises";

test("serves the loopback lab and mounts all research panels", async ({ page, request }) => {
  page.on("pageerror", (error) => console.error("browser page error:", error.message));
  page.on("console", (message) => { if (message.type() === "error") console.error("browser console error:", message.text()); });
  const health = await request.get("/api/health");
  expect(health.ok()).toBeTruthy();
  expect((await health.json()).status).toBe("ok");

  await page.goto("/");
  await expect(page.getByText("SRP", { exact: false })).toBeVisible();
  await expect(page.locator(".panel-header").filter({ hasText: "Control Room" })).toBeVisible();
  await expect(page.locator(".panel-header").filter({ hasText: "Data Explorer" })).toBeVisible();
  await expect(page.locator(".panel-header").filter({ hasText: "Live Market" })).toBeVisible();
  await expect(page.locator(".panel-header")).toHaveCount(11);
  await expect(page.getByText("PAPER OBSERVATION ONLY", { exact: false })).toBeVisible();
});

test("renders saved market artifacts from a completed research run", async ({ page }) => {
  page.on("pageerror", (error) => console.error("browser page error:", error.message));
  page.on("console", (message) => { if (message.type() === "error") console.error("browser console error:", message.text()); });
  page.on("response", (response) => { if (response.status() >= 400) console.error("browser response error:", response.status(), response.url()); });
  const runId = process.env.SRP_E2E_RUN_ID;
  test.skip(!runId, "Set SRP_E2E_RUN_ID to an actual completed run for evidence capture.");

  await page.setViewportSize({ width: 1600, height: 1000 });
  await page.goto("/");
  await expect(page.locator(".subheader")).toContainText(runId!, { timeout: 30_000 });
  await page.getByLabel("Choose run").selectOption(runId!);
  await expect(page.locator(".subheader")).toContainText(runId!, { timeout: 30_000 });
  await expect(page.locator(".grid-item").nth(0).locator(".stat-card").first().locator(".stat-value")).toHaveText("100%");
  const walkForwardPanel = page.locator(".grid-item").nth(3);
  await expect(walkForwardPanel.getByText("Artifact unavailable")).toHaveCount(0);
  await expect(walkForwardPanel.locator(".fold-cell")).toHaveCount(16);
  const inferencePanel = page.locator(".grid-item").nth(8);
  await expect(inferencePanel.getByText("0.954", { exact: true })).toBeVisible();
  await expect(page.getByText("2,000 sampled observations", { exact: true })).toBeVisible({ timeout: 30_000 });
  await expect(page.getByText("LIVE MARKET VIEW", { exact: false })).toBeVisible();
  const dataPanel = page.locator(".grid-item").nth(1);
  await dataPanel.scrollIntoViewIfNeeded();
  await expect(dataPanel.locator(".js-plotly-plot")).toBeVisible({ timeout: 30_000 });
  const dataChart = dataPanel.locator(".plot-wrap");
  await expect(dataChart).toHaveCSS("height", "285px");
  const yTickCenters = await dataChart.locator(".yaxislayer-above .ytick text").evaluateAll((nodes) => nodes.map((node) => {
    const bounds = node.getBoundingClientRect();
    return bounds.top + bounds.height / 2;
  }).sort((a, b) => a - b));
  expect(yTickCenters.length).toBeGreaterThan(1);
  expect(Math.min(...yTickCenters.slice(1).map((value, index) => value - yTickCenters[index]))).toBeGreaterThan(12);
  const marketPanel = page.locator(".grid-item").nth(10);
  await marketPanel.scrollIntoViewIfNeeded();
  await expect(marketPanel.locator(".js-plotly-plot")).toBeVisible({ timeout: 30_000 });

  await mkdir("../docs/evidence", { recursive: true });
  await page.screenshot({ path: "../docs/evidence/live-lab-real-run.png", fullPage: true });
  await marketPanel.screenshot({ path: "../docs/evidence/live-lab-paper-observer.png" });
});
