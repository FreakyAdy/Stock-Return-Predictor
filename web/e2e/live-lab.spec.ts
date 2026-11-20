import { expect, test } from "@playwright/test";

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
