import { describe, expect, it } from "vitest";
import { largestTriangleThreeBuckets } from "../src/components/lttb";

describe("large-series decimation", () => {
  it("preserves endpoints and reduces one hundred thousand points to a bounded display set", () => {
    const x = Array.from({ length: 100_000 }, (_, index) => index);
    const y = x.map((index) => Math.sin(index / 300) + Math.sin(index / 19) * 0.1);
    const started = performance.now();
    const result = largestTriangleThreeBuckets({ x, y }, 2_000);
    const elapsed = performance.now() - started;
    expect(result.x).toHaveLength(2_000);
    expect(result.x[0]).toBe(0);
    expect(result.x.at(-1)).toBe(99_999);
    expect(elapsed).toBeLessThan(2_000);
  });

  it("handles short series without inventing points", () => {
    expect(largestTriangleThreeBuckets({ x: [1, 2], y: [4, 5] }, 10)).toEqual({ x: [1, 2], y: [4, 5] });
  });
});

