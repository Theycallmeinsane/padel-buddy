import { describe, expect, it } from "vitest";
import { offCamera } from "../lib/camera";

describe("offCamera", () => {
  const spans: [number, number][] = [[10, 20], [35.5, 40], [100, 160]];
  it("is true inside a replay or close-up and false elsewhere", () => {
    expect([0, 10, 15, 20, 25, 36, 99, 120, 200].map((t) => offCamera(spans, t))).toEqual([
      false, true, true, true, false, true, false, true, false,
    ]);
  });
  it("is false without broadcast spans", () => {
    expect(offCamera(undefined, 5)).toBe(false);
    expect(offCamera([], 5)).toBe(false);
  });
});
