import { describe, expect, it } from "vitest";
import { BROADCAST_RULES, DEFAULT_MODE, MODES, RULES, isMode } from "../lib/modes";

describe("modes", () => {
  it("has a tab for broadcasts, the default, and one for personal clipping", () => {
    expect(MODES).toEqual(["broadcast", "personal"]);
    expect(DEFAULT_MODE).toBe("broadcast");
    expect(isMode("personal")).toBe(true);
    expect(isMode("tv")).toBe(false);
  });

  it("lists broadcast rules B1 to B5, as the engine names them", () => {
    expect(BROADCAST_RULES.map((r) => r.id)).toEqual(["B1", "B2", "B3", "B4", "B5"]);
    for (const m of MODES) expect(RULES[m].every((r) => r.name && r.rule)).toBe(true);
  });
});
