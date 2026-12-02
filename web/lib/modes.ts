/** The two kinds of match, each a tab of its own with its own rules for what a point is. */

export type Mode = "broadcast" | "personal";

export const MODES: Mode[] = ["broadcast", "personal"];
export const DEFAULT_MODE: Mode = "broadcast";

export const MODE_LABEL: Record<Mode, string> = {
  broadcast: "Broadcast",
  personal: "Personal clipping",
};

export const MODE_BLURB: Record<Mode, string> = {
  broadcast:
    "A TV broadcast, like an FIP stream. Only match play counts as a point: the warm-up, practice, replays, close-ups and crowd shots are left out, and the match shows why.",
  personal:
    "Your own phone or club camera. Every rally the sound finds is a point, warm-up included, so you keep every clip.",
};

/**
 * Broadcast mode's rules, as the engine applies them (engine config BroadcastConfig; the numbers are its
 * defaults). A stretch of hitting has to pass every one to count as a point.
 */
export const BROADCAST_RULES: { id: string; name: string; rule: string }[] = [
  {
    id: "B1",
    name: "Main camera",
    rule: "Only hits heard while the main wide camera is on count, and it must show at least 70% of the point. Replays, slow motion, close-ups, the crowd and graphics are not play.",
  },
  {
    id: "B2",
    name: "Four players",
    rule: "All four players stand on the court in at least half of the point (players at the net can hide each other). A warm-up or practice with fewer players, or players walking on and off, is not play.",
  },
  {
    id: "B3",
    name: "Two a side",
    rule: "Two players on each side of the net for at least half of the point, not three on one side collecting balls.",
  },
  {
    id: "B4",
    name: "One ball",
    rule: "At most 2.6 hits a second. A warm-up with several balls, or a replay montage, is much busier than one ball.",
  },
  {
    id: "B5",
    name: "A point's length",
    rule: "At most 120 s of hitting without a pause. Longer is a warm-up or a knock-up, not a point.",
  },
];

export const PERSONAL_RULES: { id: string; name: string; rule: string }[] = [
  {
    id: "P1",
    name: "Hits close together",
    rule: "Hits less than 3.5 s apart belong to the same rally; a longer silence ends it.",
  },
  {
    id: "P2",
    name: "Long enough",
    rule: "A rally needs at least 4 hits over at least 2 s. Nothing else is checked, so warm-up rallies count too.",
  },
];

export const RULES: Record<Mode, { id: string; name: string; rule: string }[]> = {
  broadcast: BROADCAST_RULES,
  personal: PERSONAL_RULES,
};

export function isMode(x: unknown): x is Mode {
  return x === "broadcast" || x === "personal";
}
