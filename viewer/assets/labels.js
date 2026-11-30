// The words and colours shown to people. Levels are 0 = Healthy, 1 = Watch, 2 = Alert.
export const LEVEL_NAMES = ["Healthy", "Watch", "Alert"];
export const LEVEL_COLORS = ["--ok", "--warn", "--bad"]; // fills and strokes
export const LEVEL_TEXT_COLORS = ["--ok-t", "--warn-t", "--bad-t"]; // darker, readable as text

export const PART_NAMES = { Normal: "None", B: "Ball", IR: "Inner ring", OR: "Outer ring" };

export const LEVEL_SENTENCES = [
  "Nothing unusual in the recent readings.",
  "An unusual reading was seen. One reading alone does not raise an alert.",
  "A fault was flagged in repeated readings.",
];

// Example actions only. A plant replaces these with its own procedure.
export const ACTIONS = [
  ["Continue normal rounds", "Report new noise, heat or smell"],
  ["Listen near the bearing", "Check again in a few minutes"],
  ["Tell your supervisor", "Plan an inspection at the next safe stop"],
];

export const SIGNAL_NAMES = {
  peak_to_peak: "Overall vibration",
  env_bpfo: "Outer-ring signal",
  env_bpfi: "Inner-ring signal",
};

export const css = (variable) => `var(${variable})`;
