import type { ConfigDraft } from "./configCompilerClient";

export interface TrainingRunPolicyForm {
  devices: string;
  batchSize: string;
  maxSteps: string;
  evaluationSteps: string;
  checkpointSteps: string;
  resumeFromCheckpoint: string;
}

export interface PredictRunPolicyForm {
  input: string;
  split: string;
  outputDir: string;
  device: string;
  limit: string;
  exports: string;
}

export function trainingRunPolicyFromDraft(draft: ConfigDraft | null): TrainingRunPolicyForm {
  const raw = mappingOf(draft?.raw_overrides);
  const run = mappingOf(raw.run);
  const steps = mappingOf(run.steps);
  return {
    devices: formatDevices(run.devices),
    batchSize: formatOptional(run.batch_size),
    maxSteps: formatOptional(steps.total),
    evaluationSteps: formatOptional(steps.evaluation),
    checkpointSteps: formatOptional(steps.checkpoint),
    resumeFromCheckpoint: formatOptional(run.resume_from_checkpoint),
  };
}

export function predictRunPolicyFromDraft(draft: ConfigDraft | null): PredictRunPolicyForm {
  const raw = mappingOf(draft?.raw_overrides);
  const predict = mappingOf(raw.predict);
  return {
    input: formatOptional(predict.input),
    split: formatOptional(predict.split) || "val",
    outputDir: formatOptional(predict.output_dir),
    device: formatOptional(predict.device) || "auto",
    limit: formatOptional(predict.limit),
    exports: formatExports(predict.exports),
  };
}

export function updateTrainingRunPolicy(
  draft: ConfigDraft,
  patch: Partial<TrainingRunPolicyForm>,
): ConfigDraft {
  let raw = mappingOf(draft.raw_overrides);
  if (patch.devices !== undefined) {
    raw = setPath(raw, ["run", "devices"], parseDevices(patch.devices));
  }
  if (patch.batchSize !== undefined) {
    raw = setPath(raw, ["run", "batch_size"], parseNumberOrString(patch.batchSize));
  }
  if (patch.maxSteps !== undefined) {
    raw = setPath(raw, ["run", "steps", "total"], parseNumberOrString(patch.maxSteps));
  }
  if (patch.evaluationSteps !== undefined) {
    raw = setPath(raw, ["run", "steps", "evaluation"], parseNumberOrString(patch.evaluationSteps));
  }
  if (patch.checkpointSteps !== undefined) {
    raw = setPath(raw, ["run", "steps", "checkpoint"], parseNumberOrString(patch.checkpointSteps));
  }
  if (patch.resumeFromCheckpoint !== undefined) {
    raw = setPath(raw, ["run", "resume_from_checkpoint"], optionalString(patch.resumeFromCheckpoint));
  }
  return { ...draft, raw_overrides: raw };
}

export function updatePredictRunPolicy(
  draft: ConfigDraft,
  patch: Partial<PredictRunPolicyForm>,
): ConfigDraft {
  let raw = mappingOf(draft.raw_overrides);
  if (patch.input !== undefined) {
    raw = setPath(raw, ["predict", "input"], optionalString(patch.input));
  }
  if (patch.split !== undefined) {
    raw = setPath(raw, ["predict", "split"], patch.split.trim() || "val");
  }
  if (patch.outputDir !== undefined) {
    raw = setPath(raw, ["predict", "output_dir"], optionalString(patch.outputDir));
  }
  if (patch.device !== undefined) {
    raw = setPath(raw, ["predict", "device"], patch.device.trim() || "auto");
  }
  if (patch.limit !== undefined) {
    raw = setPath(raw, ["predict", "limit"], parseNullableNumberOrString(patch.limit));
  }
  if (patch.exports !== undefined) {
    raw = setPath(raw, ["predict", "exports"], parseExports(patch.exports));
  }
  return { ...draft, raw_overrides: raw };
}

export function declaredDevicesFromDraft(draft: ConfigDraft | null, jobType: "train" | "predict"): string[] {
  const raw = mappingOf(draft?.raw_overrides);
  if (jobType === "predict") {
    const device = mappingOf(raw.predict).device;
    return typeof device === "string" && device.trim() ? [device.trim()] : [];
  }
  const devices = mappingOf(raw.run).devices;
  if (Array.isArray(devices)) {
    return devices.map(String);
  }
  if (devices === undefined || devices === null || devices === "") {
    return [];
  }
  return [String(devices)];
}

function mappingOf(value: unknown): Record<string, unknown> {
  if (typeof value !== "object" || value === null || Array.isArray(value)) {
    return {};
  }
  return { ...(value as Record<string, unknown>) };
}

function setPath(source: Record<string, unknown>, parts: string[], value: unknown): Record<string, unknown> {
  const [head, ...tail] = parts;
  if (!head) {
    return source;
  }
  if (tail.length === 0) {
    return { ...source, [head]: value };
  }
  return {
    ...source,
    [head]: setPath(mappingOf(source[head]), tail, value),
  };
}

function parseDevices(value: string): string | number | Array<string | number> | null {
  const trimmed = value.trim();
  if (!trimmed) {
    return null;
  }
  if (!trimmed.includes(",")) {
    return parseDeviceItem(trimmed);
  }
  return trimmed
    .split(",")
    .map((part) => part.trim())
    .filter(Boolean)
    .map(parseDeviceItem);
}

function parseDeviceItem(value: string): string | number {
  return /^-?\d+$/.test(value) ? Number(value) : value;
}

function parseNumberOrString(value: string): number | string | null {
  const trimmed = value.trim();
  if (!trimmed) {
    return null;
  }
  return /^-?\d+$/.test(trimmed) ? Number(trimmed) : trimmed;
}

function parseNullableNumberOrString(value: string): number | string | null {
  return parseNumberOrString(value);
}

function optionalString(value: string): string | null {
  const trimmed = value.trim();
  return trimmed ? trimmed : null;
}

function parseExports(value: string): Record<string, string> {
  const result: Record<string, string> = {};
  for (const item of value.split(/[\n,]+/)) {
    const trimmed = item.trim();
    if (!trimmed) {
      continue;
    }
    const [path, format] = trimmed.split("=").map((part) => part.trim());
    if (path && format) {
      result[path] = format;
    }
  }
  return result;
}

function formatDevices(value: unknown): string {
  if (Array.isArray(value)) {
    return value.map(String).join(",");
  }
  return formatOptional(value);
}

function formatExports(value: unknown): string {
  const exports = mappingOf(value);
  return Object.entries(exports)
    .map(([path, format]) => `${path}=${String(format)}`)
    .join("\n");
}

function formatOptional(value: unknown): string {
  if (value === undefined || value === null) {
    return "";
  }
  return String(value);
}
