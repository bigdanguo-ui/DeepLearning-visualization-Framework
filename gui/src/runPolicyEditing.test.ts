import { describe, expect, it } from "vitest";
import type { ConfigDraft } from "./configCompilerClient";
import {
  declaredDevicesFromDraft,
  predictRunPolicyFromDraft,
  trainingRunPolicyFromDraft,
  updatePredictRunPolicy,
  updateTrainingRunPolicy,
} from "./runPolicyEditing";

describe("runPolicyEditing", () => {
  it("edits only whitelisted training run fields in raw_overrides", () => {
    const draft: ConfigDraft = {
      schema_version: "gui.session.v1",
      metadata: { experiment_name: "demo" },
      raw_overrides: { trainer: { precision: "32-true" } },
    };

    const updated = updateTrainingRunPolicy(draft, {
      devices: "0,1",
      batchSize: "16",
      maxSteps: "200",
      evaluationSteps: "20",
      checkpointSteps: "50",
      resumeFromCheckpoint: "outputs/demo/last.ckpt",
    });

    expect(updated.raw_overrides).toEqual({
      trainer: { precision: "32-true" },
      run: {
        devices: [0, 1],
        batch_size: 16,
        resume_from_checkpoint: "outputs/demo/last.ckpt",
        steps: {
          total: 200,
          evaluation: 20,
          checkpoint: 50,
        },
      },
    });
    expect(trainingRunPolicyFromDraft(updated).devices).toBe("0,1");
    expect(declaredDevicesFromDraft(updated, "train")).toEqual(["0", "1"]);
  });

  it("edits only whitelisted predict fields and serializes exports as path format pairs", () => {
    const draft: ConfigDraft = {
      schema_version: "gui.session.v1",
      metadata: { experiment_name: "demo" },
      raw_overrides: {},
    };

    const updated = updatePredictRunPolicy(draft, {
      input: "dataset",
      split: "test",
      outputDir: "outputs/predict",
      device: "cuda:0",
      limit: "3",
      exports: "pred.mesh=obj\npred.points=ply",
    });

    expect(updated.raw_overrides).toEqual({
      predict: {
        input: "dataset",
        split: "test",
        output_dir: "outputs/predict",
        device: "cuda:0",
        limit: 3,
        exports: {
          "pred.mesh": "obj",
          "pred.points": "ply",
        },
      },
    });
    expect(predictRunPolicyFromDraft(updated).exports).toBe("pred.mesh=obj\npred.points=ply");
    expect(declaredDevicesFromDraft(updated, "predict")).toEqual(["cuda:0"]);
  });

  it("keeps blank optional values explicit without opening arbitrary run fields", () => {
    const updated = updateTrainingRunPolicy(
      {
        schema_version: "gui.session.v1",
        metadata: { experiment_name: "demo" },
        raw_overrides: { run: { warmup: 10 } },
      },
      { devices: "", resumeFromCheckpoint: "" },
    );

    expect(updated.raw_overrides).toEqual({
      run: {
        warmup: 10,
        devices: null,
        resume_from_checkpoint: null,
      },
    });
  });
});
