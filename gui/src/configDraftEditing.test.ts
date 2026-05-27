import { describe, expect, it } from "vitest";
import {
  removeDraftComponent,
  removeDraftSpecialNode,
  renameDraftComponent,
  componentTrainingState,
  setDraftDataModuleFromCatalog,
  setDraftLossFromCatalog,
  updateDraftComponentEnabled,
  updateDraftComponentParam,
  updateDraftComponentTraining,
  updateDraftComponentTarget,
  updateDraftSpecialNodeParam,
  updateDraftPortPath,
} from "./configDraftEditing";
import type { ConfigDraft } from "./configCompilerClient";

describe("configDraftEditing", () => {
  it("updates a component target in the config draft without mutating the original", () => {
    const draft = makeDraft();

    const updated = updateDraftComponentTarget(draft, "encoder", "model.NewEncoder");

    expect(component(updated, "encoder").target).toBe("model.NewEncoder");
    expect(component(draft, "encoder").target).toBe("model.Encoder");
  });

  it("updates input and output port paths used by the compiler", () => {
    const draft = makeDraft();

    const withInput = updateDraftPortPath(draft, {
      componentId: "encoder",
      direction: "inputs",
      portName: "points",
      path: "batch.new_points",
    });
    const withOutput = updateDraftPortPath(withInput, {
      componentId: "encoder",
      direction: "outputs",
      portName: "latent",
      path: "vae.latent_v2",
    });

    expect(component(withOutput, "encoder").inputs).toEqual({ points: "batch.new_points" });
    expect(component(withOutput, "encoder").outputs).toEqual({ latent: "vae.latent_v2" });
  });

  it("removes a draft port mapping when the path is cleared", () => {
    const updated = updateDraftPortPath(makeDraft(), {
      componentId: "encoder",
      direction: "inputs",
      portName: "points",
      path: " ",
    });

    expect(component(updated, "encoder").inputs).toEqual({});
  });

  it("updates a component param used by the compiler", () => {
    const updated = updateDraftComponentParam(makeDraft(), "encoder", "d_model", 64);

    expect(component(updated, "encoder").params).toEqual({ d_model: 64 });
  });

  it("renames a component and updates default output path references", () => {
    const updated = renameDraftComponent(makeTwoComponentDraft(), "encoder", "encoder_v2");

    expect(component(updated, "encoder")).toEqual({});
    expect(component(updated, "encoder_v2").outputs).toEqual({ latent: "encoder_v2.latent" });
    expect(component(updated, "decoder").inputs).toEqual({ latent: "encoder_v2.latent" });
  });

  it("renames to the next available safe id when the requested name already exists", () => {
    const updated = renameDraftComponent(makeTwoComponentDraft(), "encoder", "decoder");

    expect(component(updated, "decoder_2").outputs).toEqual({ latent: "decoder_2.latent" });
    expect(component(updated, "decoder").inputs).toEqual({ latent: "decoder_2.latent" });
  });

  it("updates enabled so the compiler can write it to config.yaml", () => {
    const updated = updateDraftComponentEnabled(makeDraft(), "encoder", false);

    expect(component(updated, "encoder").enabled).toBe(false);
  });

  it("updates component freeze and init checkpoint task controls", () => {
    const frozen = updateDraftComponentTraining(makeDraft(), "encoder", {
      frozen: true,
      initCheckpoint: "${paths.result_root}/encoder.ckpt",
      strictLoad: false,
    });

    expect((frozen.task as Record<string, any>).freeze).toEqual({
      default: false,
      modules: ["encoder"],
      trainable_modules: [],
    });
    expect((frozen.task as Record<string, any>).init_components).toEqual({
      encoder: {
        checkpoint: "${paths.result_root}/encoder.ckpt",
        strict_load: false,
      },
    });
    expect(componentTrainingState(frozen, "encoder")).toEqual({
      frozen: true,
      initCheckpoint: "${paths.result_root}/encoder.ckpt",
      strictLoad: false,
    });

    const trainable = updateDraftComponentTraining(frozen, "encoder", {
      frozen: false,
      initCheckpoint: "",
    });

    expect((trainable.task as Record<string, any>).freeze.modules).toEqual([]);
    expect((trainable.task as Record<string, any>).init_components).toEqual({});
    expect(componentTrainingState(trainable, "encoder")).toEqual({
      frozen: false,
      initCheckpoint: null,
      strictLoad: true,
    });
  });

  it("renames and removes task controls when component names change", () => {
    const draft = updateDraftComponentTraining(makeTwoComponentDraft(), "encoder", {
      frozen: true,
      initCheckpoint: "encoder.ckpt",
    });

    const renamed = renameDraftComponent(draft, "encoder", "encoder_v2");
    expect((renamed.task as Record<string, any>).freeze.modules).toEqual(["encoder_v2"]);
    expect((renamed.task as Record<string, any>).init_components.encoder_v2.checkpoint).toBe("encoder.ckpt");

    const removed = removeDraftComponent(renamed, "encoder_v2");
    expect((removed.task as Record<string, any>).freeze.modules).toEqual([]);
    expect((removed.task as Record<string, any>).init_components).toEqual({});
  });

  it("removes a component and reindexes remaining component order", () => {
    const updated = removeDraftComponent(makeTwoComponentDraft(), "encoder");

    expect((updated.components as unknown[])).toHaveLength(1);
    expect(component(updated, "decoder").order).toBe(0);
  });

  it("sets and updates the single datamodule and loss nodes", () => {
    const withDataModule = setDraftDataModuleFromCatalog(makeDraft(), {
      name: "DataModule",
      module: "tests",
      target: "tests.DataModule",
      doc: "",
      batch_interface: { outputs: {} },
      default_params: { batch_size: 8 },
    });
    const withLoss = setDraftLossFromCatalog(withDataModule, {
      name: "Loss",
      module: "tests",
      target: "tests.Loss",
      doc: "",
      loss_interface: { inputs: {} },
      path_params: { "pred.result": "prediction_path" },
      default_params: { kl: 0.001 },
    });
    const updated = updateDraftSpecialNodeParam(withLoss, "task.loss", "kl", 0.01);

    expect((updated.datamodule as Record<string, any>).target).toBe("tests.DataModule");
    expect((updated.datamodule as Record<string, any>).params).toEqual({ batch_size: 8 });
    expect((updated.loss as Record<string, any>).params).toEqual({ kl: 0.01 });
    expect((updated.loss as Record<string, any>).path_params).toEqual({ "pred.result": "prediction_path" });
    expect(removeDraftSpecialNode(updated, "datamodule").datamodule).toBeUndefined();
  });

  it("updates nested datamodule parameters from flattened editor paths", () => {
    const withDataModule = setDraftDataModuleFromCatalog(makeDraft(), {
      name: "NPZDataModule",
      module: "datamodule.npz",
      target: "datamodule.npz.NPZDataModule",
      doc: "",
      batch_interface: { outputs: {} },
      default_params: {
        root: "",
        train_dataset: {
          num_surface: null,
        },
      },
    });

    const updated = updateDraftSpecialNodeParam(
      withDataModule,
      "datamodule",
      "train_dataset.num_surface",
      2048,
    );

    expect((updated.datamodule as Record<string, any>).params).toEqual({
      root: "",
      train_dataset: {
        num_surface: 2048,
      },
    });
  });
});

function makeDraft(): ConfigDraft {
  return {
    schema_version: "gui.session.v1",
    metadata: { experiment_name: "visual_test" },
    components: [
      {
        name: "encoder",
        target: "model.Encoder",
        params: { d_model: 32 },
        inputs: { points: "batch.points" },
        outputs: { latent: "vae.latent" },
      },
    ],
  };
}

function makeTwoComponentDraft(): ConfigDraft {
  return {
    schema_version: "gui.session.v1",
    metadata: { experiment_name: "visual_test" },
    components: [
      {
        name: "encoder",
        target: "model.Encoder",
        order: 0,
        inputs: { points: "batch.points" },
        outputs: { latent: "encoder.latent" },
      },
      {
        name: "decoder",
        target: "model.Decoder",
        order: 1,
        inputs: { latent: "encoder.latent" },
        outputs: {},
      },
    ],
  };
}

function component(draft: ConfigDraft, name: string): Record<string, any> {
  return (draft.components as Array<Record<string, any>>).find((item) => item.name === name) ?? {};
}
