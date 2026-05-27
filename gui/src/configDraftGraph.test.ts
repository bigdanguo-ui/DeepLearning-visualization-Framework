import { describe, expect, it } from "vitest";
import { graphFromConfigDraft } from "./configDraftGraph";
import type { ComponentCatalogDocument } from "./componentCatalogClient";
import type { ConfigDraft } from "./configCompilerClient";

describe("graphFromConfigDraft", () => {
  it("renders config draft components and edges immediately without compiling yaml", () => {
    const graph = graphFromConfigDraft(makeDraft(), makeCatalog());

    expect(graph.metadata).toMatchObject({
      config_path: "frontend-session",
      generator: "gui.session_preview",
      session_preview: true,
      resolved: false,
    });
    expect(graph.nodes.map((node) => node.id)).toEqual(["datamodule", "encoder", "decoder", "task.loss"]);
    expect(graph.nodes[0]).toMatchObject({
      id: "datamodule",
      target: "tests.DataModule",
      outputs: [{ name: "points", path: "batch.points", required: true }],
    });
    expect(graph.nodes[1]).toMatchObject({
      id: "encoder",
      target: "tests.Encoder",
      training: { frozen: true, init_checkpoint: "encoder.ckpt", strict_load: false },
      params: { d_model: 32 },
      inputs: [{ name: "points", path: "batch.points", required: true }],
      outputs: [{ name: "latent", path: "vae.latent", required: true }],
    });
    expect(graph.nodes[2]).toMatchObject({
      id: "decoder",
      training: { frozen: false, init_checkpoint: null, strict_load: true },
    });
    expect(graph.edges.map((edge) => [edge.source.component, edge.target.component, edge.target.path])).toEqual([
      ["datamodule", "encoder", "batch.points"],
      ["encoder", "decoder", "vae.latent"],
      ["decoder", "task.loss", "pred.result"],
    ]);
  });

  it("keeps interface ports visible when the draft has no mapping yet", () => {
    const draft = makeDraft();
    (draft.components?.[0] as Record<string, unknown>).inputs = {};

    const graph = graphFromConfigDraft(draft, makeCatalog());

    expect(graph.nodes[1].inputs).toMatchObject([{ name: "points", path: null, required: true }]);
    expect(graph.edges).toHaveLength(2);
  });
});

function makeDraft(): ConfigDraft {
  return {
    schema_version: "gui.session.v1",
    metadata: { experiment_name: "visual_test" },
    datamodule: {
      target: "tests.DataModule",
      params: {},
    },
    components: [
      {
        name: "encoder",
        target: "tests.Encoder",
        order: 0,
        params: { d_model: 32 },
        inputs: { points: "batch.points" },
        outputs: { latent: "vae.latent" },
      },
      {
        name: "decoder",
        target: "tests.Decoder",
        order: 1,
        inputs: { latent: "vae.latent" },
        outputs: { result: "pred.result" },
      },
    ],
    task: {
      freeze: { default: false, modules: ["encoder"], trainable_modules: [] },
      init_components: {
        encoder: { checkpoint: "encoder.ckpt", strict_load: false },
      },
    },
    loss: {
      target: "tests.Loss",
      params: { prediction_path: "pred.result" },
      path_params: { "pred.result": "prediction_path" },
    },
  };
}

function makeCatalog(): ComponentCatalogDocument {
  return {
    schema_version: "gui.component_catalog.v1",
    metadata: {},
    datamodules: [
      {
        name: "DataModule",
        module: "tests",
        target: "tests.DataModule",
        doc: "",
        batch_interface: {
          outputs: {
            points: {
              role: "point_cloud",
              shape: ["B", "N", 3],
              dtype: "float32",
              constraints: [],
              required: true,
              description: "",
            },
          },
        },
        default_params: {},
      },
    ],
    components: [
      {
        name: "Encoder",
        module: "tests",
        target: "tests.Encoder",
        doc: "",
        interface: {
          inputs: {
            points: {
              role: "point_cloud",
              shape: ["B", "N", 3],
              dtype: "float32",
              constraints: [],
              required: true,
              description: "",
            },
          },
          outputs: {
            latent: {
              role: "latent",
              shape: ["B", "D"],
              dtype: "float32",
              constraints: [],
              required: true,
              description: "",
            },
          },
        },
        structure: null,
        default_params: {},
      },
      {
        name: "Decoder",
        module: "tests",
        target: "tests.Decoder",
        doc: "",
        interface: {
          inputs: {
            latent: {
              role: "latent",
              shape: ["B", "D"],
              dtype: "float32",
              constraints: [],
              required: true,
              description: "",
            },
          },
          outputs: {
            result: {
              role: "prediction",
              shape: ["B", "N", "C"],
              dtype: "float32",
              constraints: [],
              required: true,
              description: "",
            },
          },
        },
        structure: null,
        default_params: {},
      },
    ],
    losses: [
      {
        name: "Loss",
        module: "tests",
        target: "tests.Loss",
        doc: "",
        loss_interface: {
          inputs: {
            "pred.result": {
              role: "prediction",
              shape: ["B", "N", "C"],
              dtype: "float32",
              constraints: [],
              required: true,
              description: "",
            },
          },
        },
        path_params: { "pred.result": "prediction_path" },
        default_params: { prediction_path: "pred.result" },
      },
    ],
  };
}
