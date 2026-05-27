import { describe, expect, it } from "vitest";
import { updateNode, updatePortPath } from "./graphEditing";
import type { GraphDocument } from "./graphContract";

describe("graphEditing", () => {
  it("updates editable node fields without changing stable ids", () => {
    const graph = makeGraph();

    const updated = updateNode(graph, "encoder", {
      name: "encoder_v2",
      target: "model.EncoderV2",
      enabled: false,
    });

    expect(updated.nodes[0]).toMatchObject({
      id: "encoder",
      name: "encoder_v2",
      target: "model.EncoderV2",
      enabled: false,
    });
    expect(updated.metadata.edited_in_gui).toBe(true);
    expect(graph.nodes[0].name).toBe("encoder");
  });

  it("updates input port paths and matching edge endpoint paths", () => {
    const graph = makeGraph();

    const updated = updatePortPath(graph, {
      componentId: "encoder",
      direction: "inputs",
      portName: "points",
      path: "batch.new_points",
    });

    expect(updated.nodes[0].inputs[0].path).toBe("batch.new_points");
    expect(updated.edges[0].target.path).toBe("batch.new_points");
    expect(updated.edges[0].source.path).toBe("batch.points");
  });

  it("updates output port paths and matching edge endpoint paths", () => {
    const graph = makeGraph();

    const updated = updatePortPath(graph, {
      componentId: "encoder",
      direction: "outputs",
      portName: "latent",
      path: "vae.latent_v2",
    });

    expect(updated.nodes[0].outputs[0].path).toBe("vae.latent_v2");
    expect(updated.edges[1].source.path).toBe("vae.latent_v2");
    expect(updated.edges[1].target.path).toBe("vae.latent");
  });
});

function makeGraph(): GraphDocument {
  return {
    schema_version: "gui.graph.v1",
    metadata: { config_path: "configs/test.yaml" },
    groups: [],
    nodes: [
      {
        id: "encoder",
        name: "encoder",
        order: 0,
        target: "model.Encoder",
        enabled: true,
        inputs: [
          {
            name: "points",
            path: "batch.points",
            required: true,
            spec: { role: "point_cloud", shape: ["B", "N", 3], dtype: "float32", constraints: [] },
          },
        ],
        outputs: [
          {
            name: "latent",
            path: "vae.latent",
            required: true,
            spec: { role: "latent_tokens", shape: ["B", "L", "D"], dtype: "float32", constraints: [] },
          },
        ],
      },
      {
        id: "decoder",
        name: "decoder",
        order: 1,
        target: "model.Decoder",
        enabled: true,
        inputs: [
          {
            name: "latent",
            path: "vae.latent",
            required: true,
            spec: { role: "latent_tokens", shape: ["B", "L", "D"], dtype: "float32", constraints: [] },
          },
        ],
        outputs: [],
      },
    ],
    edges: [
      {
        id: "edge:batch.points->encoder.points",
        source: { component: null, port: null, path: "batch.points" },
        target: { component: "encoder", port: "points", path: "batch.points" },
        status: "ok",
        diagnostic_ids: [],
      },
      {
        id: "edge:encoder.latent->decoder.latent",
        source: { component: "encoder", port: "latent", path: "vae.latent" },
        target: { component: "decoder", port: "latent", path: "vae.latent" },
        status: "ok",
        diagnostic_ids: [],
      },
    ],
    diagnostics: [],
  };
}
