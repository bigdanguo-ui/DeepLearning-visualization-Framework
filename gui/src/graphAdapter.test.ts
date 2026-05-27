import { describe, expect, it } from "vitest";
import { toReactFlowGraph } from "./graphAdapter";
import type { GraphDocument } from "./graphContract";

describe("toReactFlowGraph", () => {
  it("maps graph json nodes, edges, groups, and diagnostics to React Flow data", () => {
    const graph: GraphDocument = {
      schema_version: "gui.graph.v1",
      metadata: { config_path: "configs/test.yaml" },
      groups: [
        {
          id: "occ_encoder",
          kind: "component_template",
          template: "single_point_embed",
          prefix: "occ_encoder",
          node_ids: ["occ_encoder.point_embed"],
        },
      ],
      nodes: [
        {
          id: "occ_encoder.point_embed",
          name: "occ_encoder.point_embed",
          order: 0,
          target: "tests.PointEmbed",
          enabled: true,
          params: { d_model: 16 },
          template: { name: "single_point_embed", prefix: "occ_encoder", stage: "point_embed" },
          structure: {
            sections: [
              {
                name: "input_projection",
                role: "point embedding",
                params: ["d_model"],
                repeat_from: null,
                description: "把点坐标投影到 token 特征。",
              },
            ],
          },
          inputs: [
            {
              name: "points",
              path: "batch.pts_surface",
              required: true,
              spec: { role: "point_cloud", shape: ["B", "N", 3], dtype: "float32", constraints: [] },
            },
          ],
          outputs: [
            {
              name: "tokens",
              path: "occ.tokens",
              required: true,
              spec: { role: "decoder_feature", shape: ["B", "N", "C"], dtype: "float32", constraints: [] },
            },
          ],
        },
      ],
      edges: [
        {
          id: "edge:batch.pts_surface->occ_encoder.point_embed.points",
          source: { component: null, port: null, path: "batch.pts_surface" },
          target: { component: "occ_encoder.point_embed", port: "points", path: "batch.pts_surface" },
          status: "ok",
          diagnostic_ids: [],
        },
      ],
      diagnostics: [],
    };

    const result = toReactFlowGraph(graph);
    const externalNode = result.nodes.find((node) => node.id === "input:batch.pts_surface");
    const packageNode = result.nodes.find((node) => node.id === "occ_encoder");
    const componentNode = result.nodes.find((node) => node.id === "occ_encoder.point_embed");

    expect(result.nodes).toHaveLength(3);
    expect(externalNode).toMatchObject({
      id: "input:batch.pts_surface",
      type: "externalInput",
      data: { label: "batch.pts_surface", path: "batch.pts_surface" },
    });
    expect(packageNode).toMatchObject({
      id: "occ_encoder",
      type: "packageGroup",
      data: {
        label: "occ_encoder",
        template: "single_point_embed",
        count: 1,
        members: [{ id: "occ_encoder.point_embed", label: "occ_encoder.point_embed", status: "ok" }],
      },
      draggable: true,
    });
    expect(componentNode).toMatchObject({
      id: "occ_encoder.point_embed",
      type: "component",
      parentId: "occ_encoder",
      extent: "parent",
      data: {
        label: "occ_encoder.point_embed",
        target: "tests.PointEmbed",
        group: "occ_encoder",
        status: "ok",
        params: { d_model: 16 },
        structure: {
          sections: [
            {
              name: "input_projection",
              role: "point embedding",
              params: ["d_model"],
              repeat_from: null,
              description: "把点坐标投影到 token 特征。",
            },
          ],
        },
      },
    });
    expect(result.edges[0]).toMatchObject({
      id: "edge:batch.pts_surface->occ_encoder.point_embed.points",
      source: "input:batch.pts_surface",
      target: "occ_encoder.point_embed",
      type: "step",
      data: { status: "ok", path: "batch.pts_surface" },
    });
  });

  it("collapses template groups into package nodes and aggregates crossing edges", () => {
    const graph: GraphDocument = {
      schema_version: "gui.graph.v1",
      metadata: { config_path: "configs/test.yaml" },
      groups: [
        {
          id: "occ_encoder",
          kind: "component_template",
          template: "single_point_embed",
          prefix: "occ_encoder",
          node_ids: ["occ_encoder.point_embed"],
        },
      ],
      nodes: [
        {
          id: "occ_encoder.point_embed",
          name: "occ_encoder.point_embed",
          order: 0,
          target: "tests.PointEmbed",
          enabled: true,
          template: { name: "single_point_embed", prefix: "occ_encoder", stage: "point_embed" },
          inputs: [
            {
              name: "points",
              path: "batch.pts_surface",
              required: true,
              spec: { role: "point_cloud", shape: ["B", "N", 3], dtype: "float32", constraints: [] },
            },
          ],
          outputs: [
            {
              name: "tokens",
              path: "occ.tokens",
              required: true,
              spec: { role: "decoder_feature", shape: ["B", "N", "C"], dtype: "float32", constraints: [] },
            },
          ],
        },
      ],
      edges: [
        {
          id: "edge:batch.pts_surface->occ_encoder.point_embed.points",
          source: { component: null, port: null, path: "batch.pts_surface" },
          target: { component: "occ_encoder.point_embed", port: "points", path: "batch.pts_surface" },
          status: "ok",
          diagnostic_ids: [],
        },
      ],
      diagnostics: [],
    };

    const result = toReactFlowGraph(graph, { collapsedGroupIds: new Set(["occ_encoder"]) });

    expect(result.nodes.map((node) => node.id)).toEqual(["input:batch.pts_surface", "occ_encoder"]);
    expect(result.nodes[1]).toMatchObject({
      id: "occ_encoder",
      type: "packageGroup",
      data: { collapsed: true },
    });
    expect(result.edges).toHaveLength(1);
    expect(result.edges[0]).toMatchObject({
      id: "group-edge:input:batch.pts_surface->occ_encoder",
      source: "input:batch.pts_surface",
      target: "occ_encoder",
      type: "step",
      data: { status: "ok", path: "batch.pts_surface" },
    });
  });

  it("keeps component edges attached to their exact source and target ports", () => {
    const graph: GraphDocument = {
      schema_version: "gui.graph.v1",
      metadata: { config_path: "frontend-session" },
      groups: [],
      nodes: [
        {
          id: "producer",
          name: "producer",
          order: 0,
          target: "tests.Producer",
          enabled: true,
          inputs: [],
          outputs: [
            {
              name: "latent",
              path: "vae.latent",
              required: true,
              spec: { role: "latent", shape: ["B", "D"], dtype: "float32", constraints: [] },
            },
            {
              name: "tokens",
              path: "vae.tokens",
              required: true,
              spec: { role: "tokens", shape: ["B", "N", "C"], dtype: "float32", constraints: [] },
            },
          ],
        },
        {
          id: "consumer",
          name: "consumer",
          order: 1,
          target: "tests.Consumer",
          enabled: true,
          inputs: [
            {
              name: "z",
              path: "vae.latent",
              required: true,
              spec: { role: "latent", shape: ["B", "D"], dtype: "float32", constraints: [] },
            },
            {
              name: "features",
              path: "vae.tokens",
              required: true,
              spec: { role: "tokens", shape: ["B", "N", "C"], dtype: "float32", constraints: [] },
            },
          ],
          outputs: [],
        },
      ],
      edges: [
        {
          id: "edge:producer.latent->consumer.z",
          source: { component: "producer", port: "latent", path: "vae.latent" },
          target: { component: "consumer", port: "z", path: "vae.latent" },
          status: "ok",
          diagnostic_ids: [],
        },
        {
          id: "edge:producer.tokens->consumer.features",
          source: { component: "producer", port: "tokens", path: "vae.tokens" },
          target: { component: "consumer", port: "features", path: "vae.tokens" },
          status: "ok",
          diagnostic_ids: [],
        },
      ],
      diagnostics: [],
    };

    const result = toReactFlowGraph(graph);

    expect(result.nodes.map((node) => node.id)).toEqual(["producer", "consumer"]);
    expect(result.edges).toHaveLength(2);
    expect(result.edges[0]).toMatchObject({
      source: "producer",
      target: "consumer",
      sourceHandle: "out:latent",
      targetHandle: "in:z",
      data: { path: "vae.latent" },
    });
    expect(result.edges[1]).toMatchObject({
      source: "producer",
      target: "consumer",
      sourceHandle: "out:tokens",
      targetHandle: "in:features",
      data: { path: "vae.tokens" },
    });
    expect(result.edges[0].data?.color).not.toEqual(result.edges[1].data?.color);
  });

  it("marks the selected edge so React Flow can delete and highlight it", () => {
    const graph: GraphDocument = {
      schema_version: "gui.graph.v1",
      metadata: { config_path: "frontend-session" },
      groups: [],
      nodes: [
        {
          id: "producer",
          name: "producer",
          order: 0,
          target: "tests.Producer",
          enabled: true,
          inputs: [],
          outputs: [
            {
              name: "latent",
              path: "vae.latent",
              required: true,
              spec: { role: "latent", shape: ["B", "D"], dtype: "float32", constraints: [] },
            },
          ],
        },
        {
          id: "consumer",
          name: "consumer",
          order: 1,
          target: "tests.Consumer",
          enabled: true,
          inputs: [
            {
              name: "z",
              path: "vae.latent",
              required: true,
              spec: { role: "latent", shape: ["B", "D"], dtype: "float32", constraints: [] },
            },
          ],
          outputs: [],
        },
      ],
      edges: [
        {
          id: "edge:producer.latent->consumer.z",
          source: { component: "producer", port: "latent", path: "vae.latent" },
          target: { component: "consumer", port: "z", path: "vae.latent" },
          status: "ok",
          diagnostic_ids: [],
        },
      ],
      diagnostics: [],
    };

    const result = toReactFlowGraph(graph, {
      selectedEdgeId: "edge:producer.latent->consumer.z",
      canEditDraft: true,
    });

    expect(result.edges[0]).toMatchObject({
      selected: true,
      selectable: true,
      deletable: true,
    });
    expect(result.edges[0].style).toMatchObject({
      stroke: "#15131f",
      strokeWidth: 4,
    });
  });

  it("applies saved canvas positions without changing graph semantics", () => {
    const graph: GraphDocument = {
      schema_version: "gui.graph.v1",
      metadata: { config_path: "configs/test.yaml" },
      groups: [],
      nodes: [
        {
          id: "encoder",
          name: "encoder",
          order: 0,
          target: "tests.Encoder",
          enabled: true,
          inputs: [],
          outputs: [],
        },
      ],
      edges: [],
      diagnostics: [],
    };

    const result = toReactFlowGraph(graph, { nodePositions: { encoder: { x: 96, y: 128 } } });

    expect(result.nodes[0]).toMatchObject({
      id: "encoder",
      position: { x: 96, y: 128 },
    });
  });
});
