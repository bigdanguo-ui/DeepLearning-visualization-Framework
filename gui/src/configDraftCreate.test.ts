import { describe, expect, it } from "vitest";
import { addDraftComponentFromCatalog, createConfigDraft } from "./configDraftEditing";
import type { CatalogComponent } from "./componentCatalogClient";

describe("config draft creation", () => {
  it("creates an empty GUI session with a filesystem-safe experiment name", () => {
    const draft = createConfigDraft({
      experimentName: "visual_occ",
      displayName: "可视化 OCC",
    });

    expect(draft).toMatchObject({
      schema_version: "gui.session.v1",
      metadata: { experiment_name: "visual_occ", base_config_path: "configs/base_train.yaml" },
      experiment: { name: "visual_occ", display_name: "可视化 OCC" },
      components: [],
    });
  });

  it("rejects unsafe experiment names before creating a draft", () => {
    expect(() => createConfigDraft({ experimentName: "bad/name", displayName: "" })).toThrow("slug");
  });

  it("adds a catalog component with default outputs but no guessed inputs", () => {
    const draft = createConfigDraft({ experimentName: "visual_occ", displayName: "" });

    const updated = addDraftComponentFromCatalog(draft, pointEmbedComponent(), "surface.point_embed");

    expect(updated.components).toEqual([
      {
        name: "surface.point_embed",
        target: "tests.PointEmbed",
        order: 0,
        params: { d_model: 16 },
        inputs: {},
        outputs: { tokens: "surface.point_embed.tokens" },
      },
    ]);
  });

  it("adds duplicate catalog components with an automatic unique name", () => {
    const draft = createConfigDraft({ experimentName: "visual_occ", displayName: "" });

    const first = addDraftComponentFromCatalog(draft, pointEmbedComponent(), "surface.point_embed");
    const second = addDraftComponentFromCatalog(first, pointEmbedComponent(), "surface.point_embed");

    expect(second.components?.map((item) => String((item as Record<string, unknown>).name))).toEqual([
      "surface.point_embed",
      "surface.point_embed_2",
    ]);
    expect((second.components?.[1] as Record<string, any>).outputs).toEqual({
      tokens: "surface.point_embed_2.tokens",
    });
  });
});

function pointEmbedComponent(): CatalogComponent {
  return {
    name: "PointEmbed",
    module: "tests",
    target: "tests.PointEmbed",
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
        tokens: {
          role: "point_tokens",
          shape: ["B", "N", "C"],
          dtype: "float32",
          constraints: [],
          required: true,
          description: "",
        },
      },
    },
    structure: null,
    default_params: { d_model: 16 },
  };
}
