import { describe, expect, it } from "vitest";
import { loadComponentCatalog } from "./componentCatalogClient";

describe("loadComponentCatalog", () => {
  it("loads the component catalog from the local bridge", async () => {
    const catalog = await loadComponentCatalog(async (url, init) => {
      expect(url).toBe("/api/gui/component-catalog");
      expect(init?.method).toBe("GET");
      return new Response(
        JSON.stringify({
          schema_version: "gui.component_catalog.v1",
          metadata: {},
          datamodules: [],
          components: [{ target: "tests.PointEmbed", interface: { inputs: {}, outputs: {} } }],
          losses: [],
        }),
        { status: 200, headers: { "Content-Type": "application/json" } },
      );
    });

    expect(catalog.components[0].target).toBe("tests.PointEmbed");
  });

  it("rejects unsupported catalog schema versions", async () => {
    await expect(
      loadComponentCatalog(async () =>
        new Response(JSON.stringify({ schema_version: "wrong", datamodules: [], components: [], losses: [] }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        }),
      ),
    ).rejects.toThrow("component catalog");
  });
});
