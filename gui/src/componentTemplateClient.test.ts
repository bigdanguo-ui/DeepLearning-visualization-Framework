import { describe, expect, it } from "vitest";
import { deleteComponentTemplate, saveComponentTemplate } from "./componentTemplateClient";

describe("component template client", () => {
  it("posts template save requests to the local bridge", async () => {
    const calls: Array<{ url: string; init: RequestInit }> = [];

    const response = await saveComponentTemplate(
      {
        templateName: "surface_template",
        componentNames: ["encoder"],
        session: {
          schema_version: "gui.session.v1",
          metadata: { experiment_name: "visual_test" },
          components: [],
        },
      },
      async (url, init) => {
        calls.push({ url: String(url), init: init ?? {} });
        return new Response(
          JSON.stringify({
            ok: true,
            exitCode: 0,
            stdout: "{}",
            stderr: "",
            templatePath: "configs/component_templates/surface_template.yaml",
            templates: [],
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      },
    );

    expect(response.ok).toBe(true);
    expect(calls[0].url).toBe("/api/gui/component-template/save");
    expect(JSON.parse(String(calls[0].init.body))).toMatchObject({
      templateName: "surface_template",
      componentNames: ["encoder"],
    });
  });

  it("posts template delete requests to the local bridge", async () => {
    const calls: Array<{ url: string; init: RequestInit }> = [];

    await deleteComponentTemplate(
      { templateName: "surface_template" },
      async (url, init) => {
        calls.push({ url: String(url), init: init ?? {} });
        return new Response(
          JSON.stringify({
            ok: true,
            exitCode: 0,
            stdout: "{}",
            stderr: "",
            templates: [],
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      },
    );

    expect(calls[0].url).toBe("/api/gui/component-template/delete");
    expect(JSON.parse(String(calls[0].init.body))).toEqual({ templateName: "surface_template" });
  });
});
