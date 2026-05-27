import { describe, expect, it } from "vitest";
import { compileGuiSession, type CompileBridgeResponse } from "./configCompilerClient";

describe("compileGuiSession", () => {
  it("posts a frontend session to the local bridge and returns the compiler response", async () => {
    const expected: CompileBridgeResponse = {
      ok: true,
      exitCode: 0,
      configPath: "D:/repo/outputs/gui/visual_test/config.yaml",
      stdout: "{}",
      stderr: "",
      diagnostics: [],
      files: {
        configYaml: "experiment:\n  name: visual_test\n",
      },
    };
    const calls: Array<{ url: string; init: RequestInit }> = [];

    const response = await compileGuiSession(
      {
        schema_version: "gui.session.v1",
        metadata: { experiment_name: "visual_test" },
        components: [],
      },
      async (url, init) => {
        calls.push({ url: String(url), init: init ?? {} });
        return new Response(JSON.stringify(expected), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      },
    );

    expect(response).toEqual(expected);
    expect(calls).toHaveLength(1);
    expect(calls[0].url).toBe("/api/gui/compile-config");
    expect(calls[0].init.method).toBe("POST");
    expect(calls[0].init.headers).toEqual({ "Content-Type": "application/json" });
    expect(JSON.parse(String(calls[0].init.body))).toEqual({
      session: {
        schema_version: "gui.session.v1",
        metadata: { experiment_name: "visual_test" },
        components: [],
      },
    });
  });

  it("posts a custom repository-relative output path when provided", async () => {
    const calls: Array<{ url: string; init: RequestInit }> = [];

    await compileGuiSession(
      {
        schema_version: "gui.session.v1",
        metadata: { experiment_name: "visual_test" },
        components: [],
      },
      "configs/gui/custom.yaml",
      async (url, init) => {
        calls.push({ url: String(url), init: init ?? {} });
        return new Response(
          JSON.stringify({
            ok: true,
            exitCode: 0,
            configPath: "D:/repo/configs/gui/custom.yaml",
            stdout: "{}",
            stderr: "",
            diagnostics: [],
            files: {},
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      },
    );

    expect(JSON.parse(String(calls[0].init.body))).toMatchObject({
      outputPath: "configs/gui/custom.yaml",
    });
  });

  it("returns compiler diagnostics when the bridge reports a semantic compile failure", async () => {
    const expected: CompileBridgeResponse = {
      ok: false,
      exitCode: 1,
      configPath: "D:/repo/outputs/gui/visual_test/config.yaml",
      stdout: "",
      stderr: "",
      diagnostics: [
        {
          id: "diag-0001",
          severity: "error",
          code: "MissingInputSource",
          message: "输入缺失",
          component: "encoder",
          port: "points",
          path: "encoder.inputs.points",
          expected: null,
          actual: null,
        },
      ],
      files: {},
    };

    const response = await compileGuiSession(
      {
        schema_version: "gui.session.v1",
        metadata: { experiment_name: "visual_test" },
        components: [],
      },
      async () =>
        new Response(JSON.stringify(expected), {
          status: 422,
          headers: { "Content-Type": "application/json" },
        }),
    );

    expect(response).toEqual(expected);
  });

  it("throws a readable error when the bridge rejects the request", async () => {
    await expect(
      compileGuiSession(
        {
          schema_version: "gui.session.v1",
          metadata: { experiment_name: "bad/name" },
          components: [],
        },
        async () =>
          new Response(JSON.stringify({ ok: false, error: "session.metadata.experiment_name must be safe" }), {
            status: 400,
            headers: { "Content-Type": "application/json" },
          }),
      ),
    ).rejects.toThrow("session.metadata.experiment_name must be safe");
  });
});
