import { describe, expect, it } from "vitest";
import {
  compileDiagnosticsFromResponse,
  experimentNameOfSession,
  parseGuiSessionText,
} from "./configDraft";
import type { CompileBridgeResponse } from "./configCompilerClient";

describe("GUI session helpers", () => {
  it("parses a frontend session and exposes the GUI experiment name", () => {
    const session = parseGuiSessionText(
      JSON.stringify({
        schema_version: "gui.session.v1",
        metadata: { experiment_name: "visual_occ" },
        components: [],
      }),
    );

    expect(experimentNameOfSession(session)).toBe("visual_occ");
  });

  it("rejects unsupported session schema versions", () => {
    expect(() =>
      parseGuiSessionText(
        JSON.stringify({
          schema_version: "gui.graph.v1",
          metadata: { experiment_name: "wrong" },
        }),
      ),
    ).toThrow("不支持的 session schema_version");
  });

  it("reads structured compiler diagnostics from a failed compiler response", () => {
    const response: CompileBridgeResponse = {
      ok: false,
      exitCode: 1,
      configPath: "D:/repo/outputs/gui/visual_occ/config.yaml",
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

    const diagnostics = compileDiagnosticsFromResponse(response);

    expect(diagnostics).toHaveLength(1);
    expect(diagnostics[0].code).toBe("MissingInputSource");
  });
});
