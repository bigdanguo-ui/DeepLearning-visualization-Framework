import { describe, expect, it } from "vitest";
import {
  importConfigPath,
  sessionFromImportResponse,
  type ImportBridgeResponse,
} from "./configImportClient";

describe("importConfigPath", () => {
  it("posts a local config path to the bridge", async () => {
    const expected: ImportBridgeResponse = {
      ok: true,
      exitCode: 0,
      stdout: "imported",
      stderr: "",
      session: {
        schema_version: "gui.session.v1",
        metadata: { experiment_name: "source" },
        components: [],
      },
      diagnostics: [],
    };
    const calls: Array<{ url: string; init: RequestInit }> = [];

    const response = await importConfigPath({ configPath: "configs/source.yaml" }, async (url, init) => {
      calls.push({ url: String(url), init: init ?? {} });
      return new Response(JSON.stringify(expected), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      });
    });

    expect(response).toEqual(expected);
    expect(calls[0].url).toBe("/api/gui/import-config");
    expect(calls[0].init.method).toBe("POST");
    expect(JSON.parse(String(calls[0].init.body))).toEqual({ configPath: "configs/source.yaml" });
  });

  it("parses returned frontend session", () => {
    const response: ImportBridgeResponse = {
      ok: true,
      exitCode: 0,
      stdout: "",
      stderr: "",
      session: {
        schema_version: "gui.session.v1",
        metadata: { experiment_name: "source" },
        components: [],
      },
      diagnostics: [],
    };

    expect(sessionFromImportResponse(response).metadata?.experiment_name).toBe("source");
  });
});
