import type { GraphDiagnostic } from "./graphContract";

export interface GuiSession {
  schema_version: string;
  metadata?: {
    experiment_name?: string;
    [key: string]: unknown;
  };
  datamodule?: unknown;
  components?: unknown[];
  loss?: unknown;
  [key: string]: unknown;
}

export type ConfigDraft = GuiSession;

export interface CompileBridgeResponse {
  ok: boolean;
  exitCode: number;
  configPath: string;
  stdout: string;
  stderr: string;
  diagnostics: GraphDiagnostic[];
  files: {
    configYaml?: string;
  };
}

type FetchLike = typeof fetch;

export async function compileGuiSession(
  session: GuiSession,
  outputPathOrFetch?: string | FetchLike,
  fetchImpl: FetchLike = fetch,
): Promise<CompileBridgeResponse> {
  const outputPath = typeof outputPathOrFetch === "string" ? outputPathOrFetch : undefined;
  const requester = typeof outputPathOrFetch === "function" ? outputPathOrFetch : fetchImpl;
  const response = await requester("/api/gui/compile-config", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ session, outputPath }),
  });
  const payload = (await response.json()) as CompileBridgeResponse | { error?: string };
  if (!response.ok) {
    if (isCompileBridgeResponse(payload)) {
      return payload;
    }
    throw new Error("error" in payload && payload.error ? payload.error : `配置编译失败: HTTP ${response.status}`);
  }
  return payload as CompileBridgeResponse;
}

export const compileConfigDraft = compileGuiSession;

function isCompileBridgeResponse(payload: CompileBridgeResponse | { error?: string }): payload is CompileBridgeResponse {
  return (
    typeof payload === "object" &&
    payload !== null &&
    "ok" in payload &&
    "exitCode" in payload &&
    "configPath" in payload &&
    "files" in payload
  );
}
