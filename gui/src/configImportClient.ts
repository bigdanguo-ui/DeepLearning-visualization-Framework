import type { GuiSession } from "./configCompilerClient";
import type { GraphDiagnostic } from "./graphContract";

export interface ImportBridgeResponse {
  ok: boolean;
  exitCode: number;
  stdout: string;
  stderr: string;
  session?: GuiSession;
  diagnostics: GraphDiagnostic[];
}

export interface ImportBridgeRequest {
  configPath: string;
}

type FetchLike = typeof fetch;

export async function importConfigPath(
  request: ImportBridgeRequest,
  fetchImpl: FetchLike = fetch,
): Promise<ImportBridgeResponse> {
  const response = await fetchImpl("/api/gui/import-config", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(request),
  });
  const payload = (await response.json()) as ImportBridgeResponse | { error?: string };
  if (!response.ok) {
    if (isImportBridgeResponse(payload)) {
      return payload;
    }
    throw new Error("error" in payload && payload.error ? payload.error : `配置导入失败: HTTP ${response.status}`);
  }
  return payload as ImportBridgeResponse;
}

export function sessionFromImportResponse(response: ImportBridgeResponse): GuiSession {
  if (!response.session) {
    throw new Error("导入响应缺少前端会话。");
  }
  if (response.session.schema_version !== "gui.session.v1") {
    throw new Error(`不支持的 session schema_version: ${String(response.session.schema_version)}`);
  }
  return response.session;
}

export const draftFromImportResponse = sessionFromImportResponse;

function isImportBridgeResponse(payload: ImportBridgeResponse | { error?: string }): payload is ImportBridgeResponse {
  return (
    typeof payload === "object" &&
    payload !== null &&
    "ok" in payload &&
    "exitCode" in payload &&
    "session" in payload
  );
}
