import type { CompileBridgeResponse, GuiSession } from "./configCompilerClient";
import type { GraphDiagnostic } from "./graphContract";

export function parseGuiSessionText(text: string): GuiSession {
  const parsed = JSON.parse(text) as GuiSession;
  if (parsed.schema_version !== "gui.session.v1") {
    throw new Error(`不支持的 session schema_version: ${String(parsed.schema_version)}`);
  }
  return parsed;
}

export function experimentNameOfSession(session: GuiSession): string {
  return String(session.metadata?.experiment_name ?? "");
}

export function compileDiagnosticsFromResponse(response: CompileBridgeResponse): GraphDiagnostic[] {
  return response.diagnostics ?? [];
}

export const parseConfigDraftText = parseGuiSessionText;
export const experimentNameOfDraft = experimentNameOfSession;
