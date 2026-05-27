import type { CatalogTemplate } from "./componentCatalogClient";
import type { GuiSession } from "./configCompilerClient";

export interface TemplateBridgeResponse {
  ok: boolean;
  exitCode: number;
  stdout: string;
  stderr: string;
  templatePath?: string;
  templates: CatalogTemplate[];
  error?: string;
}

type FetchLike = typeof fetch;

export async function saveComponentTemplate(
  request: {
    session: GuiSession;
    templateName: string;
    componentNames: string[];
  },
  fetchImpl: FetchLike = fetch,
): Promise<TemplateBridgeResponse> {
  return postTemplateRequest("/api/gui/component-template/save", request, fetchImpl);
}

export async function deleteComponentTemplate(
  request: { templateName: string },
  fetchImpl: FetchLike = fetch,
): Promise<TemplateBridgeResponse> {
  return postTemplateRequest("/api/gui/component-template/delete", request, fetchImpl);
}

async function postTemplateRequest(
  url: string,
  body: unknown,
  fetchImpl: FetchLike,
): Promise<TemplateBridgeResponse> {
  const response = await fetchImpl(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const payload = (await response.json()) as TemplateBridgeResponse | { error?: string };
  if (!response.ok) {
    if (isTemplateBridgeResponse(payload)) {
      return payload;
    }
    throw new Error("error" in payload && payload.error ? payload.error : `组件组合模板操作失败: HTTP ${response.status}`);
  }
  return payload as TemplateBridgeResponse;
}

function isTemplateBridgeResponse(payload: TemplateBridgeResponse | { error?: string }): payload is TemplateBridgeResponse {
  return (
    typeof payload === "object" &&
    payload !== null &&
    "ok" in payload &&
    "exitCode" in payload &&
    "templates" in payload
  );
}
