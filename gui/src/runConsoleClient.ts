import type { GuiJobEvent, GuiJobOutputManifest, JobStatus, JobType } from "./runConsoleState";

type FetchLike = typeof fetch;

export interface StartGuiJobRequest {
  pageId: string;
  jobType: JobType;
  configPath: string;
  outputRoot?: string;
}

export interface StartGuiJobResponse {
  ok: boolean;
  jobId: string;
  pageId: string;
  jobType: JobType;
  status: JobStatus;
}

export interface GuiJobEventsResponse {
  ok: boolean;
  jobId: string;
  next: number;
  status: JobStatus;
  events: GuiJobEvent[];
}

export interface StopGuiJobRequest {
  jobId: string;
  mode: "graceful" | "force";
}

export interface StopGuiJobResponse {
  ok: boolean;
  jobId: string;
  mode: "graceful" | "force";
  signal: string;
}

export interface GuiJobOutputsResponse {
  ok: boolean;
  jobId: string;
  outputDir: string;
  manifest: GuiJobOutputManifest;
  stdout: string;
  stderr: string;
}

export async function startGuiJob(
  request: StartGuiJobRequest,
  fetchImpl: FetchLike = fetch,
): Promise<StartGuiJobResponse> {
  return postJson("/api/gui/run-jobs", request, fetchImpl);
}

export async function getGuiJobEvents(
  request: { jobId: string; after?: number },
  fetchImpl: FetchLike = fetch,
): Promise<GuiJobEventsResponse> {
  const params = new URLSearchParams();
  if (request.after !== undefined) {
    params.set("after", String(request.after));
  }
  const suffix = params.toString() ? `?${params}` : "";
  const response = await fetchImpl(`/api/gui/run-jobs/${encodeURIComponent(request.jobId)}/events${suffix}`);
  return parseJsonResponse(response);
}

export async function stopGuiJob(
  request: StopGuiJobRequest,
  fetchImpl: FetchLike = fetch,
): Promise<StopGuiJobResponse> {
  return postJson(`/api/gui/run-jobs/${encodeURIComponent(request.jobId)}/stop`, { mode: request.mode }, fetchImpl);
}

export async function getGuiJobOutputs(
  request: { jobId: string },
  fetchImpl: FetchLike = fetch,
): Promise<GuiJobOutputsResponse> {
  const response = await fetchImpl(`/api/gui/run-jobs/${encodeURIComponent(request.jobId)}/outputs`);
  return parseJsonResponse(response);
}

async function postJson<T>(url: string, body: unknown, fetchImpl: FetchLike): Promise<T> {
  const response = await fetchImpl(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  return parseJsonResponse(response);
}

async function parseJsonResponse<T>(response: Response): Promise<T> {
  const payload = (await response.json()) as T | { error?: string };
  if (!response.ok) {
    const message =
      typeof payload === "object" && payload !== null && "error" in payload && payload.error
        ? payload.error
        : `GUI 作业请求失败: HTTP ${response.status}`;
    throw new Error(message);
  }
  return payload as T;
}
