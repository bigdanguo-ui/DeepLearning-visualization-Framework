import type { GuiSession } from "./configCompilerClient";

export type JobType = "train" | "predict";
export type JobStatus = "starting" | "running" | "completed" | "failed" | "cancelled" | "killed";
export type RunnableConfigSource = "compile" | "import";

export interface RunnableConfigRef {
  configPath: string;
  source: RunnableConfigSource;
}

export interface MetricPoint {
  value: number;
  stage?: string;
  step?: number;
  epoch?: number;
}

export interface GuiJobOutputManifest {
  schema_version: "gui.job_outputs.v1";
  output_dir: string;
  files: {
    config?: string[];
    metadata?: string[];
    checkpoints?: string[];
    predict?: string[];
    logs?: string[];
    [key: string]: string[] | undefined;
  };
}

export interface RunJobSummary {
  jobId: string;
  jobType: JobType;
  status: JobStatus;
  configPath: string;
  outputDir: string;
  devices: string[];
  metrics: Record<string, MetricPoint[]>;
  outputManifest?: GuiJobOutputManifest;
}

export interface CanvasPageState {
  pageId: string;
  title: string;
  draft: GuiSession | null;
  compileState: "idle" | "dirty" | "success" | "error";
  runnableConfig: RunnableConfigRef | null;
  jobs: Record<string, RunJobSummary>;
}

export interface RunConsoleState {
  activePageId: string | null;
  pages: Record<string, CanvasPageState>;
}

export interface RunConsoleEvent {
  type: string;
  job_id: string;
  page_id: string;
  job_type?: JobType;
  metric?: string;
  value?: number;
  stage?: string;
  step?: number;
  epoch?: number;
  config_path?: string;
  output_dir?: string;
}

export type GuiJobEvent = RunConsoleEvent;

export function createRunConsoleState(): RunConsoleState {
  return {
    activePageId: null,
    pages: {},
  };
}

export function createCanvasPage({
  pageId,
  title,
  draft = null,
}: {
  pageId: string;
  title: string;
  draft?: GuiSession | null;
}): CanvasPageState {
  return {
    pageId,
    title,
    draft,
    compileState: "idle",
    runnableConfig: null,
    jobs: {},
  };
}

export function markPageRunnableConfig(
  state: RunConsoleState,
  pageId: string,
  config: RunnableConfigRef,
): RunConsoleState {
  return updatePage(state, pageId, (page) => ({
    ...page,
    compileState: "success",
    runnableConfig: { ...config },
  }));
}

export function markPageDirty(state: RunConsoleState, pageId: string): RunConsoleState {
  return updatePage(state, pageId, (page) => ({
    ...page,
    compileState: "dirty",
  }));
}

export function canStartRunJob(
  state: RunConsoleState,
  pageId: string,
): { ok: true } | { ok: false; reason: "missing_page" | "no_config" | "needs_compile"; message: string } {
  const page = state.pages[pageId];
  if (!page) {
    return { ok: false, reason: "missing_page", message: "画布页面不存在。" };
  }
  if (!page.runnableConfig) {
    return { ok: false, reason: "no_config", message: "当前画布没有可运行配置。" };
  }
  if (page.compileState === "dirty") {
    return { ok: false, reason: "needs_compile", message: "当前画布已修改，需要重新编译后才能运行。" };
  }
  return { ok: true };
}

export function registerStartedJob(
  state: RunConsoleState,
  pageId: string,
  job: {
    jobId: string;
    jobType: JobType;
    configPath: string;
    outputDir: string;
    devices?: string[];
  },
): RunConsoleState {
  return updatePage(state, pageId, (page) => ({
    ...page,
    jobs: {
      ...page.jobs,
      [job.jobId]: {
        jobId: job.jobId,
        jobType: job.jobType,
        status: "running",
        configPath: job.configPath,
        outputDir: job.outputDir,
        devices: [...(job.devices ?? [])],
        metrics: {},
      },
    },
  }));
}

export function applyRunConsoleEvent(state: RunConsoleState, event: RunConsoleEvent): RunConsoleState {
  const page = state.pages[event.page_id];
  if (!page) {
    return state;
  }
  const currentJob = page.jobs[event.job_id];
  const job = currentJob ?? {
    jobId: event.job_id,
    jobType: event.job_type ?? "train",
    status: "starting" as JobStatus,
    configPath: event.config_path ?? "",
    outputDir: event.output_dir ?? "",
    devices: [],
    metrics: {},
  };
  const nextJob = applyEventToJob(job, event);
  return updatePage(state, page.pageId, (activePage) => ({
    ...activePage,
    jobs: {
      ...activePage.jobs,
      [nextJob.jobId]: nextJob,
    },
  }));
}

export function attachJobOutputManifest(
  state: RunConsoleState,
  pageId: string,
  jobId: string,
  manifest: GuiJobOutputManifest,
): RunConsoleState {
  return updatePage(state, pageId, (page) => {
    const job = page.jobs[jobId];
    if (!job) {
      return page;
    }
    return {
      ...page,
      jobs: {
        ...page.jobs,
        [jobId]: {
          ...job,
          outputDir: manifest.output_dir || job.outputDir,
          outputManifest: manifest,
        },
      },
    };
  });
}

export function resourceConflictWarnings(state: RunConsoleState): Array<{
  device: string;
  jobIds: string[];
  pageIds: string[];
  message: string;
}> {
  const jobsByDevice = new Map<string, Array<{ pageId: string; jobId: string }>>();
  for (const page of Object.values(state.pages)) {
    for (const job of Object.values(page.jobs)) {
      if (!isActiveJob(job.status)) {
        continue;
      }
      for (const device of job.devices) {
        const jobs = jobsByDevice.get(device) ?? [];
        jobs.push({ pageId: page.pageId, jobId: job.jobId });
        jobsByDevice.set(device, jobs);
      }
    }
  }
  return Array.from(jobsByDevice.entries())
    .filter(([, jobs]) => jobs.length > 1)
    .map(([device, jobs]) => ({
      device,
      jobIds: jobs.map((job) => job.jobId),
      pageIds: jobs.map((job) => job.pageId),
      message: `设备 ${device} 同时被 ${jobs.length} 个活跃作业声明；GUI 只提示，不自动调度。`,
    }));
}

export function pageIndexSnapshot(state: RunConsoleState): {
  schema_version: "gui.page_index.v1";
  activePageId: string | null;
  pages: Array<{
    pageId: string;
    title: string;
    recentConfigPath: string | null;
    recentCompiledPath: string | null;
    jobs: Array<{ jobId: string; jobType: JobType; status: JobStatus; outputDir: string }>;
  }>;
} {
  return {
    schema_version: "gui.page_index.v1",
    activePageId: state.activePageId,
    pages: Object.values(state.pages).map((page) => ({
      pageId: page.pageId,
      title: page.title,
      recentConfigPath: page.runnableConfig?.configPath ?? null,
      recentCompiledPath: page.runnableConfig?.source === "compile" ? page.runnableConfig.configPath : null,
      jobs: Object.values(page.jobs).map((job) => ({
        jobId: job.jobId,
        jobType: job.jobType,
        status: job.status,
        outputDir: job.outputDir,
      })),
    })),
  };
}

export function isActiveJob(status: JobStatus): boolean {
  return status === "starting" || status === "running";
}

function updatePage(
  state: RunConsoleState,
  pageId: string,
  updater: (page: CanvasPageState) => CanvasPageState,
): RunConsoleState {
  const page = state.pages[pageId];
  if (!page) {
    return state;
  }
  return {
    ...state,
    pages: {
      ...state.pages,
      [pageId]: updater(page),
    },
  };
}

function applyEventToJob(job: RunJobSummary, event: RunConsoleEvent): RunJobSummary {
  if (event.type === "metric_updated" && event.metric && typeof event.value === "number") {
    return {
      ...job,
      metrics: {
        ...job.metrics,
        [event.metric]: [
          ...(job.metrics[event.metric] ?? []),
          {
            value: event.value,
            stage: event.stage,
            step: event.step,
            epoch: event.epoch,
          },
        ],
      },
    };
  }

  return {
    ...job,
    status: statusFromEvent(event.type, job.status),
    configPath: event.config_path ?? job.configPath,
    outputDir: event.output_dir ?? job.outputDir,
  };
}

function statusFromEvent(eventType: string, fallback: JobStatus): JobStatus {
  if (eventType === "job_started") {
    return "running";
  }
  if (eventType === "job_completed") {
    return "completed";
  }
  if (eventType === "job_failed") {
    return "failed";
  }
  if (eventType === "job_cancelled") {
    return "cancelled";
  }
  if (eventType === "job_killed") {
    return "killed";
  }
  return fallback;
}
