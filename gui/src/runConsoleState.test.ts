import { describe, expect, it } from "vitest";
import {
  applyRunConsoleEvent,
  attachJobOutputManifest,
  canStartRunJob,
  createCanvasPage,
  createRunConsoleState,
  markPageDirty,
  markPageRunnableConfig,
  pageIndexSnapshot,
  registerStartedJob,
  resourceConflictWarnings,
} from "./runConsoleState";

describe("runConsoleState", () => {
  it("keeps runnable config per canvas page and blocks runs after edits", () => {
    let state = createRunConsoleState();
    state = {
      ...state,
      pages: {
        pageA: createCanvasPage({ pageId: "pageA", title: "实验 A" }),
        pageB: createCanvasPage({ pageId: "pageB", title: "实验 B" }),
      },
      activePageId: "pageA",
    };

    state = markPageRunnableConfig(state, "pageA", {
      configPath: "D:/repo/configs/a.yaml",
      source: "compile",
    });
    state = markPageRunnableConfig(state, "pageB", {
      configPath: "D:/repo/configs/b.yaml",
      source: "import",
    });
    state = markPageDirty(state, "pageA");

    expect(canStartRunJob(state, "pageA")).toEqual({
      ok: false,
      reason: "needs_compile",
      message: "当前画布已修改，需要重新编译后才能运行。",
    });
    expect(canStartRunJob(state, "pageB")).toEqual({ ok: true });
    expect(state.pages.pageA.runnableConfig?.configPath).toBe("D:/repo/configs/a.yaml");
    expect(state.pages.pageB.runnableConfig?.configPath).toBe("D:/repo/configs/b.yaml");
  });

  it("routes job events and scalar metrics to the matching canvas page", () => {
    let state = createRunConsoleState();
    state = {
      ...state,
      pages: {
        pageA: createCanvasPage({ pageId: "pageA", title: "实验 A" }),
        pageB: createCanvasPage({ pageId: "pageB", title: "实验 B" }),
      },
    };
    state = registerStartedJob(state, "pageA", {
      jobId: "job-a",
      jobType: "train",
      configPath: "D:/repo/configs/a.yaml",
      outputDir: "D:/repo/outputs/a",
      devices: ["cuda:0"],
    });

    state = applyRunConsoleEvent(state, {
      type: "metric_updated",
      job_id: "job-a",
      page_id: "pageA",
      metric: "loss",
      value: 0.25,
      stage: "train",
      step: 4,
      epoch: 1,
    });
    state = applyRunConsoleEvent(state, {
      type: "job_completed",
      job_id: "job-a",
      page_id: "pageA",
    });

    expect(state.pages.pageA.jobs["job-a"].status).toBe("completed");
    expect(state.pages.pageA.jobs["job-a"].metrics.loss).toEqual([
      { value: 0.25, stage: "train", step: 4, epoch: 1 },
    ]);
    expect(state.pages.pageB.jobs).toEqual({});
  });

  it("detects resource conflicts without scheduling or blocking jobs", () => {
    let state = createRunConsoleState();
    state = {
      ...state,
      pages: {
        pageA: createCanvasPage({ pageId: "pageA", title: "实验 A" }),
        pageB: createCanvasPage({ pageId: "pageB", title: "实验 B" }),
      },
    };
    state = registerStartedJob(state, "pageA", {
      jobId: "job-a",
      jobType: "train",
      configPath: "D:/repo/configs/a.yaml",
      outputDir: "D:/repo/outputs/a",
      devices: ["cuda:0"],
    });
    state = registerStartedJob(state, "pageB", {
      jobId: "job-b",
      jobType: "predict",
      configPath: "D:/repo/configs/b.yaml",
      outputDir: "D:/repo/outputs/b",
      devices: ["cuda:0"],
    });

    expect(resourceConflictWarnings(state)).toEqual([
      {
        device: "cuda:0",
        jobIds: ["job-a", "job-b"],
        pageIds: ["pageA", "pageB"],
        message: "设备 cuda:0 同时被 2 个活跃作业声明；GUI 只提示，不自动调度。",
      },
    ]);
    expect(canStartRunJob(state, "pageA")).toEqual({ ok: false, reason: "no_config", message: "当前画布没有可运行配置。" });
  });

  it("page index snapshot excludes full frontend session state", () => {
    let state = createRunConsoleState();
    state = {
      ...state,
      pages: {
        pageA: {
          ...createCanvasPage({ pageId: "pageA", title: "实验 A" }),
          draft: { schema_version: "gui.session.v1", components: [{ name: "hidden" }] },
        },
      },
    };
    state = markPageRunnableConfig(state, "pageA", {
      configPath: "D:/repo/configs/a.yaml",
      source: "compile",
    });

    expect(pageIndexSnapshot(state)).toEqual({
      schema_version: "gui.page_index.v1",
      activePageId: null,
      pages: [
        {
          pageId: "pageA",
          title: "实验 A",
          recentConfigPath: "D:/repo/configs/a.yaml",
          recentCompiledPath: "D:/repo/configs/a.yaml",
          jobs: [],
        },
      ],
    });
  });

  it("attaches output manifests to the owning job without reading file contents", () => {
    let state = createRunConsoleState();
    state = {
      ...state,
      pages: {
        pageA: createCanvasPage({ pageId: "pageA", title: "实验 A" }),
      },
    };
    state = registerStartedJob(state, "pageA", {
      jobId: "job-a",
      jobType: "train",
      configPath: "D:/repo/configs/a.yaml",
      outputDir: "D:/repo/outputs/a",
    });

    state = attachJobOutputManifest(state, "pageA", "job-a", {
      schema_version: "gui.job_outputs.v1",
      output_dir: "D:/repo/outputs/a",
      files: {
        config: ["D:/repo/outputs/a/config.yaml"],
        metadata: ["D:/repo/outputs/a/gui-job.json"],
        checkpoints: ["D:/repo/outputs/a/checkpoint/last.ckpt"],
        predict: [],
        logs: ["D:/repo/outputs/a/log/events.out"],
      },
    });

    expect(state.pages.pageA.jobs["job-a"].outputManifest?.files.checkpoints).toEqual([
      "D:/repo/outputs/a/checkpoint/last.ckpt",
    ]);
  });
});
