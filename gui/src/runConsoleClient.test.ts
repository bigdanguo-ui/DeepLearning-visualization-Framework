import { describe, expect, it } from "vitest";
import { getGuiJobEvents, getGuiJobOutputs, startGuiJob, stopGuiJob } from "./runConsoleClient";

describe("runConsoleClient", () => {
  it("starts a GUI job through the local bridge", async () => {
    const calls: Array<{ url: string; init: RequestInit }> = [];
    const response = await startGuiJob(
      {
        pageId: "page-a",
        jobType: "train",
        configPath: "D:/repo/configs/a.yaml",
      },
      async (url, init) => {
        calls.push({ url: String(url), init: init ?? {} });
        return new Response(
          JSON.stringify({
            ok: true,
            jobId: "job-a",
            pageId: "page-a",
            jobType: "train",
            status: "starting",
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      },
    );

    expect(response.jobId).toBe("job-a");
    expect(calls[0].url).toBe("/api/gui/run-jobs");
    expect(JSON.parse(String(calls[0].init.body))).toEqual({
      pageId: "page-a",
      jobType: "train",
      configPath: "D:/repo/configs/a.yaml",
    });
  });

  it("polls buffered events with a cursor", async () => {
    const response = await getGuiJobEvents(
      { jobId: "job-a", after: 2 },
      async (url) => {
        expect(String(url)).toBe("/api/gui/run-jobs/job-a/events?after=2");
        return new Response(
          JSON.stringify({
            ok: true,
            jobId: "job-a",
            next: 3,
            status: "running",
            events: [{ type: "metric_updated", job_id: "job-a", page_id: "page-a" }],
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      },
    );

    expect(response.next).toBe(3);
    expect(response.events[0].type).toBe("metric_updated");
  });

  it("sends graceful and force stop requests through the bridge", async () => {
    const calls: Array<{ url: string; init: RequestInit }> = [];
    await stopGuiJob(
      { jobId: "job-a", mode: "graceful" },
      async (url, init) => {
        calls.push({ url: String(url), init: init ?? {} });
        return new Response(JSON.stringify({ ok: true, jobId: "job-a", mode: "graceful", signal: "SIGINT" }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      },
    );

    expect(calls[0].url).toBe("/api/gui/run-jobs/job-a/stop");
    expect(JSON.parse(String(calls[0].init.body))).toEqual({ mode: "graceful" });
  });

  it("requests a job output manifest through the bridge", async () => {
    const response = await getGuiJobOutputs(
      { jobId: "job-a" },
      async (url) => {
        expect(String(url)).toBe("/api/gui/run-jobs/job-a/outputs");
        return new Response(
          JSON.stringify({
            ok: true,
            jobId: "job-a",
            outputDir: "D:/repo/outputs/a",
            stdout: "{}",
            stderr: "",
            manifest: {
              schema_version: "gui.job_outputs.v1",
              output_dir: "D:/repo/outputs/a",
              files: { config: ["D:/repo/outputs/a/config.yaml"] },
            },
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      },
    );

    expect(response.manifest.files.config).toEqual(["D:/repo/outputs/a/config.yaml"]);
  });
});
