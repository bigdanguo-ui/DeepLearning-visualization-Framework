import path from "node:path";
import { describe, expect, it } from "vitest";
import {
  compileGuiConfigViaBridge,
  createGuiJobRegistry,
  deleteComponentTemplateViaBridge,
  getGuiJobEventsViaBridge,
  importGuiConfigViaBridge,
  listGuiJobOutputsViaBridge,
  loadComponentCatalogViaBridge,
  saveComponentTemplateViaBridge,
  startGuiJobViaBridge,
  stopGuiJobViaBridge,
  type BridgeDeps,
  type CommandInvocation,
  type SpawnedGuiJobProcess,
} from "./viteBridge";

describe("compileGuiConfigViaBridge", () => {
  it("passes the in-memory session through stdin and reads only final config.yaml", async () => {
    const invocations: CommandInvocation[] = [];
    const repoRoot = path.resolve("D:/repo");
    const outputDir = path.join(repoRoot, "configs");
    const configPath = path.join(outputDir, "visual_test.yaml");
    const deps: BridgeDeps = {
      repoRoot,
      pythonExecutable: "python-test",
      mkdir: async () => undefined,
      readText: async (filePath) => {
        expect(path.normalize(filePath)).toBe(path.normalize(configPath));
        return "experiment:\n  name: visual_test\n";
      },
      exists: async (filePath) => path.normalize(filePath) === path.normalize(configPath),
      runCommand: async (invocation) => {
        invocations.push(invocation);
        return {
          exitCode: 0,
          stdout: JSON.stringify({ ok: true, exitCode: 0, diagnostics: [] }),
          stderr: "",
        };
      },
    };

    const response = await compileGuiConfigViaBridge(
      {
        session: {
          schema_version: "gui.session.v1",
          metadata: { experiment_name: "visual_test" },
          components: [],
        },
      },
      deps,
    );

    expect(response.ok).toBe(true);
    expect(response.configPath).toBe(configPath);
    expect(invocations).toEqual([
      {
        command: "python-test",
        args: [
          path.join(repoRoot, "tools", "compile_gui_config.py"),
          "--session",
          "-",
          "--out",
          configPath,
        ],
        cwd: repoRoot,
        stdin: JSON.stringify({
          schema_version: "gui.session.v1",
          metadata: { experiment_name: "visual_test" },
          components: [],
        }) + "\n",
      },
    ]);
    expect(response.files.configYaml).toContain("name: visual_test");
  });

  it("rejects unsafe experiment names before invoking Python", async () => {
    let invoked = false;
    const deps: BridgeDeps = {
      repoRoot: path.resolve("D:/repo"),
      runCommand: async () => {
        invoked = true;
        return { exitCode: 0, stdout: "", stderr: "" };
      },
    };

    await expect(
      compileGuiConfigViaBridge(
        {
          session: {
            schema_version: "gui.session.v1",
            metadata: { experiment_name: "bad/name" },
            components: [],
          },
        },
        deps,
      ),
    ).rejects.toThrow(/filesystem-safe slug/);
    expect(invoked).toBe(false);
  });

  it("accepts a repository-relative custom YAML output path", async () => {
    const invocations: CommandInvocation[] = [];
    const repoRoot = path.resolve("D:/repo");
    const configPath = path.join(repoRoot, "configs", "gui", "custom.yaml");
    const deps: BridgeDeps = {
      repoRoot,
      mkdir: async () => undefined,
      exists: async () => false,
      runCommand: async (invocation) => {
        invocations.push(invocation);
        return { exitCode: 0, stdout: JSON.stringify({ ok: true, exitCode: 0, diagnostics: [] }), stderr: "" };
      },
    };

    const response = await compileGuiConfigViaBridge(
      {
        outputPath: "configs/gui/custom.yaml",
        session: {
          schema_version: "gui.session.v1",
          metadata: { experiment_name: "visual_test" },
          components: [],
        },
      },
      deps,
    );

    expect(response.configPath).toBe(configPath);
    expect(invocations[0].args).toContain(configPath);
  });

  it("rejects custom output paths outside the repository root", async () => {
    await expect(
      compileGuiConfigViaBridge(
        {
          outputPath: "../outside.yaml",
          session: {
            schema_version: "gui.session.v1",
            metadata: { experiment_name: "visual_test" },
            components: [],
          },
        },
        { repoRoot: path.resolve("D:/repo") },
      ),
    ).rejects.toThrow("inside the repository root");
  });
});

describe("component template bridge", () => {
  it("saves a template through the whitelisted Python template manager", async () => {
    const invocations: CommandInvocation[] = [];
    const repoRoot = path.resolve("D:/repo");

    const response = await saveComponentTemplateViaBridge(
      {
        templateName: "surface_template",
        componentNames: ["encoder", "decoder"],
        session: {
          schema_version: "gui.session.v1",
          metadata: { experiment_name: "visual_test" },
          components: [],
        },
      },
      {
        repoRoot,
        pythonExecutable: "python-test",
        runCommand: async (invocation) => {
          invocations.push(invocation);
          return {
            exitCode: 0,
            stdout: JSON.stringify({ ok: true, templatePath: "D:/repo/configs/component_templates/surface_template.yaml", templates: [] }),
            stderr: "",
          };
        },
      },
    );

    expect(response.ok).toBe(true);
    expect(invocations[0]).toEqual({
      command: "python-test",
      args: [
        path.join(repoRoot, "tools", "manage_gui_component_template.py"),
        "save",
        "--session",
        "-",
        "--name",
        "surface_template",
        "--component",
        "encoder",
        "--component",
        "decoder",
      ],
      cwd: repoRoot,
      stdin: JSON.stringify({
        schema_version: "gui.session.v1",
        metadata: { experiment_name: "visual_test" },
        components: [],
      }) + "\n",
    });
  });

  it("deletes a template through the whitelisted Python template manager", async () => {
    const invocations: CommandInvocation[] = [];
    const repoRoot = path.resolve("D:/repo");

    const response = await deleteComponentTemplateViaBridge(
      { templateName: "surface_template" },
      {
        repoRoot,
        pythonExecutable: "python-test",
        runCommand: async (invocation) => {
          invocations.push(invocation);
          return {
            exitCode: 0,
            stdout: JSON.stringify({ ok: true, templatePath: "D:/repo/configs/component_templates/surface_template.yaml", templates: [] }),
            stderr: "",
          };
        },
      },
    );

    expect(response.ok).toBe(true);
    expect(invocations[0].args).toEqual([
      path.join(repoRoot, "tools", "manage_gui_component_template.py"),
      "delete",
      "--name",
      "surface_template",
    ]);
  });
});

describe("loadComponentCatalogViaBridge", () => {
  it("invokes the whitelisted Python catalog exporter and parses stdout", async () => {
    const invocations: CommandInvocation[] = [];
    const repoRoot = path.resolve("D:/repo");

    const catalog = await loadComponentCatalogViaBridge({
      repoRoot,
      pythonExecutable: "python-test",
      runCommand: async (invocation) => {
        invocations.push(invocation);
        return {
          exitCode: 0,
          stdout: JSON.stringify({
            schema_version: "gui.component_catalog.v1",
            metadata: {},
            datamodules: [],
            components: [{ target: "tests.PointEmbed" }],
            losses: [],
          }),
          stderr: "",
        };
      },
    });

    expect(invocations).toEqual([
      {
        command: "python-test",
        args: [path.join(repoRoot, "tools", "export_gui_component_catalog.py")],
        cwd: repoRoot,
      },
    ]);
    expect(catalog.schema_version).toBe("gui.component_catalog.v1");
    expect(catalog.components[0].target).toBe("tests.PointEmbed");
  });

  it("rejects invalid catalog exporter output", async () => {
    await expect(
      loadComponentCatalogViaBridge({
        repoRoot: path.resolve("D:/repo"),
        runCommand: async () => ({ exitCode: 0, stdout: '{"schema_version":"wrong"}', stderr: "" }),
      }),
    ).rejects.toThrow("component catalog");
  });
});

describe("importGuiConfigViaBridge", () => {
  it("invokes the whitelisted Python importer and returns the session from stdout", async () => {
    const invocations: CommandInvocation[] = [];
    const repoRoot = path.resolve("D:/repo");
    const configPath = path.join(repoRoot, "configs", "visual_source.yaml");

    const response = await importGuiConfigViaBridge(
      { configPath },
      {
        repoRoot,
        pythonExecutable: "python-test",
        runCommand: async (invocation) => {
          invocations.push(invocation);
          return {
            exitCode: 0,
            stdout: JSON.stringify({
              ok: true,
              exitCode: 0,
              session: {
                schema_version: "gui.session.v1",
                metadata: { experiment_name: "visual_source" },
                components: [],
              },
              diagnostics: [],
            }),
            stderr: "",
          };
        },
      },
    );

    expect(response.ok).toBe(true);
    expect(invocations).toEqual([
      {
        command: "python-test",
        args: [path.join(repoRoot, "tools", "import_gui_config.py"), "--config", configPath],
        cwd: repoRoot,
      },
    ]);
    expect(response.session?.schema_version).toBe("gui.session.v1");
    expect(response.diagnostics).toEqual([]);
  });

  it("rejects importing configs outside the repository root", async () => {
    await expect(
      importGuiConfigViaBridge(
        { configPath: "D:/outside/source.yaml" },
        { repoRoot: path.resolve("D:/repo") },
      ),
    ).rejects.toThrow("inside the repository root");
  });
});

describe("startGuiJobViaBridge", () => {
  it("generates a job id and starts only the whitelisted GUI job entry", async () => {
    const invocations: CommandInvocation[] = [];
    const repoRoot = path.resolve("D:/repo");
    const registry = createGuiJobRegistry();
    const fakeProcess = fakeSpawnedProcess();

    const response = await startGuiJobViaBridge(
      {
        pageId: "page-a",
        jobType: "train",
        configPath: path.join(repoRoot, "configs", "visual_source.yaml"),
        outputRoot: "outputs/gui-jobs",
      },
      {
        repoRoot,
        pythonExecutable: "python-test",
        createJobId: () => "job_0123456789abcdef",
        spawnProcess: (invocation) => {
          invocations.push(invocation);
          return fakeProcess;
        },
      },
      registry,
    );

    expect(response.ok).toBe(true);
    expect(response.jobId).toBe("job_0123456789abcdef");
    expect(registry.jobs.get("job_0123456789abcdef")?.pageId).toBe("page-a");
    expect(invocations).toEqual([
      {
        command: "python-test",
        args: [
          path.join(repoRoot, "tools", "run_gui_job.py"),
          "--job-type",
          "train",
          "--job-id",
          "job_0123456789abcdef",
          "--page-id",
          "page-a",
          "--source-config",
          path.join(repoRoot, "configs", "visual_source.yaml"),
          "--output-root",
          path.join(repoRoot, "outputs", "gui-jobs"),
        ],
        cwd: repoRoot,
      },
    ]);
  });

  it("rejects configs outside the repository before spawning", async () => {
    let spawned = false;

    await expect(
      startGuiJobViaBridge(
        {
          pageId: "page-a",
          jobType: "predict",
          configPath: "D:/outside/config.yaml",
        },
        {
          repoRoot: path.resolve("D:/repo"),
          spawnProcess: () => {
            spawned = true;
            return fakeSpawnedProcess();
          },
        },
        createGuiJobRegistry(),
      ),
    ).rejects.toThrow("inside the repository root");
    expect(spawned).toBe(false);
  });

  it("buffers JSONL runtime events by job id", async () => {
    const repoRoot = path.resolve("D:/repo");
    const registry = createGuiJobRegistry();
    const fakeProcess = controllableSpawnedProcess();

    await startGuiJobViaBridge(
      {
        pageId: "page-a",
        jobType: "train",
        configPath: path.join(repoRoot, "configs", "visual_source.yaml"),
      },
      {
        repoRoot,
        createJobId: () => "job_events",
        spawnProcess: () => fakeProcess,
      },
      registry,
    );

    fakeProcess.emitStdout(
      JSON.stringify({
        type: "job_started",
        job_id: "job_events",
        page_id: "page-a",
        config_path: "D:/repo/outputs/gui-jobs/run/config.yaml",
        output_dir: "D:/repo/outputs/gui-jobs/run",
      }) + "\n",
    );
    fakeProcess.emitStdout(
      JSON.stringify({
        type: "metric_updated",
        job_id: "job_events",
        page_id: "page-a",
        metric: "loss",
        value: 0.5,
        stage: "train",
      }) + "\n",
    );

    const response = getGuiJobEventsViaBridge({ jobId: "job_events", after: 1 }, registry);

    expect(response.events.map((event) => event.type)).toEqual(["metric_updated"]);
    expect(registry.jobs.get("job_events")?.status).toBe("running");
    expect(registry.jobs.get("job_events")?.outputDir).toBe("D:/repo/outputs/gui-jobs/run");
  });

  it("sends distinct signals for graceful stop and force kill", async () => {
    const repoRoot = path.resolve("D:/repo");
    const registry = createGuiJobRegistry();
    const fakeProcess = controllableSpawnedProcess();

    await startGuiJobViaBridge(
      {
        pageId: "page-a",
        jobType: "train",
        configPath: path.join(repoRoot, "configs", "visual_source.yaml"),
      },
      {
        repoRoot,
        createJobId: () => "job_stop",
        spawnProcess: () => fakeProcess,
      },
      registry,
    );

    const graceful = stopGuiJobViaBridge({ jobId: "job_stop", mode: "graceful" }, registry);
    const forced = stopGuiJobViaBridge({ jobId: "job_stop", mode: "force" }, registry);

    expect(graceful.ok).toBe(true);
    expect(forced.ok).toBe(true);
    expect(fakeProcess.signals).toEqual(["SIGINT", "SIGKILL"]);
    expect(registry.jobs.get("job_stop")?.events.map((event) => event.type)).toEqual([
      "job_cancel_requested",
      "job_killed",
    ]);
  });

  it("lists outputs through the whitelisted GUI job entry for a known job", async () => {
    const repoRoot = path.resolve("D:/repo");
    const registry = createGuiJobRegistry();
    const fakeProcess = controllableSpawnedProcess();
    const invocations: CommandInvocation[] = [];

    await startGuiJobViaBridge(
      {
        pageId: "page-a",
        jobType: "train",
        configPath: path.join(repoRoot, "configs", "visual_source.yaml"),
      },
      {
        repoRoot,
        createJobId: () => "job_outputs",
        spawnProcess: () => fakeProcess,
      },
      registry,
    );
    fakeProcess.emitStdout(
      JSON.stringify({
        type: "job_started",
        job_id: "job_outputs",
        page_id: "page-a",
        output_dir: path.join(repoRoot, "outputs", "gui-jobs", "run"),
      }) + "\n",
    );

    const response = await listGuiJobOutputsViaBridge(
      { jobId: "job_outputs" },
      {
        repoRoot,
        pythonExecutable: "python-test",
        runCommand: async (invocation) => {
          invocations.push(invocation);
          return {
            exitCode: 0,
            stdout: JSON.stringify({
              schema_version: "gui.job_outputs.v1",
              output_dir: path.join(repoRoot, "outputs", "gui-jobs", "run"),
              files: { config: [path.join(repoRoot, "outputs", "gui-jobs", "run", "config.yaml")] },
            }),
            stderr: "",
          };
        },
      },
      registry,
    );

    expect(response.ok).toBe(true);
    expect(invocations[0]).toEqual({
      command: "python-test",
      args: [
        path.join(repoRoot, "tools", "run_gui_job.py"),
        "--list-outputs",
        "--output-dir",
        path.join(repoRoot, "outputs", "gui-jobs", "run"),
      ],
      cwd: repoRoot,
    });
  });
});

function fakeSpawnedProcess(): SpawnedGuiJobProcess {
  return {
    pid: 123,
    stdout: { on: () => undefined },
    stderr: { on: () => undefined },
    on: () => undefined,
    kill: () => true,
  };
}

function controllableSpawnedProcess(): SpawnedGuiJobProcess & {
  emitStdout: (chunk: string) => void;
  emitClose: (code: number) => void;
  signals: Array<NodeJS.Signals | number | undefined>;
} {
  const stdoutListeners: Array<(chunk: Buffer) => void> = [];
  const stderrListeners: Array<(chunk: Buffer) => void> = [];
  const closeListeners: Array<(code: number) => void> = [];
  const signals: Array<NodeJS.Signals | number | undefined> = [];
  return {
    pid: 123,
    signals,
    stdout: {
      on: (_event, listener) => {
        stdoutListeners.push(listener);
      },
    },
    stderr: {
      on: (_event, listener) => {
        stderrListeners.push(listener);
      },
    },
    on: (event, listener) => {
      if (event === "close") {
        closeListeners.push(listener);
      }
    },
    kill: (signal) => {
      signals.push(signal);
      return true;
    },
    emitStdout: (chunk) => {
      for (const listener of stdoutListeners) {
        listener(Buffer.from(chunk));
      }
    },
    emitClose: (code) => {
      for (const listener of closeListeners) {
        listener(code);
      }
    },
  };
}
