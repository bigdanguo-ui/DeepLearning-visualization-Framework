import path from "node:path";
import { describe, expect, it } from "vitest";
import {
  compileGuiConfigViaBridge,
  deleteComponentTemplateViaBridge,
  importGuiConfigViaBridge,
  loadComponentCatalogViaBridge,
  saveComponentTemplateViaBridge,
  type BridgeDeps,
  type CommandInvocation,
} from "./viteBridge";

describe("compileGuiConfigViaBridge", () => {
  it("passes the in-memory session through stdin and reads only final config.yaml", async () => {
    const invocations: CommandInvocation[] = [];
    const repoRoot = path.resolve("D:/repo");
    const outputDir = path.join(repoRoot, "outputs", "gui", "visual_test");
    const configPath = path.join(outputDir, "config.yaml");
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
