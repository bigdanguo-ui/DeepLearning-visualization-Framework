import { spawn } from "node:child_process";
import { existsSync } from "node:fs";
import { mkdir, readFile } from "node:fs/promises";
import path from "node:path";
import type { Plugin } from "vite";

export interface GuiSession {
  schema_version: string;
  metadata?: {
    experiment_name?: string;
    [key: string]: unknown;
  };
  [key: string]: unknown;
}

export interface CompileBridgeRequest {
  session: GuiSession;
  outputPath?: string;
}

export interface ImportBridgeRequest {
  configPath: string;
}

export interface CommandInvocation {
  command: string;
  args: string[];
  cwd: string;
  stdin?: string;
}

export interface CommandResult {
  exitCode: number;
  stdout: string;
  stderr: string;
}

export interface BridgeDeps {
  repoRoot: string;
  pythonExecutable?: string;
  mkdir?: (dirPath: string) => Promise<void>;
  readText?: (filePath: string) => Promise<string>;
  exists?: (filePath: string) => Promise<boolean>;
  runCommand?: (invocation: CommandInvocation) => Promise<CommandResult>;
}

export interface GraphDiagnostic {
  id: string;
  severity: "error" | "warning" | "info";
  code: string;
  message: string;
  component: string | null;
  port: string | null;
  path: string | null;
  expected: unknown;
  actual: unknown;
}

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

export interface ImportBridgeResponse {
  ok: boolean;
  exitCode: number;
  stdout: string;
  stderr: string;
  session?: GuiSession;
  diagnostics: GraphDiagnostic[];
}

export interface ComponentCatalogDocument {
  schema_version: "gui.component_catalog.v1";
  metadata: Record<string, unknown>;
  datamodules: Array<Record<string, any>>;
  components: Array<Record<string, any>>;
  losses: Array<Record<string, any>>;
  templates?: Array<Record<string, any>>;
}

export interface SaveTemplateBridgeRequest {
  session: GuiSession;
  templateName: string;
  componentNames: string[];
}

export interface DeleteTemplateBridgeRequest {
  templateName: string;
}

export interface TemplateBridgeResponse {
  ok: boolean;
  exitCode: number;
  stdout: string;
  stderr: string;
  templatePath?: string;
  templates: Array<Record<string, any>>;
  error?: string;
}

const EXPERIMENT_NAME_PATTERN = /^[A-Za-z0-9_.-]+$/;
const WINDOWS_RESERVED_NAMES = new Set([
  "CON",
  "PRN",
  "AUX",
  "NUL",
  ...Array.from({ length: 9 }, (_, index) => `COM${index + 1}`),
  ...Array.from({ length: 9 }, (_, index) => `LPT${index + 1}`),
]);

export async function compileGuiConfigViaBridge(
  request: CompileBridgeRequest,
  deps: BridgeDeps,
): Promise<CompileBridgeResponse> {
  const experimentName = request.session.metadata?.experiment_name;
  if (!isSafeExperimentName(experimentName)) {
    throw new Error("session.metadata.experiment_name must be a filesystem-safe slug.");
  }

  const repoRoot = path.resolve(deps.repoRoot);
  const defaultOutputPath = path.join("outputs", "gui", experimentName, "config.yaml");
  const configPath = resolveRepoYamlPath(repoRoot, request.outputPath ?? defaultOutputPath, "outputPath");
  const outputDir = path.dirname(configPath);
  const compileScript = path.join(repoRoot, "tools", "compile_gui_config.py");

  await (deps.mkdir ?? defaultMkdir)(outputDir);

  const invocation: CommandInvocation = {
    command: deps.pythonExecutable ?? "python",
    args: [compileScript, "--session", "-", "--out", configPath],
    cwd: repoRoot,
    stdin: `${JSON.stringify(request.session)}\n`,
  };
  const commandResult = await (deps.runCommand ?? runCommand)(invocation);
  const parsed = parseJsonObject(commandResult.stdout);
  const diagnostics = Array.isArray(parsed?.diagnostics) ? (parsed.diagnostics as GraphDiagnostic[]) : [];
  const readText = deps.readText ?? defaultReadText;
  const exists = deps.exists ?? defaultExists;

  return {
    ok: commandResult.exitCode === 0,
    exitCode: commandResult.exitCode,
    configPath,
    stdout: commandResult.stdout,
    stderr: commandResult.stderr,
    diagnostics,
    files: {
      configYaml: commandResult.exitCode === 0 && (await exists(configPath)) ? await readText(configPath) : undefined,
    },
  };
}

export async function saveComponentTemplateViaBridge(
  request: SaveTemplateBridgeRequest,
  deps: BridgeDeps,
): Promise<TemplateBridgeResponse> {
  if (!request.templateName || !Array.isArray(request.componentNames) || request.componentNames.length === 0) {
    throw new Error("templateName and at least one component name are required.");
  }
  const repoRoot = path.resolve(deps.repoRoot);
  const templateScript = path.join(repoRoot, "tools", "manage_gui_component_template.py");
  const args = [
    templateScript,
    "save",
    "--session",
    "-",
    "--name",
    request.templateName,
    ...request.componentNames.flatMap((componentName) => ["--component", componentName]),
  ];
  const commandResult = await (deps.runCommand ?? runCommand)({
    command: deps.pythonExecutable ?? "python",
    args,
    cwd: repoRoot,
    stdin: `${JSON.stringify(request.session)}\n`,
  });
  return templateResponseFromCommand(commandResult);
}

export async function deleteComponentTemplateViaBridge(
  request: DeleteTemplateBridgeRequest,
  deps: BridgeDeps,
): Promise<TemplateBridgeResponse> {
  if (!request.templateName) {
    throw new Error("templateName is required.");
  }
  const repoRoot = path.resolve(deps.repoRoot);
  const templateScript = path.join(repoRoot, "tools", "manage_gui_component_template.py");
  const commandResult = await (deps.runCommand ?? runCommand)({
    command: deps.pythonExecutable ?? "python",
    args: [templateScript, "delete", "--name", request.templateName],
    cwd: repoRoot,
  });
  return templateResponseFromCommand(commandResult);
}

export async function loadComponentCatalogViaBridge(deps: BridgeDeps): Promise<ComponentCatalogDocument> {
  const repoRoot = path.resolve(deps.repoRoot);
  const catalogScript = path.join(repoRoot, "tools", "export_gui_component_catalog.py");
  const commandResult = await (deps.runCommand ?? runCommand)({
    command: deps.pythonExecutable ?? "python",
    args: [catalogScript],
    cwd: repoRoot,
  });
  if (commandResult.exitCode !== 0) {
    throw new Error(commandResult.stderr || "component catalog exporter failed.");
  }
  const catalog = JSON.parse(commandResult.stdout) as ComponentCatalogDocument;
  if (
    catalog.schema_version !== "gui.component_catalog.v1" ||
    !Array.isArray(catalog.datamodules) ||
    !Array.isArray(catalog.components) ||
    !Array.isArray(catalog.losses)
  ) {
    throw new Error("Invalid component catalog response.");
  }
  return catalog;
}

export async function importGuiConfigViaBridge(
  request: ImportBridgeRequest,
  deps: BridgeDeps,
): Promise<ImportBridgeResponse> {
  const repoRoot = path.resolve(deps.repoRoot);
  const configPath = path.resolve(repoRoot, request.configPath);
  assertPathInside(repoRoot, configPath, "configPath");
  if (!/\.ya?ml$/i.test(configPath)) {
    throw new Error("configPath must point to a .yaml or .yml file.");
  }

  const importScript = path.join(repoRoot, "tools", "import_gui_config.py");
  const invocation: CommandInvocation = {
    command: deps.pythonExecutable ?? "python",
    args: [importScript, "--config", configPath],
    cwd: repoRoot,
  };
  const commandResult = await (deps.runCommand ?? runCommand)(invocation);
  const parsed = parseJsonObject(commandResult.stdout);

  return {
    ok: commandResult.exitCode === 0 && Boolean(parsed?.session),
    exitCode: commandResult.exitCode,
    stdout: commandResult.stdout,
    stderr: commandResult.stderr,
    session: parsed?.session as GuiSession | undefined,
    diagnostics: Array.isArray(parsed?.diagnostics) ? (parsed.diagnostics as GraphDiagnostic[]) : [],
  };
}

export function localGuiBridgePlugin(options: { repoRoot: string; pythonExecutable?: string }): Plugin {
  return {
    name: "brep-vae-local-gui-bridge",
    configureServer(server) {
      server.middlewares.use("/api/gui/component-catalog", async (req: any, res: any) => {
        if (req.method !== "GET") {
          res.statusCode = 405;
          res.end("Method Not Allowed");
          return;
        }

        try {
          const catalog = await loadComponentCatalogViaBridge({
            repoRoot: options.repoRoot,
            pythonExecutable: options.pythonExecutable,
          });
          sendJson(res, 200, catalog);
        } catch (error) {
          sendJson(res, 500, { ok: false, error: error instanceof Error ? error.message : String(error) });
        }
      });

      server.middlewares.use("/api/gui/compile-config", async (req: any, res: any) => {
        if (req.method !== "POST") {
          res.statusCode = 405;
          res.end("Method Not Allowed");
          return;
        }

        try {
          const body = await readRequestJson(req);
          const response = await compileGuiConfigViaBridge(body as CompileBridgeRequest, {
            repoRoot: options.repoRoot,
            pythonExecutable: options.pythonExecutable,
          });
          sendJson(res, response.ok ? 200 : 422, response);
        } catch (error) {
          sendJson(res, 400, { ok: false, error: error instanceof Error ? error.message : String(error) });
        }
      });

      server.middlewares.use("/api/gui/import-config", async (req: any, res: any) => {
        if (req.method !== "POST") {
          res.statusCode = 405;
          res.end("Method Not Allowed");
          return;
        }

        try {
          const body = await readRequestJson(req);
          const response = await importGuiConfigViaBridge(body as ImportBridgeRequest, {
            repoRoot: options.repoRoot,
            pythonExecutable: options.pythonExecutable,
          });
          sendJson(res, response.ok ? 200 : 422, response);
        } catch (error) {
          sendJson(res, 400, { ok: false, error: error instanceof Error ? error.message : String(error) });
        }
      });

      server.middlewares.use("/api/gui/component-template/save", async (req: any, res: any) => {
        if (req.method !== "POST") {
          res.statusCode = 405;
          res.end("Method Not Allowed");
          return;
        }

        try {
          const body = await readRequestJson(req);
          const response = await saveComponentTemplateViaBridge(body as SaveTemplateBridgeRequest, {
            repoRoot: options.repoRoot,
            pythonExecutable: options.pythonExecutable,
          });
          sendJson(res, response.ok ? 200 : 422, response);
        } catch (error) {
          sendJson(res, 400, { ok: false, error: error instanceof Error ? error.message : String(error) });
        }
      });

      server.middlewares.use("/api/gui/component-template/delete", async (req: any, res: any) => {
        if (req.method !== "POST") {
          res.statusCode = 405;
          res.end("Method Not Allowed");
          return;
        }

        try {
          const body = await readRequestJson(req);
          const response = await deleteComponentTemplateViaBridge(body as DeleteTemplateBridgeRequest, {
            repoRoot: options.repoRoot,
            pythonExecutable: options.pythonExecutable,
          });
          sendJson(res, response.ok ? 200 : 422, response);
        } catch (error) {
          sendJson(res, 400, { ok: false, error: error instanceof Error ? error.message : String(error) });
        }
      });
    },
  };
}

function isSafeExperimentName(value: string | undefined): value is string {
  if (!value || value === "." || value === "..") {
    return false;
  }
  if (!EXPERIMENT_NAME_PATTERN.test(value)) {
    return false;
  }
  return !WINDOWS_RESERVED_NAMES.has(value.split(".", 1)[0].toUpperCase());
}

function assertPathInside(root: string, candidate: string, label: string): void {
  const relative = path.relative(root, candidate);
  if (relative.startsWith("..") || path.isAbsolute(relative)) {
    throw new Error(`${label} must stay inside the repository root.`);
  }
}

function resolveRepoYamlPath(repoRoot: string, relativePath: string, label: string): string {
  if (path.isAbsolute(relativePath)) {
    throw new Error(`${label} must be a repository-relative YAML path.`);
  }
  const extension = path.extname(relativePath).toLowerCase();
  if (extension !== ".yaml" && extension !== ".yml") {
    throw new Error(`${label} must end with .yaml or .yml.`);
  }
  const candidate = path.resolve(repoRoot, relativePath);
  assertPathInside(repoRoot, candidate, label);
  return candidate;
}

function templateResponseFromCommand(commandResult: CommandResult): TemplateBridgeResponse {
  const parsed = parseJsonObject(commandResult.stdout);
  const templates = Array.isArray(parsed?.templates) ? (parsed.templates as Array<Record<string, any>>) : [];
  return {
    ok: commandResult.exitCode === 0 && parsed?.ok === true,
    exitCode: commandResult.exitCode,
    stdout: commandResult.stdout,
    stderr: commandResult.stderr,
    templatePath: typeof parsed?.templatePath === "string" ? parsed.templatePath : undefined,
    templates,
    error: typeof parsed?.error === "string" ? parsed.error : undefined,
  };
}

async function defaultMkdir(dirPath: string): Promise<void> {
  await mkdir(dirPath, { recursive: true });
}

async function defaultReadText(filePath: string): Promise<string> {
  return readFile(filePath, "utf-8");
}

async function defaultExists(filePath: string): Promise<boolean> {
  return existsSync(filePath);
}

function runCommand(invocation: CommandInvocation): Promise<CommandResult> {
  return new Promise((resolve) => {
    const child = spawn(invocation.command, invocation.args, {
      cwd: invocation.cwd,
      windowsHide: true,
      stdio: ["pipe", "pipe", "pipe"],
    });
    let stdout = "";
    let stderr = "";
    child.stdout.on("data", (chunk: Buffer) => {
      stdout += chunk.toString("utf-8");
    });
    child.stderr.on("data", (chunk: Buffer) => {
      stderr += chunk.toString("utf-8");
    });
    child.on("close", (code) => {
      resolve({ exitCode: code ?? 1, stdout, stderr });
    });
    child.on("error", (error) => {
      resolve({ exitCode: 1, stdout, stderr: `${stderr}${error.message}` });
    });
    child.stdin.end(invocation.stdin ?? "");
  });
}

function parseJsonObject(text: string): Record<string, unknown> | null {
  try {
    const parsed = JSON.parse(text);
    if (typeof parsed === "object" && parsed !== null && !Array.isArray(parsed)) {
      return parsed as Record<string, unknown>;
    }
  } catch {
    return null;
  }
  return null;
}

function sendJson(res: any, statusCode: number, payload: unknown): void {
  res.setHeader("Content-Type", "application/json; charset=utf-8");
  res.statusCode = statusCode;
  res.end(JSON.stringify(payload));
}

function readRequestJson(req: any): Promise<unknown> {
  return new Promise((resolve, reject) => {
    let body = "";
    req.on("data", (chunk: Buffer) => {
      body += chunk.toString("utf-8");
    });
    req.on("end", () => {
      try {
        resolve(JSON.parse(body));
      } catch (error) {
        reject(error);
      }
    });
    req.on("error", reject);
  });
}
