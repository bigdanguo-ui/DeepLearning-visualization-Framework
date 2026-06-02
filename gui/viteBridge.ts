import { spawn } from "node:child_process";
import { randomUUID } from "node:crypto";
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

export interface SpawnedGuiJobProcess {
  pid?: number;
  stdout: { on: (event: "data", listener: (chunk: Buffer) => void) => unknown };
  stderr: { on: (event: "data", listener: (chunk: Buffer) => void) => unknown };
  on: (event: "close" | "error", listener: (...args: any[]) => void) => unknown;
  kill: (signal?: NodeJS.Signals | number) => boolean;
}

export interface BridgeDeps {
  repoRoot: string;
  pythonExecutable?: string;
  mkdir?: (dirPath: string) => Promise<void>;
  readText?: (filePath: string) => Promise<string>;
  exists?: (filePath: string) => Promise<boolean>;
  runCommand?: (invocation: CommandInvocation) => Promise<CommandResult>;
  spawnProcess?: (invocation: CommandInvocation) => SpawnedGuiJobProcess;
  createJobId?: () => string;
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

export interface StartGuiJobRequest {
  pageId: string;
  jobType: "train" | "predict";
  configPath: string;
  outputRoot?: string;
}

export interface GuiJobEvent {
  type: string;
  job_id: string;
  page_id: string;
  [key: string]: unknown;
}

export interface ManagedGuiJob {
  jobId: string;
  pageId: string;
  jobType: "train" | "predict";
  status: "starting" | "running" | "completed" | "failed" | "cancelled" | "killed";
  process: SpawnedGuiJobProcess;
  events: GuiJobEvent[];
  stdout: string;
  stderr: string;
  configPath?: string;
  outputDir?: string;
}

export interface GuiJobRegistry {
  jobs: Map<string, ManagedGuiJob>;
}

export interface StartGuiJobResponse {
  ok: boolean;
  jobId: string;
  pageId: string;
  jobType: "train" | "predict";
  status: ManagedGuiJob["status"];
}

export interface GuiJobEventsRequest {
  jobId: string;
  after?: number;
}

export interface GuiJobEventsResponse {
  ok: boolean;
  jobId: string;
  next: number;
  events: GuiJobEvent[];
  status: ManagedGuiJob["status"];
}

export interface StopGuiJobRequest {
  jobId: string;
  mode: "graceful" | "force";
}

export interface StopGuiJobResponse {
  ok: boolean;
  jobId: string;
  mode: "graceful" | "force";
  signal: NodeJS.Signals;
}

export interface GuiJobOutputsRequest {
  jobId: string;
}

export interface GuiJobOutputsResponse {
  ok: boolean;
  jobId: string;
  outputDir: string;
  manifest: Record<string, unknown>;
  stdout: string;
  stderr: string;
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
  const defaultOutputPath = path.join("configs", `${experimentName}.yaml`);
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

export function createGuiJobRegistry(): GuiJobRegistry {
  return { jobs: new Map() };
}

export async function startGuiJobViaBridge(
  request: StartGuiJobRequest,
  deps: BridgeDeps,
  registry: GuiJobRegistry,
): Promise<StartGuiJobResponse> {
  if (request.jobType !== "train" && request.jobType !== "predict") {
    throw new Error("jobType must be 'train' or 'predict'.");
  }
  if (!request.pageId) {
    throw new Error("pageId is required.");
  }

  const repoRoot = path.resolve(deps.repoRoot);
  const configPath = path.resolve(repoRoot, request.configPath);
  assertPathInside(repoRoot, configPath, "configPath");
  if (!/\.ya?ml$/i.test(configPath)) {
    throw new Error("configPath must point to a .yaml or .yml file.");
  }

  const outputRoot = resolveRepoDirectory(repoRoot, request.outputRoot ?? "outputs/gui-jobs", "outputRoot");
  const jobId = deps.createJobId?.() ?? defaultCreateJobId();
  const runScript = path.join(repoRoot, "tools", "run_gui_job.py");
  const invocation: CommandInvocation = {
    command: deps.pythonExecutable ?? "python",
    args: [
      runScript,
      "--job-type",
      request.jobType,
      "--job-id",
      jobId,
      "--page-id",
      request.pageId,
      "--source-config",
      configPath,
      "--output-root",
      outputRoot,
    ],
    cwd: repoRoot,
  };
  const child = (deps.spawnProcess ?? spawnProcess)(invocation);
  const job: ManagedGuiJob = {
    jobId,
    pageId: request.pageId,
    jobType: request.jobType,
    status: "starting",
    process: child,
    events: [],
    stdout: "",
    stderr: "",
  };
  registry.jobs.set(jobId, job);
  attachGuiJobProcess(job);

  return {
    ok: true,
    jobId,
    pageId: request.pageId,
    jobType: request.jobType,
    status: job.status,
  };
}

export function getGuiJobEventsViaBridge(
  request: GuiJobEventsRequest,
  registry: GuiJobRegistry,
): GuiJobEventsResponse {
  const job = registry.jobs.get(request.jobId);
  if (!job) {
    throw new Error(`unknown GUI job: ${request.jobId}`);
  }
  const start = Math.max(0, request.after ?? 0);
  return {
    ok: true,
    jobId: job.jobId,
    next: job.events.length,
    events: job.events.slice(start),
    status: job.status,
  };
}

export function stopGuiJobViaBridge(
  request: StopGuiJobRequest,
  registry: GuiJobRegistry,
): StopGuiJobResponse {
  const job = registry.jobs.get(request.jobId);
  if (!job) {
    throw new Error(`unknown GUI job: ${request.jobId}`);
  }
  const signal: NodeJS.Signals = request.mode === "force" ? "SIGKILL" : "SIGINT";
  job.process.kill(signal);
  const event: GuiJobEvent =
    request.mode === "force"
      ? {
          type: "job_killed",
          job_id: job.jobId,
          page_id: job.pageId,
          job_type: job.jobType,
          message: "Force kill requested; checkpoint is not guaranteed.",
        }
      : {
          type: "job_cancel_requested",
          job_id: job.jobId,
          page_id: job.pageId,
          job_type: job.jobType,
          message: "Graceful stop requested.",
        };
  job.events.push(event);
  applyGuiJobEvent(job, event);
  return {
    ok: true,
    jobId: job.jobId,
    mode: request.mode,
    signal,
  };
}

export async function listGuiJobOutputsViaBridge(
  request: GuiJobOutputsRequest,
  deps: BridgeDeps,
  registry: GuiJobRegistry,
): Promise<GuiJobOutputsResponse> {
  const job = registry.jobs.get(request.jobId);
  if (!job) {
    throw new Error(`unknown GUI job: ${request.jobId}`);
  }
  if (!job.outputDir) {
    throw new Error(`GUI job ${request.jobId} has not reported an output directory yet.`);
  }

  const repoRoot = path.resolve(deps.repoRoot);
  const outputDir = path.resolve(repoRoot, job.outputDir);
  assertPathInside(repoRoot, outputDir, "outputDir");
  const runScript = path.join(repoRoot, "tools", "run_gui_job.py");
  const commandResult = await (deps.runCommand ?? runCommand)({
    command: deps.pythonExecutable ?? "python",
    args: [runScript, "--list-outputs", "--output-dir", outputDir],
    cwd: repoRoot,
  });
  const parsed = parseJsonObject(commandResult.stdout);
  return {
    ok: commandResult.exitCode === 0 && parsed?.schema_version === "gui.job_outputs.v1",
    jobId: job.jobId,
    outputDir,
    manifest: parsed ?? {},
    stdout: commandResult.stdout,
    stderr: commandResult.stderr,
  };
}

export function localGuiBridgePlugin(options: { repoRoot: string; pythonExecutable?: string }): Plugin {
  const jobRegistry = createGuiJobRegistry();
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

      server.middlewares.use("/api/gui/run-jobs", async (req: any, res: any) => {
        try {
          const requestUrl = new URL(req.url ?? "/", "http://localhost");
          const eventMatch = requestUrl.pathname.match(/^\/([^/]+)\/events$/);
          const outputsMatch = requestUrl.pathname.match(/^\/([^/]+)\/outputs$/);
          const stopMatch = requestUrl.pathname.match(/^\/([^/]+)\/stop$/);

          if (req.method === "POST" && requestUrl.pathname === "/") {
            const body = await readRequestJson(req);
            const response = await startGuiJobViaBridge(
              body as StartGuiJobRequest,
              {
                repoRoot: options.repoRoot,
                pythonExecutable: options.pythonExecutable,
              },
              jobRegistry,
            );
            sendJson(res, 200, response);
            return;
          }

          if (req.method === "GET" && eventMatch) {
            const response = getGuiJobEventsViaBridge(
              {
                jobId: decodeURIComponent(eventMatch[1]),
                after: Number(requestUrl.searchParams.get("after") ?? 0),
              },
              jobRegistry,
            );
            sendJson(res, 200, response);
            return;
          }

          if (req.method === "GET" && outputsMatch) {
            const response = await listGuiJobOutputsViaBridge(
              {
                jobId: decodeURIComponent(outputsMatch[1]),
              },
              {
                repoRoot: options.repoRoot,
                pythonExecutable: options.pythonExecutable,
              },
              jobRegistry,
            );
            sendJson(res, response.ok ? 200 : 422, response);
            return;
          }

          if (req.method === "POST" && stopMatch) {
            const body = await readRequestJson(req);
            const response = stopGuiJobViaBridge(
              {
                jobId: decodeURIComponent(stopMatch[1]),
                mode: (body as { mode?: "graceful" | "force" }).mode ?? "graceful",
              },
              jobRegistry,
            );
            sendJson(res, 200, response);
            return;
          }

          res.statusCode = 405;
          res.end("Method Not Allowed");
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

function resolveRepoDirectory(repoRoot: string, relativePath: string, label: string): string {
  if (path.isAbsolute(relativePath)) {
    throw new Error(`${label} must be a repository-relative path.`);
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

function spawnProcess(invocation: CommandInvocation): SpawnedGuiJobProcess {
  return spawn(invocation.command, invocation.args, {
    cwd: invocation.cwd,
    windowsHide: true,
    stdio: ["ignore", "pipe", "pipe"],
  });
}

function attachGuiJobProcess(job: ManagedGuiJob): void {
  const pushStdout = createLineReader((line) => {
    job.stdout += `${line}\n`;
    const parsed = parseJsonObject(line) as GuiJobEvent | null;
    if (parsed && typeof parsed.type === "string") {
      job.events.push(parsed);
      applyGuiJobEvent(job, parsed);
    }
  });
  job.process.stdout.on("data", (chunk: Buffer) => pushStdout(chunk.toString("utf-8")));
  job.process.stderr.on("data", (chunk: Buffer) => {
    job.stderr += chunk.toString("utf-8");
  });
  job.process.on("close", (code: number | null) => {
    if (job.status === "starting" || job.status === "running") {
      job.status = code === 0 ? "completed" : "failed";
    }
  });
  job.process.on("error", (error: Error) => {
    job.stderr += error.message;
    job.status = "failed";
  });
}

function applyGuiJobEvent(job: ManagedGuiJob, event: GuiJobEvent): void {
  if (typeof event.config_path === "string") {
    job.configPath = event.config_path;
  }
  if (typeof event.output_dir === "string") {
    job.outputDir = event.output_dir;
  }
  if (event.type === "job_started") {
    job.status = "running";
  } else if (event.type === "job_completed") {
    job.status = "completed";
  } else if (event.type === "job_failed") {
    job.status = "failed";
  } else if (event.type === "job_cancelled") {
    job.status = "cancelled";
  } else if (event.type === "job_killed") {
    job.status = "killed";
  }
}

function createLineReader(onLine: (line: string) => void): (chunk: string) => void {
  let buffer = "";
  return (chunk: string) => {
    buffer += chunk;
    while (true) {
      const newlineIndex = buffer.indexOf("\n");
      if (newlineIndex < 0) {
        return;
      }
      const line = buffer.slice(0, newlineIndex).trim();
      buffer = buffer.slice(newlineIndex + 1);
      if (line) {
        onLine(line);
      }
    }
  };
}

function defaultCreateJobId(): string {
  return `job_${randomUUID().replace(/-/g, "").slice(0, 16)}`;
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
