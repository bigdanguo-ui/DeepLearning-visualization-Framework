import { useCallback, useEffect, useMemo, useState } from "react";
import {
  Background,
  Controls,
  Handle,
  MiniMap,
  Position,
  ReactFlow,
  type Connection,
  type Edge,
  type EdgeChange,
  type Node,
  type NodeChange,
  type NodeProps,
  type XYPosition,
} from "@xyflow/react";
import {
  toReactFlowGraph,
  type ComponentNodeData,
  type ExternalInputNodeData,
  type PackageGroupNodeData,
} from "./graphAdapter";
import {
  loadComponentCatalog,
  type CatalogComponent,
  type CatalogDataModule,
  type CatalogLoss,
  type CatalogTemplate,
  type ComponentCatalogDocument,
} from "./componentCatalogClient";
import { deleteComponentTemplate, saveComponentTemplate } from "./componentTemplateClient";
import { compileConfigDraft, type CompileBridgeResponse, type ConfigDraft } from "./configCompilerClient";
import { draftFromImportResponse, importConfigPath } from "./configImportClient";
import {
  addDraftComponentFromCatalog,
  createConfigDraft,
  removeDraftComponent,
  removeDraftSpecialNode,
  renameDraftComponent,
  setDraftDataModuleFromCatalog,
  setDraftLossFromCatalog,
  uniqueDraftComponentName,
  updateDraftComponentEnabled,
  updateDraftComponentParam,
  updateDraftComponentTraining,
  updateDraftComponentTarget,
  updateDraftSpecialNodeParam,
  updateDraftSpecialNodeTarget,
  updateDraftPortPath,
} from "./configDraftEditing";
import { graphFromConfigDraft } from "./configDraftGraph";
import {
  compileDiagnosticsFromResponse,
  experimentNameOfDraft,
} from "./configDraft";
import { getGuiJobEvents, getGuiJobOutputs, startGuiJob, stopGuiJob } from "./runConsoleClient";
import {
  applyRunConsoleEvent,
  attachJobOutputManifest,
  canStartRunJob,
  createCanvasPage,
  createRunConsoleState,
  isActiveJob,
  markPageDirty,
  markPageRunnableConfig,
  registerStartedJob,
  resourceConflictWarnings,
  type JobType,
  type RunConsoleState,
  type RunJobSummary,
} from "./runConsoleState";
import {
  declaredDevicesFromDraft,
  predictRunPolicyFromDraft,
  trainingRunPolicyFromDraft,
  updatePredictRunPolicy,
  updateTrainingRunPolicy,
  type PredictRunPolicyForm,
  type TrainingRunPolicyForm,
} from "./runPolicyEditing";
import type { NodePatch, PortPathPatch } from "./graphEditing";
import type { ComponentStructure, GraphDiagnostic, GraphDocument, GraphPort } from "./graphContract";

type ComponentFlowNode = Node<ComponentNodeData, "component">;
type ExternalInputFlowNode = Node<ExternalInputNodeData, "externalInput">;
type PackageGroupFlowNode = Node<PackageGroupNodeData, "packageGroup">;

const nodeTypes = {
  component: ComponentNode,
  externalInput: ExternalInputNode,
  packageGroup: PackageGroupNode,
};

const DEFAULT_PAGE_ID = "page-main";

export default function App() {
  const [graph, setGraph] = useState<GraphDocument | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [collapsedGroupIds, setCollapsedGroupIds] = useState<Set<string>>(new Set());
  const [selectedNodeId, setSelectedNodeId] = useState<string | null>(null);
  const [selectedEdgeId, setSelectedEdgeId] = useState<string | null>(null);
  const [nodePositions, setNodePositions] = useState<Record<string, XYPosition>>({});
  const [configDraft, setConfigDraft] = useState<ConfigDraft | null>(null);
  const [compileState, setCompileState] = useState<"idle" | "running" | "success" | "error">("idle");
  const [compileMessage, setCompileMessage] = useState<string | null>(null);
  const [compileResponse, setCompileResponse] = useState<CompileBridgeResponse | null>(null);
  const [compileDiagnostics, setCompileDiagnostics] = useState<GraphDiagnostic[]>([]);
  const [catalog, setCatalog] = useState<ComponentCatalogDocument | null>(null);
  const [catalogError, setCatalogError] = useState<string | null>(null);
  const [experimentNameInput, setExperimentNameInput] = useState("visual_occ");
  const [displayNameInput, setDisplayNameInput] = useState("");
  const [selectedDataModuleTarget, setSelectedDataModuleTarget] = useState("");
  const [selectedCatalogTarget, setSelectedCatalogTarget] = useState("");
  const [selectedLossTarget, setSelectedLossTarget] = useState("");
  const [newComponentName, setNewComponentName] = useState("");
  const [importConfigPathInput, setImportConfigPathInput] = useState("configs/vae_3d_occ.yaml");
  const [outputPathInput, setOutputPathInput] = useState("configs/visual_occ.yaml");
  const [templateNameInput, setTemplateNameInput] = useState("");
  const [templateComponentsInput, setTemplateComponentsInput] = useState("");
  const [templateDeleteName, setTemplateDeleteName] = useState("");
  const [templateState, setTemplateState] = useState<"idle" | "running" | "success" | "error">("idle");
  const [templateMessage, setTemplateMessage] = useState<string | null>(null);
  const [importState, setImportState] = useState<"idle" | "running" | "success" | "error">("idle");
  const [runConsole, setRunConsole] = useState<RunConsoleState>(() => ({
    ...createRunConsoleState(),
    activePageId: DEFAULT_PAGE_ID,
    pages: {
      [DEFAULT_PAGE_ID]: createCanvasPage({ pageId: DEFAULT_PAGE_ID, title: "主画布" }),
    },
  }));
  const [jobEventCursors, setJobEventCursors] = useState<Record<string, number>>({});
  const [runMessage, setRunMessage] = useState<string | null>(null);

  const refreshCatalog = useCallback(async () => {
    const loadedCatalog = await loadComponentCatalog();
    setCatalog(loadedCatalog);
    setCatalogError(null);
    setSelectedDataModuleTarget((current) => current || loadedCatalog.datamodules[0]?.target || "");
    setSelectedCatalogTarget((current) => current || loadedCatalog.components[0]?.target || "");
    setSelectedLossTarget((current) => current || loadedCatalog.losses[0]?.target || "");
    setTemplateDeleteName((current) => current || loadedCatalog.templates?.[0]?.name || "");
    return loadedCatalog;
  }, []);

  useEffect(() => {
    let cancelled = false;
    void refreshCatalog()
      .then(() => {
        if (cancelled) {
          return;
        }
      })
      .catch((error) => {
        if (!cancelled) {
          setCatalogError(error instanceof Error ? error.message : String(error));
        }
      });
    return () => {
      cancelled = true;
    };
  }, [refreshCatalog]);

  const toggleGroup = useCallback((groupId: string) => {
    setCollapsedGroupIds((current) => {
      const next = new Set(current);
      if (next.has(groupId)) {
        next.delete(groupId);
      } else {
        next.add(groupId);
      }
      return next;
    });
  }, []);

  useEffect(() => {
    if (!configDraft || !catalog || compileState !== "idle" || compileResponse) {
      return;
    }
    const previewGraph = graphFromConfigDraft(configDraft, catalog);
    setGraph(previewGraph);
    setCompileDiagnostics([]);
    setSelectedNodeId((current) => {
      if (current && previewGraph.nodes.some((node) => node.id === current)) {
        return current;
      }
      if (current && previewGraph.groups.some((group) => group.id === current)) {
        return current;
      }
      return previewGraph.nodes[0]?.id ?? previewGraph.groups[0]?.id ?? null;
    });
  }, [catalog, compileResponse, compileState, configDraft]);

  const markDraftDirty = useCallback((message: string) => {
    setCompileState("idle");
    setCompileMessage(message);
    setCompileResponse(null);
    setCompileDiagnostics([]);
    setLoadError(null);
    setRunConsole((current) => markPageDirty(current, DEFAULT_PAGE_ID));
  }, []);

  const updateOutputPathInput = useCallback(
    (value: string) => {
      setOutputPathInput(value);
      if (compileState === "success") {
        setCompileState("idle");
        setCompileMessage("导出路径已更新，重新编译后写入新位置。");
        setCompileResponse(null);
      }
    },
    [compileState],
  );

  const onNodesChange = useCallback((changes: NodeChange[]) => {
    setNodePositions((current) => {
      let next = current;
      for (const change of changes) {
        if (change.type !== "position" || !change.position) {
          continue;
        }
        if (next === current) {
          next = { ...current };
        }
        next[change.id] = change.position;
      }
      return next;
    });
  }, []);

  const importYamlConfig = useCallback(async () => {
    const configPath = importConfigPathInput.trim();
    if (!configPath || importState === "running") {
      return;
    }
    setImportState("running");
    setLoadError(null);
    setCompileMessage("正在导入已有 YAML 为前端会话...");
    try {
      const response = await importConfigPath({ configPath });
      if (!response.ok) {
        setImportState("error");
        setCompileMessage(response.stderr || "配置导入失败。");
        return;
      }
      const draft = draftFromImportResponse(response);
      setConfigDraft(draft);
      setRunConsole((current) =>
        markPageRunnableConfig(
          {
            ...current,
            pages: {
              ...current.pages,
              [DEFAULT_PAGE_ID]: {
                ...(current.pages[DEFAULT_PAGE_ID] ?? createCanvasPage({ pageId: DEFAULT_PAGE_ID, title: "主画布" })),
                draft,
              },
            },
          },
          DEFAULT_PAGE_ID,
          { configPath, source: "import" },
        ),
      );
      setOutputPathInput(defaultOutputPathForDraft(draft));
      setGraph(null);
      setCollapsedGroupIds(new Set());
      setSelectedNodeId(null);
      setNodePositions({});
      setCompileState("idle");
      setCompileResponse(null);
      setCompileDiagnostics(response.diagnostics ?? []);
      setImportState("success");
      setCompileMessage("已导入为前端会话，可继续编辑后编译。");
    } catch (error) {
      setImportState("error");
      setLoadError(error instanceof Error ? error.message : String(error));
    }
  }, [importConfigPathInput, importState]);

  const createDraftFromForm = useCallback(() => {
    try {
      const draft = createConfigDraft({
        experimentName: experimentNameInput,
        displayName: displayNameInput,
      });
      setConfigDraft(draft);
      setRunConsole((current) => ({
        ...current,
        pages: {
          ...current.pages,
          [DEFAULT_PAGE_ID]: {
            ...(current.pages[DEFAULT_PAGE_ID] ?? createCanvasPage({ pageId: DEFAULT_PAGE_ID, title: "主画布" })),
            draft,
            compileState: "dirty",
            runnableConfig: null,
          },
        },
      }));
      setOutputPathInput(defaultOutputPathForDraft(draft));
      setGraph(null);
      setCollapsedGroupIds(new Set());
      setSelectedNodeId(null);
      setNodePositions({});
      setCompileState("idle");
      setCompileMessage("已创建前端会话，添加组件后点击编译生成导出 YAML。");
      setCompileResponse(null);
      setCompileDiagnostics([]);
      setLoadError(null);
    } catch (error) {
      setLoadError(error instanceof Error ? error.message : String(error));
    }
  }, [displayNameInput, experimentNameInput]);

  const compileDraft = useCallback(async () => {
    if (!configDraft || compileState === "running") {
      return;
    }
    setCompileState("running");
    setCompileMessage("正在编译导出 YAML...");
    setCompileResponse(null);
    setCompileDiagnostics([]);
    try {
      const response = await compileConfigDraft(configDraft, outputPathInput.trim() || defaultOutputPathForDraft(configDraft));
      setCompileResponse(response);
      if (!response.ok) {
        setCompileDiagnostics(compileDiagnosticsFromResponse(response));
        setCompileState("error");
        setCompileMessage("配置编译失败，查看编译诊断。");
        return;
      }
      setCompileDiagnostics([]);
      setCompileState("success");
      setCompileMessage(`已编译到 ${response.configPath}`);
      setRunConsole((current) =>
        markPageRunnableConfig(
          {
            ...current,
            pages: {
              ...current.pages,
              [DEFAULT_PAGE_ID]: {
                ...(current.pages[DEFAULT_PAGE_ID] ?? createCanvasPage({ pageId: DEFAULT_PAGE_ID, title: "主画布" })),
                draft: configDraft,
              },
            },
          },
          DEFAULT_PAGE_ID,
          { configPath: response.configPath, source: "compile" },
        ),
      );
    } catch (error) {
      setCompileState("error");
      setCompileMessage(error instanceof Error ? error.message : String(error));
    }
  }, [compileState, configDraft, outputPathInput]);

  const startRunJobFromPage = useCallback(
    async (jobType: JobType) => {
      const guard = canStartRunJob(runConsole, DEFAULT_PAGE_ID);
      if (!guard.ok) {
        setRunMessage(guard.message);
        return;
      }
      const page = runConsole.pages[DEFAULT_PAGE_ID];
      const configPath = page.runnableConfig?.configPath;
      if (!configPath) {
        setRunMessage("当前画布没有可运行配置。");
        return;
      }
      setRunMessage(jobType === "train" ? "正在启动训练作业..." : "正在启动推理作业...");
      try {
        const response = await startGuiJob({
          pageId: DEFAULT_PAGE_ID,
          jobType,
          configPath,
        });
        setRunConsole((current) =>
          registerStartedJob(current, DEFAULT_PAGE_ID, {
            jobId: response.jobId,
            jobType,
            configPath,
            outputDir: "",
            devices: declaredDevicesFromDraft(configDraft, jobType),
          }),
        );
        setJobEventCursors((current) => ({ ...current, [response.jobId]: 0 }));
        setRunMessage(`作业 ${response.jobId} 已提交。`);
      } catch (error) {
        setRunMessage(error instanceof Error ? error.message : String(error));
      }
    },
    [configDraft, runConsole],
  );

  const stopRunJobFromPage = useCallback(async (jobId: string, mode: "graceful" | "force") => {
    try {
      await stopGuiJob({ jobId, mode });
      setRunMessage(mode === "force" ? `已请求强制终止 ${jobId}。` : `已请求优雅停止 ${jobId}。`);
    } catch (error) {
      setRunMessage(error instanceof Error ? error.message : String(error));
    }
  }, []);

  const refreshRunJobOutputs = useCallback(async (jobId: string) => {
    try {
      const response = await getGuiJobOutputs({ jobId });
      setRunConsole((current) => attachJobOutputManifest(current, DEFAULT_PAGE_ID, jobId, response.manifest));
      setRunMessage(`已刷新 ${jobId} 的输出清单。`);
    } catch (error) {
      setRunMessage(error instanceof Error ? error.message : String(error));
    }
  }, []);

  const applyTrainingRunPolicyPatch = useCallback(
    (patch: Partial<TrainingRunPolicyForm>) => {
      if (!configDraft) {
        return;
      }
      setConfigDraft(updateTrainingRunPolicy(configDraft, patch));
      markDraftDirty("运行策略已修改，需要重新编译后才能运行。");
    },
    [configDraft, markDraftDirty],
  );

  const applyPredictRunPolicyPatch = useCallback(
    (patch: Partial<PredictRunPolicyForm>) => {
      if (!configDraft) {
        return;
      }
      setConfigDraft(updatePredictRunPolicy(configDraft, patch));
      markDraftDirty("推理策略已修改，需要重新编译后才能运行。");
    },
    [configDraft, markDraftDirty],
  );

  useEffect(() => {
    const activeJobIds = Object.values(runConsole.pages)
      .flatMap((page) => Object.values(page.jobs))
      .filter((job) => isActiveJob(job.status))
      .map((job) => job.jobId);
    if (activeJobIds.length === 0) {
      return;
    }

    const timer = window.setInterval(() => {
      for (const jobId of activeJobIds) {
        void getGuiJobEvents({ jobId, after: jobEventCursors[jobId] ?? 0 })
          .then((response) => {
            setJobEventCursors((current) => ({ ...current, [jobId]: response.next }));
            setRunConsole((current) =>
              response.events.reduce<RunConsoleState>((nextState, event) => applyRunConsoleEvent(nextState, event), current),
            );
          })
          .catch((error) => {
            setRunMessage(error instanceof Error ? error.message : String(error));
          });
      }
    }, 1000);

    return () => window.clearInterval(timer);
  }, [jobEventCursors, runConsole.pages]);

  const applyNodePatch = useCallback(
    (componentId: string, patch: NodePatch) => {
      if (!configDraft) {
        return;
      }
      try {
        if (componentId === "datamodule" || componentId === "task.loss") {
          let nextDraft = configDraft;
          if (patch.target !== undefined) {
            nextDraft = updateDraftSpecialNodeTarget(nextDraft, componentId, patch.target ?? "");
          }
          setConfigDraft(nextDraft);
          markDraftDirty("节点已修改，重新编译后生成新的导出 YAML。");
          return;
        }
        let nextDraft = configDraft;
        let activeComponentId = componentId;
        if (patch.name !== undefined && patch.name.trim() !== componentId) {
          activeComponentId = uniqueDraftComponentName(nextDraft, patch.name.trim(), componentId);
          nextDraft = renameDraftComponent(nextDraft, componentId, activeComponentId);
        }
        if (patch.target !== undefined) {
          nextDraft = updateDraftComponentTarget(nextDraft, activeComponentId, patch.target ?? "");
        }
        if (patch.enabled !== undefined) {
          nextDraft = updateDraftComponentEnabled(nextDraft, activeComponentId, patch.enabled);
        }
        setConfigDraft(nextDraft);
        setSelectedNodeId(activeComponentId);
        markDraftDirty("会话已修改，重新编译后生成新的导出 YAML。");
      } catch (error) {
        setLoadError(error instanceof Error ? error.message : String(error));
      }
    },
    [configDraft, markDraftDirty],
  );

  const applyPortPathPatch = useCallback(
    (patch: PortPathPatch) => {
      if (!configDraft) {
        return;
      }
      if (patch.componentId === "task.loss" && patch.direction === "inputs") {
        const lossNode = graph?.nodes.find((node) => node.id === "task.loss");
        const paramName = Object.entries(lossNode?.params ?? {}).find(
          ([, value]) => typeof value === "string" && value === patch.portName,
        )?.[0];
        if (!paramName) {
          setLoadError(`Loss 输入 ${patch.portName} 没有可编辑的路径参数，不能从画布直接改线。`);
          return;
        }
        setConfigDraft(updateDraftSpecialNodeParam(configDraft, "task.loss", paramName, patch.path ?? ""));
        markDraftDirty("Loss 输入路径已更新，重新编译后刷新导出 YAML。");
        return;
      }
      setConfigDraft(updateDraftPortPath(configDraft, patch));
      markDraftDirty("端口路径已更新，重新编译后刷新导出 YAML。");
    },
    [configDraft, graph, markDraftDirty],
  );

  const applyParamPatch = useCallback(
    (componentId: string, paramName: string, value: unknown) => {
      if (!configDraft) {
        return;
      }
      if (componentId === "datamodule" || componentId === "task.loss") {
        setConfigDraft(updateDraftSpecialNodeParam(configDraft, componentId, paramName, value));
        markDraftDirty("节点参数已更新，重新编译后刷新导出 YAML。");
        return;
      }
      setConfigDraft(updateDraftComponentParam(configDraft, componentId, paramName, value));
      markDraftDirty("组件参数已更新，重新编译后刷新导出 YAML。");
    },
    [configDraft, markDraftDirty],
  );

  const applyTrainingPatch = useCallback(
    (
      componentId: string,
      patch: { frozen?: boolean; initCheckpoint?: string | null; strictLoad?: boolean },
    ) => {
      if (!configDraft || componentId === "datamodule" || componentId === "task.loss") {
        return;
      }
      setConfigDraft(updateDraftComponentTraining(configDraft, componentId, patch));
      markDraftDirty("组件训练状态已更新，重新编译后写入 task.freeze / task.init_components。");
    },
    [configDraft, markDraftDirty],
  );

  const deleteDraftComponent = useCallback(
    (componentId: string) => {
      if (!configDraft) {
        return;
      }
      if (componentId === "datamodule" || componentId === "task.loss") {
        setConfigDraft(removeDraftSpecialNode(configDraft, componentId));
        setSelectedNodeId(null);
        setNodePositions((current) => {
          const { [componentId]: _removed, ...rest } = current;
          return rest;
        });
        markDraftDirty(`已移除节点 ${componentId}，重新编译后生成新的导出 YAML。`);
        return;
      }
      setConfigDraft(removeDraftComponent(configDraft, componentId));
      setSelectedNodeId(null);
      setNodePositions((current) => {
        const { [componentId]: _removed, ...rest } = current;
        return rest;
      });
      markDraftDirty(`已删除组件 ${componentId}，重新编译后生成新的导出 YAML。`);
    },
    [configDraft, markDraftDirty],
  );

  const selectedDataModule = useMemo(
    () => catalog?.datamodules.find((datamodule) => datamodule.target === selectedDataModuleTarget) ?? null,
    [catalog, selectedDataModuleTarget],
  );

  const selectedCatalogComponent = useMemo(
    () => catalog?.components.find((component) => component.target === selectedCatalogTarget) ?? null,
    [catalog, selectedCatalogTarget],
  );

  const selectedLoss = useMemo(
    () => catalog?.losses.find((loss) => loss.target === selectedLossTarget) ?? null,
    [catalog, selectedLossTarget],
  );

  useEffect(() => {
    const group = graph?.groups.find((candidate) => candidate.id === selectedNodeId);
    if (!group) {
      return;
    }
    setTemplateNameInput(group.template);
    setTemplateComponentsInput(group.node_ids.join(", "));
    setTemplateDeleteName(group.template);
  }, [graph, selectedNodeId]);

  const setSelectedDataModule = useCallback(() => {
    if (!configDraft || !selectedDataModule) {
      return;
    }
    setConfigDraft(setDraftDataModuleFromCatalog(configDraft, selectedDataModule));
    setSelectedNodeId("datamodule");
    markDraftDirty(`已设置 DataModule ${selectedDataModule.name}，实时预览已更新。`);
  }, [configDraft, markDraftDirty, selectedDataModule]);

  const setSelectedLossNode = useCallback(() => {
    if (!configDraft || !selectedLoss) {
      return;
    }
    setConfigDraft(setDraftLossFromCatalog(configDraft, selectedLoss));
    setSelectedNodeId("task.loss");
    markDraftDirty(`已设置 Loss ${selectedLoss.name}，实时预览已更新。`);
  }, [configDraft, markDraftDirty, selectedLoss]);

  const addSelectedComponent = useCallback(() => {
    if (!configDraft || !selectedCatalogComponent) {
      return;
    }
    try {
      const requestedName = newComponentName.trim() || suggestedComponentName(selectedCatalogComponent);
      const componentName = uniqueDraftComponentName(configDraft, requestedName);
      setConfigDraft((current) =>
        current ? addDraftComponentFromCatalog(current, selectedCatalogComponent, componentName) : current,
      );
      setNewComponentName("");
      setSelectedNodeId(componentName);
      markDraftDirty(`已添加组件 ${componentName}，实时预览已更新。编译后写出导出 YAML。`);
    } catch (error) {
      setLoadError(error instanceof Error ? error.message : String(error));
    }
  }, [configDraft, markDraftDirty, newComponentName, selectedCatalogComponent]);

  const saveTemplateFromForm = useCallback(async () => {
    if (!configDraft || templateState === "running") {
      return;
    }
    const componentNames = parseComponentNameList(templateComponentsInput);
    if (!templateNameInput.trim() || componentNames.length === 0) {
      setTemplateState("error");
      setTemplateMessage("需要填写模板名和至少一个组件名。");
      return;
    }
    setTemplateState("running");
    setTemplateMessage("正在保存组件组合模板...");
    try {
      const response = await saveComponentTemplate({
        session: configDraft,
        templateName: templateNameInput.trim(),
        componentNames,
      });
      if (!response.ok) {
        setTemplateState("error");
        setTemplateMessage(response.error || response.stderr || "组件组合模板保存失败。");
        return;
      }
      await refreshCatalog();
      setTemplateState("success");
      setTemplateDeleteName(templateNameInput.trim());
      setTemplateMessage(`已保存模板 ${templateNameInput.trim()}。`);
    } catch (error) {
      setTemplateState("error");
      setTemplateMessage(error instanceof Error ? error.message : String(error));
    }
  }, [configDraft, refreshCatalog, templateComponentsInput, templateNameInput, templateState]);

  const deleteTemplateFromForm = useCallback(async () => {
    const name = templateDeleteName.trim();
    if (!name || templateState === "running") {
      return;
    }
    if (!window.confirm(`确定永久删除组件组合模板 ${name} 吗？`)) {
      return;
    }
    setTemplateState("running");
    setTemplateMessage("正在删除组件组合模板...");
    try {
      const response = await deleteComponentTemplate({ templateName: name });
      if (!response.ok) {
        setTemplateState("error");
        setTemplateMessage(response.error || response.stderr || "组件组合模板删除失败。");
        return;
      }
      const loadedCatalog = await refreshCatalog();
      setTemplateDeleteName(loadedCatalog.templates?.[0]?.name ?? "");
      setTemplateState("success");
      setTemplateMessage(`已永久删除模板 ${name}。`);
    } catch (error) {
      setTemplateState("error");
      setTemplateMessage(error instanceof Error ? error.message : String(error));
    }
  }, [refreshCatalog, templateDeleteName, templateState]);

  const resetLayout = useCallback(() => {
    setNodePositions({});
  }, []);

  const connectPorts = useCallback(
    (connection: Connection) => {
      if (!graph || !configDraft || !connection.source || !connection.target || !connection.targetHandle) {
        return;
      }
      const sourcePath = outputPathForConnection(graph, connection);
      const targetPort = portNameFromHandle(connection.targetHandle, "in");
      if (!sourcePath || !targetPort) {
        return;
      }
      applyPortPathPatch({
        componentId: connection.target,
        direction: "inputs",
        portName: targetPort,
        path: sourcePath,
      });
      setSelectedEdgeId(null);
    },
    [applyPortPathPatch, configDraft, graph],
  );

  const disconnectEdge = useCallback(
    (edgeId: string) => {
      const edge = graph?.edges.find((candidate) => candidate.id === edgeId);
      if (!edge?.target.component || !edge.target.port) {
        return;
      }
      applyPortPathPatch({
        componentId: edge.target.component,
        direction: "inputs",
        portName: edge.target.port,
        path: null,
      });
    },
    [applyPortPathPatch, graph],
  );

  const onEdgesChange = useCallback(
    (changes: EdgeChange[]) => {
      for (const change of changes) {
        if (change.type === "remove") {
          disconnectEdge(change.id);
        }
      }
      setSelectedEdgeId((current) => {
        let next = current;
        for (const change of changes) {
          if (change.type === "select") {
            next = change.selected ? change.id : next === change.id ? null : next;
          }
          if (change.type === "remove" && next === change.id) {
            next = null;
          }
        }
        return next;
      });
    },
    [disconnectEdge],
  );

  const reconnectPorts = useCallback(
    (oldEdge: Edge, connection: Connection) => {
      if (!graph || !configDraft) {
        return;
      }
      const previousEdge = graph.edges.find((candidate) => candidate.id === oldEdge.id);
      const targetComponent = connection.target ?? previousEdge?.target.component ?? null;
      const targetPort =
        portNameFromHandle(connection.targetHandle, "in") ?? previousEdge?.target.port ?? null;
      const sourcePath = outputPathForConnection(graph, {
        ...connection,
        source: connection.source ?? oldEdge.source,
        sourceHandle: connection.sourceHandle ?? oldEdge.sourceHandle ?? null,
        target: targetComponent,
        targetHandle: connection.targetHandle ?? oldEdge.targetHandle ?? null,
      });
      if (!targetComponent || !targetPort || !sourcePath) {
        return;
      }
      if (
        previousEdge?.target.component &&
        previousEdge.target.port &&
        (previousEdge.target.component !== targetComponent || previousEdge.target.port !== targetPort)
      ) {
        applyPortPathPatch({
          componentId: previousEdge.target.component,
          direction: "inputs",
          portName: previousEdge.target.port,
          path: null,
        });
      }
      applyPortPathPatch({
        componentId: targetComponent,
        direction: "inputs",
        portName: targetPort,
        path: sourcePath,
      });
      setSelectedEdgeId(null);
    },
    [applyPortPathPatch, configDraft, graph],
  );

  const flowGraph = useMemo(
    () =>
      graph
        ? toReactFlowGraph(graph, {
            collapsedGroupIds,
            onToggleGroup: toggleGroup,
            nodePositions,
            selectedNodeId,
            selectedEdgeId,
            canEditDraft: Boolean(configDraft),
            onUpdateNode: applyNodePatch,
            onUpdateTraining: applyTrainingPatch,
            onUpdatePortPath: applyPortPathPatch,
            onUpdateParam: applyParamPatch,
            onDeleteComponent: deleteDraftComponent,
          })
        : { nodes: [], edges: [] },
    [
      applyNodePatch,
      applyParamPatch,
      applyTrainingPatch,
      applyPortPathPatch,
      collapsedGroupIds,
      configDraft,
      deleteDraftComponent,
      graph,
      nodePositions,
      selectedEdgeId,
      selectedNodeId,
      toggleGroup,
    ],
  );

  const diagnostics = compileState === "error" && compileDiagnostics.length > 0 ? compileDiagnostics : graph?.diagnostics ?? [];
  const errorCount = diagnostics.filter((diagnostic) => diagnostic.severity === "error").length;
  const warningCount = diagnostics.filter((diagnostic) => diagnostic.severity === "warning").length;
  const isDraftPreview = Boolean(graph?.metadata.session_preview);
  const isEdited = Boolean(configDraft) || Boolean(graph?.metadata.edited_in_gui);
  const sourcePath = graph ? String(graph.metadata.config_path ?? "frontend-session") : "等待新建或导入 YAML";
  const sourceLabel = isDraftPreview ? `${sourcePath} · 前端会话预览` : sourcePath;
  const editStateLabel = isDraftPreview
    ? "会话预览"
    : configDraft && compileState === "success"
      ? "导出 YAML 已编译"
      : configDraft
        ? "等待编译"
        : "未创建会话";
  const hasCustomLayout = Object.keys(nodePositions).length > 0;
  const draftExperimentName = configDraft ? experimentNameOfDraft(configDraft) : null;
  const activeRunPage = runConsole.pages[DEFAULT_PAGE_ID];
  const runGuard = canStartRunJob(runConsole, DEFAULT_PAGE_ID);
  const runJobs = Object.values(activeRunPage?.jobs ?? {}).sort((a, b) => a.jobId.localeCompare(b.jobId));
  const runWarnings = resourceConflictWarnings(runConsole);
  const hasActiveRun = runJobs.some((job) => isActiveJob(job.status));
  const trainingPolicy = trainingRunPolicyFromDraft(configDraft);
  const predictPolicy = predictRunPolicyFromDraft(configDraft);

  return (
    <main className="app-shell">
      <header className="topbar">
        <div className="brand">
          <span className="brand-mark">BV</span>
          <div>
            <h1>配置编排器</h1>
            <p>{sourceLabel}</p>
          </div>
        </div>

        <div className="toolbar-actions">
          <span className={`status-chip edit-state ${isEdited ? "warning" : "ok"}`}>
            {editStateLabel}
          </span>
          <span className={`status-chip ${errorCount > 0 ? "error" : warningCount > 0 ? "warning" : "ok"}`}>
            {graph ? (errorCount > 0 ? "存在错误" : warningCount > 0 ? "存在警告" : "接口正常") : "未载入"}
          </span>
          <button className="pixel-button ghost" type="button" disabled={!hasCustomLayout} onClick={resetLayout}>
            重置布局
          </button>
          <button
            className="pixel-button primary"
            type="button"
            disabled={!configDraft || compileState === "running"}
            onClick={() => void compileDraft()}
          >
            {compileState === "running" ? "编译中" : "编译导出 YAML"}
          </button>
        </div>
      </header>

      {loadError ? <div className="load-error">{loadError}</div> : null}
      {configDraft || compileMessage ? (
        <div className={`compile-bar ${compileState}`}>
          <strong>{draftExperimentName ? `会话 ${draftExperimentName}` : "前端会话"}</strong>
          <span>{compileMessage ?? "等待编译。"}</span>
          {compileResponse?.files.configYaml ? <small>导出 YAML 已返回</small> : null}
        </div>
      ) : null}

      <section className="workspace">
        <div className="graph-panel">
          {graph ? (
            <ReactFlow
              className={`pixel-flow${hasActiveRun ? " is-running" : ""}`}
              nodes={flowGraph.nodes}
              edges={flowGraph.edges}
              nodeTypes={nodeTypes}
              onNodesChange={onNodesChange}
              onEdgesChange={onEdgesChange}
              fitView
              minZoom={0.2}
              maxZoom={1.8}
              nodesDraggable
              nodesConnectable={Boolean(configDraft)}
              edgesReconnectable={Boolean(configDraft)}
              deleteKeyCode={["Backspace", "Delete"]}
              onConnect={connectPorts}
              onReconnect={reconnectPorts}
              onEdgeClick={(_, edge) => {
                setSelectedEdgeId(edge.id);
                setSelectedNodeId(null);
              }}
              onNodeClick={(_, node) => {
                setSelectedNodeId(node.id);
                setSelectedEdgeId(null);
              }}
              onPaneClick={() => {
                setSelectedNodeId(null);
                setSelectedEdgeId(null);
              }}
            >
              <Background color="#9aa8a0" gap={24} size={1} />
              <Controls />
              <MiniMap pannable zoomable />
            </ReactFlow>
          ) : (
            <div className="empty-state">
              <strong>没有前端会话</strong>
              <span>新建会话或导入已有 YAML 后会立即显示可编辑预览。</span>
            </div>
          )}
        </div>

        <aside className="side-panel">
          <section className="summary" aria-label="图统计">
            <StatCard label="组件" value={graph?.nodes.length ?? 0} />
            <StatCard label="连线" value={graph?.edges.length ?? 0} />
            <StatCard label="错误" value={errorCount} tone={errorCount > 0 ? "danger" : undefined} />
            <StatCard label="警告" value={warningCount} tone={warningCount > 0 ? "warning" : undefined} />
          </section>
          <DraftComposer
            catalog={catalog}
            catalogError={catalogError}
            configDraft={configDraft}
            importConfigPath={importConfigPathInput}
            outputPath={outputPathInput}
            importState={importState}
            experimentName={experimentNameInput}
            displayName={displayNameInput}
            selectedDataModuleTarget={selectedDataModuleTarget}
            selectedTarget={selectedCatalogTarget}
            selectedLossTarget={selectedLossTarget}
            componentName={newComponentName}
            selectedDataModule={selectedDataModule}
            selectedComponent={selectedCatalogComponent}
            selectedLoss={selectedLoss}
            onImportConfigPathChange={setImportConfigPathInput}
            onOutputPathChange={updateOutputPathInput}
            onImportConfig={importYamlConfig}
            onExperimentNameChange={setExperimentNameInput}
            onDisplayNameChange={setDisplayNameInput}
            onSelectedDataModuleTargetChange={setSelectedDataModuleTarget}
            onSelectedTargetChange={setSelectedCatalogTarget}
            onSelectedLossTargetChange={setSelectedLossTarget}
            onComponentNameChange={setNewComponentName}
            onCreateDraft={createDraftFromForm}
            onSetDataModule={setSelectedDataModule}
            onAddComponent={addSelectedComponent}
            onSetLoss={setSelectedLossNode}
          />
          <RunConsolePanel
            runnableConfigPath={activeRunPage?.runnableConfig?.configPath ?? null}
            canRun={runGuard.ok}
            blockedMessage={runGuard.ok ? null : runGuard.message}
            runMessage={runMessage}
            jobs={runJobs}
            warnings={runWarnings}
            onStartTrain={() => void startRunJobFromPage("train")}
            onStartPredict={() => void startRunJobFromPage("predict")}
            onStopJob={(jobId) => void stopRunJobFromPage(jobId, "graceful")}
            onKillJob={(jobId) => void stopRunJobFromPage(jobId, "force")}
            onRefreshOutputs={(jobId) => void refreshRunJobOutputs(jobId)}
          />
          <RunPolicyPanel
            disabled={!configDraft}
            trainingPolicy={trainingPolicy}
            predictPolicy={predictPolicy}
            onTrainingChange={applyTrainingRunPolicyPatch}
            onPredictChange={applyPredictRunPolicyPatch}
          />
          <PackageList
            graph={graph}
            catalogTemplates={catalog?.templates ?? []}
            collapsedGroupIds={collapsedGroupIds}
            selectedNodeId={selectedNodeId}
            templateName={templateNameInput}
            templateComponents={templateComponentsInput}
            templateDeleteName={templateDeleteName}
            templateState={templateState}
            templateMessage={templateMessage}
            onToggleGroup={toggleGroup}
            onSelectGroup={setSelectedNodeId}
            onTemplateNameChange={setTemplateNameInput}
            onTemplateComponentsChange={setTemplateComponentsInput}
            onTemplateDeleteNameChange={setTemplateDeleteName}
            onSaveTemplate={saveTemplateFromForm}
            onDeleteTemplate={deleteTemplateFromForm}
          />
          <DiagnosticsList diagnostics={diagnostics} />
        </aside>
      </section>
    </main>
  );
}

function StatCard({ label, value, tone }: { label: string; value: number; tone?: "danger" | "warning" }) {
  return (
    <div className="stat-card">
      <span>{label}</span>
      <strong className={tone}>{value}</strong>
    </div>
  );
}

function RunConsolePanel({
  runnableConfigPath,
  canRun,
  blockedMessage,
  runMessage,
  jobs,
  warnings,
  onStartTrain,
  onStartPredict,
  onStopJob,
  onKillJob,
  onRefreshOutputs,
}: {
  runnableConfigPath: string | null;
  canRun: boolean;
  blockedMessage: string | null;
  runMessage: string | null;
  jobs: RunJobSummary[];
  warnings: Array<{ device: string; message: string }>;
  onStartTrain: () => void;
  onStartPredict: () => void;
  onStopJob: (jobId: string) => void;
  onKillJob: (jobId: string) => void;
  onRefreshOutputs: (jobId: string) => void;
}) {
  return (
    <section className="run-console">
      <div className="panel-heading">
        <h2>运行控制台</h2>
        <span>{jobs.length}</span>
      </div>
      <div className="run-config-ref">
        <span>可运行配置</span>
        <strong>{runnableConfigPath ?? "等待导入或编译"}</strong>
      </div>
      <div className="run-actions">
        <button className="pixel-button primary" type="button" disabled={!canRun} onClick={onStartTrain}>
          开始训练
        </button>
        <button className="pixel-button" type="button" disabled={!canRun} onClick={onStartPredict}>
          开始推理
        </button>
      </div>
      {blockedMessage ? <p className="run-message warning">{blockedMessage}</p> : null}
      {runMessage ? <p className="run-message">{runMessage}</p> : null}
      {warnings.map((warning) => (
        <p key={warning.device} className="run-message warning">
          {warning.message}
        </p>
      ))}
      <div className="run-job-list">
        {jobs.length === 0 ? (
          <p className="muted">当前画布还没有运行作业。</p>
        ) : (
          jobs.map((job) => (
            <article key={job.jobId} className={`run-job ${job.status}`}>
              <div>
                <strong>{job.jobType === "train" ? "训练" : "推理"}</strong>
                <span>{job.status}</span>
              </div>
              <small>{job.jobId}</small>
              {job.outputDir ? <small>{job.outputDir}</small> : null}
              <MetricPreview job={job} />
              <div className="run-job-actions">
                <button
                  className="pixel-button ghost"
                  type="button"
                  disabled={!isActiveJob(job.status)}
                  onClick={() => onStopJob(job.jobId)}
                >
                  优雅停止
                </button>
                <button
                  className="pixel-button danger"
                  type="button"
                  disabled={!isActiveJob(job.status)}
                  onClick={() => onKillJob(job.jobId)}
                >
                  强制终止
                </button>
                <button className="pixel-button ghost" type="button" onClick={() => onRefreshOutputs(job.jobId)}>
                  刷新输出
                </button>
              </div>
              <OutputManifestPreview job={job} />
            </article>
          ))
        )}
      </div>
    </section>
  );
}

function OutputManifestPreview({ job }: { job: RunJobSummary }) {
  const manifest = job.outputManifest;
  if (!manifest) {
    return <small>输出清单等待刷新</small>;
  }
  const files = manifest.files;
  const checkpointCount = files.checkpoints?.length ?? 0;
  const predictCount = files.predict?.length ?? 0;
  const logCount = files.logs?.length ?? 0;
  return (
    <div className="run-output-preview">
      <small>config {files.config?.length ?? 0}</small>
      <small>checkpoint {checkpointCount}</small>
      <small>predict {predictCount}</small>
      <small>log {logCount}</small>
    </div>
  );
}

function MetricPreview({ job }: { job: RunJobSummary }) {
  const loss = job.metrics.loss?.at(-1);
  if (!loss) {
    return <small>暂无指标事件</small>;
  }
  return (
    <small>
      loss {loss.value.toFixed(4)}
      {loss.step !== undefined ? ` · step ${loss.step}` : ""}
    </small>
  );
}

function RunPolicyPanel({
  disabled,
  trainingPolicy,
  predictPolicy,
  onTrainingChange,
  onPredictChange,
}: {
  disabled: boolean;
  trainingPolicy: TrainingRunPolicyForm;
  predictPolicy: PredictRunPolicyForm;
  onTrainingChange: (patch: Partial<TrainingRunPolicyForm>) => void;
  onPredictChange: (patch: Partial<PredictRunPolicyForm>) => void;
}) {
  return (
    <section className="run-policy-panel">
      <div className="panel-heading">
        <h2>运行策略</h2>
        <span>{disabled ? "待会话" : "白名单"}</span>
      </div>
      <div className="policy-grid">
        <label>
          <span>训练设备</span>
          <input
            disabled={disabled}
            value={trainingPolicy.devices}
            placeholder="0,1"
            onChange={(event) => onTrainingChange({ devices: event.target.value })}
          />
        </label>
        <label>
          <span>batch size</span>
          <input
            disabled={disabled}
            value={trainingPolicy.batchSize}
            onChange={(event) => onTrainingChange({ batchSize: event.target.value })}
          />
        </label>
        <label>
          <span>最大步数</span>
          <input
            disabled={disabled}
            value={trainingPolicy.maxSteps}
            onChange={(event) => onTrainingChange({ maxSteps: event.target.value })}
          />
        </label>
        <label>
          <span>验证频率</span>
          <input
            disabled={disabled}
            value={trainingPolicy.evaluationSteps}
            onChange={(event) => onTrainingChange({ evaluationSteps: event.target.value })}
          />
        </label>
        <label>
          <span>checkpoint 频率</span>
          <input
            disabled={disabled}
            value={trainingPolicy.checkpointSteps}
            onChange={(event) => onTrainingChange({ checkpointSteps: event.target.value })}
          />
        </label>
        <label>
          <span>恢复 checkpoint</span>
          <input
            disabled={disabled}
            value={trainingPolicy.resumeFromCheckpoint}
            onChange={(event) => onTrainingChange({ resumeFromCheckpoint: event.target.value })}
          />
        </label>
        <label>
          <span>推理输入</span>
          <input
            disabled={disabled}
            value={predictPolicy.input}
            onChange={(event) => onPredictChange({ input: event.target.value })}
          />
        </label>
        <label>
          <span>推理 split</span>
          <input
            disabled={disabled}
            value={predictPolicy.split}
            onChange={(event) => onPredictChange({ split: event.target.value })}
          />
        </label>
        <label>
          <span>推理输出目录</span>
          <input
            disabled={disabled}
            value={predictPolicy.outputDir}
            onChange={(event) => onPredictChange({ outputDir: event.target.value })}
          />
        </label>
        <label>
          <span>推理设备</span>
          <input
            disabled={disabled}
            value={predictPolicy.device}
            onChange={(event) => onPredictChange({ device: event.target.value })}
          />
        </label>
        <label>
          <span>推理 limit</span>
          <input
            disabled={disabled}
            value={predictPolicy.limit}
            onChange={(event) => onPredictChange({ limit: event.target.value })}
          />
        </label>
        <label className="wide">
          <span>predict.exports</span>
          <textarea
            disabled={disabled}
            value={predictPolicy.exports}
            placeholder="pred.mesh=obj"
            onChange={(event) => onPredictChange({ exports: event.target.value })}
          />
        </label>
      </div>
    </section>
  );
}

function DraftComposer({
  catalog,
  catalogError,
  configDraft,
  importConfigPath,
  outputPath,
  importState,
  experimentName,
  displayName,
  selectedDataModuleTarget,
  selectedTarget,
  selectedLossTarget,
  componentName,
  selectedDataModule,
  selectedComponent,
  selectedLoss,
  onImportConfigPathChange,
  onOutputPathChange,
  onImportConfig,
  onExperimentNameChange,
  onDisplayNameChange,
  onSelectedDataModuleTargetChange,
  onSelectedTargetChange,
  onSelectedLossTargetChange,
  onComponentNameChange,
  onCreateDraft,
  onSetDataModule,
  onAddComponent,
  onSetLoss,
}: {
  catalog: ComponentCatalogDocument | null;
  catalogError: string | null;
  configDraft: ConfigDraft | null;
  importConfigPath: string;
  outputPath: string;
  importState: "idle" | "running" | "success" | "error";
  experimentName: string;
  displayName: string;
  selectedDataModuleTarget: string;
  selectedTarget: string;
  selectedLossTarget: string;
  componentName: string;
  selectedDataModule: CatalogDataModule | null;
  selectedComponent: CatalogComponent | null;
  selectedLoss: CatalogLoss | null;
  onImportConfigPathChange: (value: string) => void;
  onOutputPathChange: (value: string) => void;
  onImportConfig: () => void;
  onExperimentNameChange: (value: string) => void;
  onDisplayNameChange: (value: string) => void;
  onSelectedDataModuleTargetChange: (value: string) => void;
  onSelectedTargetChange: (value: string) => void;
  onSelectedLossTargetChange: (value: string) => void;
  onComponentNameChange: (value: string) => void;
  onCreateDraft: () => void;
  onSetDataModule: () => void;
  onAddComponent: () => void;
  onSetLoss: () => void;
}) {
  const draftComponentCount = Array.isArray(configDraft?.components) ? configDraft.components.length : 0;
  const suggestedName = selectedComponent ? suggestedComponentName(selectedComponent) : "";

  return (
    <section className="draft-composer">
      <div className="panel-heading">
        <h2>前端会话</h2>
        <span>{draftComponentCount}</span>
      </div>
      <div className="edit-form">
        <label>
          <span>导入 YAML 路径</span>
          <input value={importConfigPath} onChange={(event) => onImportConfigPathChange(event.target.value)} />
        </label>
        <label>
          <span>导出 YAML 路径</span>
          <input value={outputPath} disabled={!configDraft} onChange={(event) => onOutputPathChange(event.target.value)} />
        </label>
        <button
          className="pixel-button secondary form-button"
          type="button"
          disabled={importState === "running"}
          onClick={() => void onImportConfig()}
        >
          {importState === "running" ? "导入中" : "导入已有 YAML"}
        </button>
      </div>
      <div className="edit-form">
        <label>
          <span>GUI 实验名</span>
          <input value={experimentName} onChange={(event) => onExperimentNameChange(event.target.value)} />
        </label>
        <label>
          <span>显示名</span>
          <input value={displayName} onChange={(event) => onDisplayNameChange(event.target.value)} />
        </label>
        <button className="pixel-button secondary form-button" type="button" onClick={onCreateDraft}>
          新建会话
        </button>
      </div>

      <div className="catalog-picker">
        <label>
          <span>DataModule target</span>
          <select
            value={selectedDataModuleTarget}
            disabled={!catalog?.datamodules.length}
            onChange={(event) => onSelectedDataModuleTargetChange(event.target.value)}
          >
            {(catalog?.datamodules ?? []).map((datamodule) => (
              <option key={datamodule.target} value={datamodule.target}>
                {datamodule.name}
              </option>
            ))}
          </select>
        </label>
        {selectedDataModule ? (
          <div className="catalog-summary">
            <strong>{selectedDataModule.name}</strong>
            <small>{selectedDataModule.target}</small>
            <span>{Object.keys(selectedDataModule.batch_interface.outputs).length} batch 输出</span>
          </div>
        ) : null}
        <button
          className="pixel-button primary form-button"
          type="button"
          disabled={!configDraft || !selectedDataModule}
          onClick={onSetDataModule}
        >
          设置 DataModule
        </button>
      </div>

      <div className="catalog-picker">
        <label>
          <span>组件 target</span>
          <select
            value={selectedTarget}
            disabled={!catalog?.components.length}
            onChange={(event) => onSelectedTargetChange(event.target.value)}
          >
            {(catalog?.components ?? []).map((component) => (
              <option key={component.target} value={component.target}>
                {component.name}
              </option>
            ))}
          </select>
        </label>
        <label>
          <span>组件名</span>
          <input
            value={componentName}
            placeholder={suggestedName}
            disabled={!configDraft}
            onChange={(event) => onComponentNameChange(event.target.value)}
          />
        </label>
        {selectedComponent ? (
          <div className="catalog-summary">
            <strong>{selectedComponent.name}</strong>
            <small>{selectedComponent.target}</small>
            <span>
              {Object.keys(selectedComponent.interface.inputs).length} 输入 /{" "}
              {Object.keys(selectedComponent.interface.outputs).length} 输出
            </span>
          </div>
        ) : null}
        <button
          className="pixel-button primary form-button"
          type="button"
          disabled={!configDraft || !selectedComponent}
          onClick={onAddComponent}
        >
          添加组件
        </button>
        {catalogError ? <p className="muted">{catalogError}</p> : null}
      </div>

      <div className="catalog-picker">
        <label>
          <span>Loss target</span>
          <select
            value={selectedLossTarget}
            disabled={!catalog?.losses.length}
            onChange={(event) => onSelectedLossTargetChange(event.target.value)}
          >
            {(catalog?.losses ?? []).map((loss) => (
              <option key={loss.target} value={loss.target}>
                {loss.name}
              </option>
            ))}
          </select>
        </label>
        {selectedLoss ? (
          <div className="catalog-summary">
            <strong>{selectedLoss.name}</strong>
            <small>{selectedLoss.target}</small>
            <span>{Object.keys(selectedLoss.loss_interface.inputs).length} loss 输入</span>
          </div>
        ) : null}
        <button
          className="pixel-button primary form-button"
          type="button"
          disabled={!configDraft || !selectedLoss}
          onClick={onSetLoss}
        >
          设置 Loss
        </button>
      </div>
    </section>
  );
}

function ComponentNode({ data }: NodeProps<ComponentFlowNode>) {
  const isSpecialNode = data.nodeId === "datamodule" || data.nodeId === "task.loss";
  const canEditPaths = data.canEditDraft && data.nodeId !== "datamodule";
  return (
    <div className={`component-node ${data.status} ${data.selected ? "selected" : ""}`}>
      <div className="node-status-row">
        <span className="status-left">
          <span className={`status-dot ${data.status}`} />
          <span>{statusLabel(data.status)}</span>
        </span>
        {!isSpecialNode ? <TrainingBadge frozen={data.frozen} /> : null}
      </div>
      <div className="node-title">{data.label}</div>
      <div className="node-target">{data.target}</div>
      <div className="node-meta">
        <span>{data.inputCount} IN</span>
        <span>{data.outputCount} OUT</span>
        {data.group ? <span>PKG {data.group}</span> : null}
        {!isSpecialNode && data.initCheckpoint ? <span>CKPT</span> : null}
      </div>
      <NodePortSummary inputs={data.inputs} outputs={data.outputs} />
      {data.structure?.sections.length ? (
        <div className="node-structure">
          {data.structure.sections.slice(0, 3).map((section) => (
            <span key={`${section.name}:${section.role}`}>
              {section.name}
              {section.params.length > 0 ? ` · ${section.params.length} 参数` : ""}
            </span>
          ))}
          {data.structure.sections.length > 3 ? <small>+{data.structure.sections.length - 3}</small> : null}
        </div>
      ) : null}
      {data.selected ? (
        <div className="node-detail nodrag" onClick={(event) => event.stopPropagation()}>
          <div className="edit-form compact">
            <label>
              <span>{isSpecialNode ? "节点 ID" : "组件名"}</span>
              <input
                value={data.label}
                disabled={!data.canEditDraft || isSpecialNode}
                onChange={(event) => data.onUpdateNode?.(data.nodeId, { name: event.target.value })}
              />
            </label>
            <label>
              <span>target</span>
              <input
                value={data.target}
                disabled={!data.canEditDraft}
                onChange={(event) => data.onUpdateNode?.(data.nodeId, { target: event.target.value })}
              />
            </label>
            <label className="switch-row">
              <span>启用</span>
              <input
                type="checkbox"
                checked={data.enabled}
                disabled={!data.canEditDraft || isSpecialNode}
                onChange={(event) => data.onUpdateNode?.(data.nodeId, { enabled: event.target.checked })}
              />
            </label>
          </div>
          <ComponentTrainingBlock
            componentId={data.nodeId}
            frozen={data.frozen}
            initCheckpoint={data.initCheckpoint}
            strictLoad={data.strictLoad}
            hidden={isSpecialNode}
            disabled={!data.canEditDraft}
            onUpdateTraining={(componentId, patch) => data.onUpdateTraining?.(componentId, patch)}
          />
          <button
            className="pixel-button danger form-button"
            type="button"
            disabled={!data.canEditDraft}
            onClick={() => data.onDeleteComponent?.(data.nodeId)}
          >
            {isSpecialNode ? "移除节点" : "删除组件"}
          </button>
          <FlatParamsBlock
            componentId={data.nodeId}
            params={data.params}
            hiddenParams={structureParamNames(data.structure)}
            disabled={!data.canEditDraft}
            onUpdateParam={(componentId, paramName, value) => data.onUpdateParam?.(componentId, paramName, value)}
          />
          <StructureBlock
            componentId={data.nodeId}
            params={data.params}
            structure={data.structure}
            disabled={!data.canEditDraft}
            onUpdateParam={(componentId, paramName, value) => data.onUpdateParam?.(componentId, paramName, value)}
          />
          <PortsBlock
            title="输入"
            componentId={data.nodeId}
            direction="inputs"
            ports={data.inputs}
            disabled={!canEditPaths}
            onUpdatePortPath={(patch) => data.onUpdatePortPath?.(patch)}
          />
          <PortsBlock
            title="输出"
            componentId={data.nodeId}
            direction="outputs"
            ports={data.outputs}
            disabled={!canEditPaths}
            onUpdatePortPath={(patch) => data.onUpdatePortPath?.(patch)}
          />
          <InlineDiagnosticsList diagnostics={data.diagnostics} />
        </div>
      ) : null}
    </div>
  );
}

function TrainingBadge({ frozen }: { frozen: boolean }) {
  return (
    <span className={`training-badge ${frozen ? "frozen" : "trainable"}`} title={frozen ? "冻结参数" : "参与训练"}>
      <span aria-hidden="true">{frozen ? "❄" : "🔥"}</span>
      {frozen ? "冻结" : "可训练"}
    </span>
  );
}

function ComponentTrainingBlock({
  componentId,
  frozen,
  initCheckpoint,
  strictLoad,
  hidden,
  disabled,
  onUpdateTraining,
}: {
  componentId: string;
  frozen: boolean;
  initCheckpoint: string | null;
  strictLoad: boolean;
  hidden: boolean;
  disabled: boolean;
  onUpdateTraining: (
    componentId: string,
    patch: { frozen?: boolean; initCheckpoint?: string | null; strictLoad?: boolean },
  ) => void;
}) {
  if (hidden) {
    return null;
  }

  return (
    <div className="training-block">
      <h3>训练状态</h3>
      <label className="switch-row">
        <span>{frozen ? "❄ 冻结参数" : "🔥 参与训练"}</span>
        <input
          type="checkbox"
          checked={!frozen}
          disabled={disabled}
          onChange={(event) => onUpdateTraining(componentId, { frozen: !event.target.checked })}
        />
      </label>
      <label className="path-editor">
        <span>初始化 ckpt</span>
        <input
          value={initCheckpoint ?? ""}
          placeholder="${paths.result_root}/.../step.ckpt"
          disabled={disabled}
          onChange={(event) => onUpdateTraining(componentId, { initCheckpoint: event.target.value })}
        />
      </label>
      <label className="switch-row">
        <span>严格加载</span>
        <input
          type="checkbox"
          checked={strictLoad}
          disabled={disabled || !initCheckpoint}
          onChange={(event) => onUpdateTraining(componentId, { strictLoad: event.target.checked })}
        />
      </label>
    </div>
  );
}

function NodePortSummary({ inputs, outputs }: { inputs: GraphPort[]; outputs: GraphPort[] }) {
  return (
    <div className="node-port-summary">
      <div className="node-port-column inputs">
        {inputs.map((port) => (
          <div key={`in:${port.name}`} className="node-port-row input">
            <Handle className="pixel-handle port-handle" id={`in:${port.name}`} type="target" position={Position.Left} />
            <span>{port.name}</span>
            <small>{port.path ?? "未连接"}</small>
          </div>
        ))}
      </div>
      <div className="node-port-column outputs">
        {outputs.map((port) => (
          <div key={`out:${port.name}`} className="node-port-row output">
            <span>{port.name}</span>
            <small>{port.path ?? "未映射"}</small>
            <Handle className="pixel-handle port-handle" id={`out:${port.name}`} type="source" position={Position.Right} />
          </div>
        ))}
      </div>
    </div>
  );
}

function InlineDiagnosticsList({ diagnostics }: { diagnostics: GraphDiagnostic[] }) {
  if (diagnostics.length === 0) {
    return null;
  }

  return (
    <div className="inline-diagnostics">
      <h3>节点诊断</h3>
      {diagnostics.map((diagnostic) => (
        <article key={diagnostic.id} className={`diagnostic ${diagnostic.severity}`}>
          <div className="diagnostic-head">
            <strong>{diagnostic.code}</strong>
            <span>{diagnostic.severity.toUpperCase()}</span>
          </div>
          <p>{diagnostic.message}</p>
        </article>
      ))}
    </div>
  );
}

function ExternalInputNode({ data }: NodeProps<ExternalInputFlowNode>) {
  return (
    <div className="external-node">
      <div className="node-status-row">
        <span className="status-dot external" />
        <span>BATCH</span>
      </div>
      <div className="node-title">{data.label}</div>
      <div className="node-target">外部输入</div>
      <Handle className="pixel-handle" type="source" position={Position.Right} />
    </div>
  );
}

function PackageGroupNode({ data }: NodeProps<PackageGroupFlowNode>) {
  return (
    <div className="package-group-node">
      <Handle className="pixel-handle group-handle" type="target" position={Position.Left} />
      <div className="package-title">
        <span>组件包 {data.label}</span>
        <button
          className="group-toggle"
          type="button"
          onClick={(event) => {
            event.stopPropagation();
            data.onToggle?.(data.id);
          }}
        >
          {data.collapsed ? "展开" : "折叠"}
        </button>
      </div>
      <div className="package-template">模板 {data.template}</div>
      <div className="package-count">{data.count} 个部件</div>
      <div className="package-members">
        {data.members.slice(0, data.collapsed ? 5 : 3).map((member) => (
          <span key={member.id} className={member.status}>
            {member.label}
          </span>
        ))}
        {data.members.length > (data.collapsed ? 5 : 3) ? <small>+{data.members.length - (data.collapsed ? 5 : 3)}</small> : null}
      </div>
      <Handle className="pixel-handle group-handle" type="source" position={Position.Right} />
    </div>
  );
}

function PackageList({
  graph,
  catalogTemplates,
  collapsedGroupIds,
  selectedNodeId,
  templateName,
  templateComponents,
  templateDeleteName,
  templateState,
  templateMessage,
  onToggleGroup,
  onSelectGroup,
  onTemplateNameChange,
  onTemplateComponentsChange,
  onTemplateDeleteNameChange,
  onSaveTemplate,
  onDeleteTemplate,
}: {
  graph: GraphDocument | null;
  catalogTemplates: CatalogTemplate[];
  collapsedGroupIds: ReadonlySet<string>;
  selectedNodeId: string | null;
  templateName: string;
  templateComponents: string;
  templateDeleteName: string;
  templateState: "idle" | "running" | "success" | "error";
  templateMessage: string | null;
  onToggleGroup: (groupId: string) => void;
  onSelectGroup: (groupId: string) => void;
  onTemplateNameChange: (value: string) => void;
  onTemplateComponentsChange: (value: string) => void;
  onTemplateDeleteNameChange: (value: string) => void;
  onSaveTemplate: () => void;
  onDeleteTemplate: () => void;
}) {
  const groups = graph?.groups ?? [];
  const componentNames = graph?.nodes
    .filter((node) => node.id !== "datamodule" && node.id !== "task.loss")
    .map((node) => node.id) ?? [];

  return (
    <section className="packages">
      <div className="panel-heading">
        <h2>组件包</h2>
        <span>{groups.length}</span>
      </div>
      {groups.length === 0 ? (
        <p className="muted">当前图没有使用组件组合模板。</p>
      ) : (
        <div className="package-list">
          {groups.map((group) => (
            <article
              key={group.id}
              className={`package-item ${selectedNodeId === group.id ? "selected" : ""}`}
              onClick={() => onSelectGroup(group.id)}
            >
              <div>
                <strong>{group.prefix}</strong>
                <span>{group.template}</span>
                <small>{group.node_ids.length} 个部件</small>
              </div>
              <button
                className="package-toggle"
                type="button"
                onClick={(event) => {
                  event.stopPropagation();
                  onToggleGroup(group.id);
                }}
              >
                {collapsedGroupIds.has(group.id) ? "展开" : "折叠"}
              </button>
            </article>
          ))}
        </div>
      )}
      <div className="template-manager">
        <h3>创建组件包</h3>
        <label>
          <span>模板名</span>
          <input value={templateName} onChange={(event) => onTemplateNameChange(event.target.value)} />
        </label>
        <label>
          <span>组件名列表</span>
          <textarea
            value={templateComponents}
            placeholder={componentNames.join(", ")}
            onChange={(event) => onTemplateComponentsChange(event.target.value)}
          />
        </label>
        <button
          className="pixel-button primary form-button"
          type="button"
          disabled={!graph || templateState === "running"}
          onClick={onSaveTemplate}
        >
          {templateState === "running" ? "处理中" : "保存组件包"}
        </button>
      </div>
      <div className="template-manager">
        <h3>删除组件包</h3>
        <label>
          <span>已保存模板</span>
          <select
            value={templateDeleteName}
            disabled={catalogTemplates.length === 0 || templateState === "running"}
            onChange={(event) => onTemplateDeleteNameChange(event.target.value)}
          >
            {catalogTemplates.length === 0 ? <option value="">无模板</option> : null}
            {catalogTemplates.map((template) => (
              <option key={template.name} value={template.name}>
                {template.name}
              </option>
            ))}
          </select>
        </label>
        <button
          className="pixel-button danger form-button"
          type="button"
          disabled={!templateDeleteName || templateState === "running"}
          onClick={onDeleteTemplate}
        >
          永久删除
        </button>
      </div>
      {templateMessage ? <p className={`template-message ${templateState}`}>{templateMessage}</p> : null}
    </section>
  );
}

function PortInspector({
  graph,
  selectedNodeId,
  canEditDraft,
  onUpdateNode,
  onUpdatePortPath,
  onUpdateParam,
  onDeleteComponent,
}: {
  graph: GraphDocument | null;
  selectedNodeId: string | null;
  canEditDraft: boolean;
  onUpdateNode: (componentId: string, patch: NodePatch) => void;
  onUpdatePortPath: (patch: PortPathPatch) => void;
  onUpdateParam: (componentId: string, paramName: string, value: unknown) => void;
  onDeleteComponent: (componentId: string) => void;
}) {
  if (!graph) {
    return (
      <section className="inspector">
        <div className="panel-heading">
          <h2>端口详情</h2>
          <span>--</span>
        </div>
        <p className="muted">新建会话或导入 YAML 后可查看组件输入输出。</p>
      </section>
    );
  }

  if (!selectedNodeId) {
    return (
      <section className="inspector">
        <div className="panel-heading">
          <h2>端口详情</h2>
          <span>SELECT</span>
        </div>
        <p className="muted">点击画布中的组件、组件包或外部输入节点。</p>
      </section>
    );
  }

  const component = graph.nodes.find((node) => node.id === selectedNodeId);
  if (component) {
    const isSpecialNode = component.id === "datamodule" || component.id === "task.loss";
    return (
      <section className="inspector">
        <div className="panel-heading">
          <h2>节点编辑</h2>
          <span>NODE</span>
        </div>
        <div className="inspector-target">
          <strong>{component.name}</strong>
          <small>{component.target}</small>
        </div>
        <div className="edit-form">
          <label>
            <span>{isSpecialNode ? "节点 ID" : "显示名称"}</span>
            <input
              value={component.name}
              disabled={!canEditDraft || isSpecialNode}
              onChange={(event) => onUpdateNode(component.id, { name: event.target.value })}
            />
          </label>
          <label>
            <span>组件 target</span>
            <input
              value={component.target}
              disabled={!canEditDraft}
              onChange={(event) => onUpdateNode(component.id, { target: event.target.value })}
            />
          </label>
          <label className="switch-row">
            <span>启用组件</span>
            <input
              type="checkbox"
              checked={component.enabled}
              disabled={!canEditDraft || isSpecialNode}
              onChange={(event) => onUpdateNode(component.id, { enabled: event.target.checked })}
            />
          </label>
        </div>
        <p className="edit-note">
          前端只编辑当前会话；点击编译后由 Python 生成导出 YAML。
        </p>
        <button
          className="pixel-button danger form-button"
          type="button"
          disabled={!canEditDraft}
          onClick={() => onDeleteComponent(component.id)}
        >
          {isSpecialNode ? "移除节点" : "删除组件"}
        </button>
        <FlatParamsBlock
          componentId={component.id}
          params={component.params ?? {}}
          hiddenParams={structureParamNames(component.structure ?? null)}
          disabled={!canEditDraft}
          onUpdateParam={onUpdateParam}
        />
        <StructureBlock
          componentId={component.id}
          params={component.params ?? {}}
          structure={component.structure ?? null}
          disabled={!canEditDraft}
          onUpdateParam={onUpdateParam}
        />
        <PortsBlock
          title="输入"
          componentId={component.id}
          direction="inputs"
          ports={component.inputs}
          disabled={!canEditDraft}
          onUpdatePortPath={onUpdatePortPath}
        />
        <PortsBlock
          title="输出"
          componentId={component.id}
          direction="outputs"
          ports={component.outputs}
          disabled={!canEditDraft}
          onUpdatePortPath={onUpdatePortPath}
        />
      </section>
    );
  }

  const group = graph.groups.find((candidate) => candidate.id === selectedNodeId);
  if (group) {
    return (
      <section className="inspector">
        <div className="panel-heading">
          <h2>端口详情</h2>
          <span>PKG</span>
        </div>
        <div className="inspector-target">
          <strong>{group.prefix}</strong>
          <small>模板 {group.template}</small>
        </div>
        <div className="member-list">
          {group.node_ids.map((nodeId) => (
            <span key={nodeId}>{nodeId}</span>
          ))}
        </div>
      </section>
    );
  }

  if (selectedNodeId.startsWith("input:")) {
    return (
      <section className="inspector">
        <div className="panel-heading">
          <h2>端口详情</h2>
          <span>BATCH</span>
        </div>
        <div className="inspector-target">
          <strong>{selectedNodeId.slice("input:".length)}</strong>
          <small>未解析为 DataModule 输出节点的外部路径；最终仍由 Python 静态检查决定是否有效。</small>
        </div>
      </section>
    );
  }

  return (
    <section className="inspector">
      <div className="panel-heading">
        <h2>端口详情</h2>
        <span>MISS</span>
      </div>
      <p className="muted">当前选择不在前端会话预览中。</p>
    </section>
  );
}

function StructureBlock({
  componentId,
  params,
  structure,
  disabled,
  onUpdateParam,
}: {
  componentId: string;
  params: Record<string, unknown>;
  structure: ComponentStructure | null;
  disabled: boolean;
  onUpdateParam: (componentId: string, paramName: string, value: unknown) => void;
}) {
  if (!structure?.sections.length) {
    return null;
  }

  return (
    <div className="structure-block">
      <h3>内部结构</h3>
      <div className="structure-section-list">
        {structure.sections.map((section) => (
          <article key={`${section.name}:${section.role}`} className="structure-section">
            <div>
              <strong>{section.name}</strong>
              <span>{section.role}</span>
            </div>
            {section.description ? <p>{section.description}</p> : null}
            {section.params.length > 0 ? (
              <div className="structure-params">
                {section.params.map((param) => (
                  <label key={param} className="param-editor">
                    <span>{param}</span>
                    <ParamInput
                      value={params[param]}
                      disabled={disabled}
                      onChange={(value) => onUpdateParam(componentId, param, value)}
                    />
                  </label>
                ))}
              </div>
            ) : null}
          </article>
        ))}
      </div>
    </div>
  );
}

function FlatParamsBlock({
  componentId,
  params,
  hiddenParams,
  disabled,
  onUpdateParam,
}: {
  componentId: string;
  params: Record<string, unknown>;
  hiddenParams: ReadonlySet<string>;
  disabled: boolean;
  onUpdateParam: (componentId: string, paramName: string, value: unknown) => void;
}) {
  const entries = flattenParamEntries(params).filter(
    (entry) => !hiddenParams.has(entry.path) && !hiddenParams.has(entry.path.split(".", 1)[0]),
  );
  if (entries.length === 0) {
    return null;
  }

  return (
    <div className="structure-block">
      <h3>参数</h3>
      <div className="structure-params loose">
        {entries.map((entry) => (
          <label key={entry.path} className="param-editor">
            <span>{entry.path}</span>
            <ParamInput
              value={entry.value}
              disabled={disabled}
              onChange={(nextValue) => onUpdateParam(componentId, entry.path, nextValue)}
            />
          </label>
        ))}
      </div>
    </div>
  );
}

function flattenParamEntries(params: Record<string, unknown>, prefix = ""): Array<{ path: string; value: unknown }> {
  const entries: Array<{ path: string; value: unknown }> = [];
  for (const [name, value] of Object.entries(params)) {
    const path = prefix ? `${prefix}.${name}` : name;
    if (isPlainParamRecord(value) && Object.keys(value).length > 0) {
      entries.push(...flattenParamEntries(value, path));
      continue;
    }
    entries.push({ path, value });
  }
  return entries;
}

function isPlainParamRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function structureParamNames(structure: ComponentStructure | null): ReadonlySet<string> {
  return new Set(structure?.sections.flatMap((section) => section.params) ?? []);
}

function ParamInput({ value, disabled, onChange }: { value: unknown; disabled: boolean; onChange: (value: unknown) => void }) {
  if (typeof value === "boolean") {
    return <input type="checkbox" checked={value} disabled={disabled} onChange={(event) => onChange(event.target.checked)} />;
  }

  if (typeof value === "number") {
    return (
      <input
        type="number"
        value={String(value)}
        disabled={disabled}
        onChange={(event) => onChange(Number(event.target.value))}
      />
    );
  }

  return (
    <input
      value={formatParamValue(value)}
      disabled={disabled}
      onChange={(event) => onChange(event.target.value)}
    />
  );
}

function PortsBlock({
  title,
  componentId,
  direction,
  ports,
  disabled,
  onUpdatePortPath,
}: {
  title: string;
  componentId: string;
  direction: "inputs" | "outputs";
  ports: GraphPort[];
  disabled: boolean;
  onUpdatePortPath: (patch: PortPathPatch) => void;
}) {
  return (
    <div className="ports-block">
      <h3>{title}</h3>
      {ports.length === 0 ? (
        <p className="muted">无端口。</p>
      ) : (
        <div className="port-list">
          {ports.map((port) => (
            <article key={`${title}:${port.name}`} className="port-item">
              <div className="port-head">
                <strong>{port.name}</strong>
                <span>{port.required ? "required" : "optional"}</span>
              </div>
              <label className="path-editor">
                <span>path</span>
                <input
                  value={port.path ?? ""}
                  placeholder="未映射路径"
                  disabled={disabled}
                  onChange={(event) =>
                    onUpdatePortPath({
                      componentId,
                      direction,
                      portName: port.name,
                      path: event.target.value,
                    })
                  }
                />
              </label>
              <div className="spec-grid">
                <span>role</span>
                <strong>{port.spec.role}</strong>
                <span>shape</span>
                <strong>{formatShape(port.spec.shape)}</strong>
                <span>dtype</span>
                <strong>{port.spec.dtype}</strong>
              </div>
            </article>
          ))}
        </div>
      )}
    </div>
  );
}

function DiagnosticsList({ diagnostics }: { diagnostics: GraphDiagnostic[] }) {
  if (diagnostics.length === 0) {
    return (
      <section className="diagnostics">
        <div className="panel-heading">
          <h2>诊断</h2>
          <span>OK</span>
        </div>
        <p className="muted">没有静态诊断。</p>
      </section>
    );
  }

  return (
    <section className="diagnostics">
      <div className="panel-heading">
        <h2>诊断</h2>
        <span>{diagnostics.length}</span>
      </div>
      <div className="diagnostic-list">
        {diagnostics.map((diagnostic) => (
          <article key={diagnostic.id} className={`diagnostic ${diagnostic.severity}`}>
            <div className="diagnostic-head">
              <strong>{diagnostic.code}</strong>
              <span>{diagnostic.severity.toUpperCase()}</span>
            </div>
            <p>{diagnostic.message}</p>
            <small>
              {diagnostic.component ?? "graph"}
              {diagnostic.port ? ` / ${diagnostic.port}` : ""}
              {diagnostic.path ? ` / ${diagnostic.path}` : ""}
            </small>
          </article>
        ))}
      </div>
    </section>
  );
}

function outputPathForConnection(graph: GraphDocument, connection: Connection): string | null {
  if (!connection.source) {
    return null;
  }
  if (connection.source.startsWith("input:")) {
    return connection.source.slice("input:".length);
  }
  const sourcePort = portNameFromHandle(connection.sourceHandle, "out");
  const sourceNode = graph.nodes.find((node) => node.id === connection.source);
  if (!sourceNode || !sourcePort) {
    return null;
  }
  return sourceNode.outputs.find((port) => port.name === sourcePort)?.path ?? null;
}

function portNameFromHandle(handleId: string | null | undefined, direction: "in" | "out"): string | null {
  const prefix = `${direction}:`;
  if (!handleId?.startsWith(prefix)) {
    return null;
  }
  return handleId.slice(prefix.length);
}

function formatShape(shape: Array<string | number>): string {
  return shape.map(String).join(" x ");
}

function formatParamValue(value: unknown): string {
  if (value === undefined || value === null) {
    return "";
  }
  if (typeof value === "string") {
    return value;
  }
  if (typeof value === "number" || typeof value === "boolean") {
    return String(value);
  }
  return JSON.stringify(value);
}

function suggestedComponentName(component: CatalogComponent): string {
  return component.name
    .replace(/([a-z0-9])([A-Z])/g, "$1_$2")
    .replace(/([A-Z]+)([A-Z][a-z])/g, "$1_$2")
    .replace(/[^A-Za-z0-9_.-]+/g, "_")
    .toLowerCase();
}

function defaultOutputPathForDraft(draft: ConfigDraft): string {
  const experimentName = experimentNameOfDraft(draft) || "visual_occ";
  return `configs/${experimentName}.yaml`;
}

function parseComponentNameList(value: string): string[] {
  return value
    .split(/[\s,]+/)
    .map((name) => name.trim())
    .filter((name) => name.length > 0);
}

function statusLabel(status: string): string {
  if (status === "error") {
    return "ERROR";
  }
  if (status === "warning") {
    return "WARN";
  }
  if (status === "unknown") {
    return "UNKNOWN";
  }
  return "OK";
}
