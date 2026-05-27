import { MarkerType, type Edge, type Node } from "@xyflow/react";
import type { ComponentStructure, EdgeStatus, GraphDiagnostic, GraphDocument, GraphGroup, GraphPort } from "./graphContract";

export interface ComponentNodeData extends Record<string, unknown> {
  label: string;
  target: string;
  nodeId: string;
  enabled: boolean;
  frozen: boolean;
  initCheckpoint: string | null;
  strictLoad: boolean;
  group: string | null;
  status: EdgeStatus;
  inputCount: number;
  outputCount: number;
  params: Record<string, unknown>;
  structure: ComponentStructure | null;
  inputs: GraphPort[];
  outputs: GraphPort[];
  diagnostics: GraphDiagnostic[];
  selected: boolean;
  canEditDraft: boolean;
  onUpdateNode?: (componentId: string, patch: { name?: string; target?: string; enabled?: boolean }) => void;
  onUpdateTraining?: (
    componentId: string,
    patch: { frozen?: boolean; initCheckpoint?: string | null; strictLoad?: boolean },
  ) => void;
  onUpdatePortPath?: (patch: {
    componentId: string;
    direction: "inputs" | "outputs";
    portName: string;
    path: string | null;
  }) => void;
  onUpdateParam?: (componentId: string, paramName: string, value: unknown) => void;
  onDeleteComponent?: (componentId: string) => void;
}

export interface ExternalInputNodeData extends Record<string, unknown> {
  label: string;
  path: string;
}

export interface PackageGroupNodeData extends Record<string, unknown> {
  id: string;
  label: string;
  template: string;
  count: number;
  members: Array<{
    id: string;
    label: string;
    status: EdgeStatus;
  }>;
  collapsed: boolean;
  onToggle?: (groupId: string) => void;
}

export interface GraphEdgeData extends Record<string, unknown> {
  status: EdgeStatus;
  path: string;
  color: string;
  diagnosticIds: string[];
}

export interface ReactFlowGraph {
  nodes: Array<Node<ComponentNodeData | ExternalInputNodeData | PackageGroupNodeData>>;
  edges: Array<Edge<GraphEdgeData>>;
}

export interface GraphAdapterOptions {
  collapsedGroupIds?: ReadonlySet<string>;
  onToggleGroup?: (groupId: string) => void;
  nodePositions?: Readonly<Record<string, { x: number; y: number }>>;
  selectedNodeId?: string | null;
  selectedEdgeId?: string | null;
  canEditDraft?: boolean;
  onUpdateNode?: ComponentNodeData["onUpdateNode"];
  onUpdateTraining?: ComponentNodeData["onUpdateTraining"];
  onUpdatePortPath?: ComponentNodeData["onUpdatePortPath"];
  onUpdateParam?: ComponentNodeData["onUpdateParam"];
  onDeleteComponent?: ComponentNodeData["onDeleteComponent"];
}

const EXTERNAL_X = 0;
const COMPONENT_X = 360;
const LOSS_X = 760;
const GROUP_WIDTH = 480;
const GROUP_NODE_GAP = 148;
const GROUP_HEADER = 78;
const GROUP_MARGIN_BOTTOM = 56;
const COLLAPSED_GROUP_HEIGHT = 132;

export function toReactFlowGraph(graph: GraphDocument, options: GraphAdapterOptions = {}): ReactFlowGraph {
  const outputEndpointByPath = buildOutputEndpointMap(graph);
  const externalInputPaths = unique(
    graph.edges
      .filter((edge) => edge.source.component === null)
      .map((edge) => edge.source.path)
      .filter((path) => !outputEndpointByPath.has(path)),
  );
  const collapsedGroupIds = options.collapsedGroupIds ?? new Set<string>();
  const nodeGroupById = buildNodeGroupMap(graph.groups);

  const externalNodes: Array<Node<ExternalInputNodeData>> = externalInputPaths.map((path, index) => ({
    id: externalInputNodeId(path),
    type: "externalInput",
    position: positionFor(options, externalInputNodeId(path), { x: EXTERNAL_X, y: index * 142 }),
    data: { label: path, path },
  }));

  const groupLayouts = buildGroupLayouts(graph.groups, collapsedGroupIds);

  const groupNodes: Array<Node<PackageGroupNodeData>> = graph.groups.map((group) => {
    const collapsed = collapsedGroupIds.has(group.id);
    const layout = groupLayouts.get(group.id) ?? {
      y: 0,
      height: collapsed ? COLLAPSED_GROUP_HEIGHT : GROUP_HEADER + GROUP_NODE_GAP + 28,
      nodeIndexById: new Map<string, number>(),
    };

    return {
      id: group.id,
      type: "packageGroup",
      position: positionFor(options, group.id, { x: COMPONENT_X - 32, y: layout.y }),
      data: {
        id: group.id,
        label: group.prefix,
        template: group.template,
        count: group.node_ids.length,
        members: group.node_ids.map((nodeId) => {
          const node = graph.nodes.find((candidate) => candidate.id === nodeId);
          return {
            id: nodeId,
            label: node?.name ?? nodeId,
            status: componentStatus(graph, nodeId),
          };
        }),
        collapsed,
        onToggle: options.onToggleGroup,
      },
      style: {
        width: GROUP_WIDTH,
        height: layout.height,
      },
      selectable: true,
      draggable: true,
      zIndex: 0,
    };
  });

  let ungroupedIndex = 0;
  let lossIndex = 0;
  const groupStackHeight = [...groupLayouts.values()].reduce(
    (height, layout) => Math.max(height, layout.y + layout.height + GROUP_MARGIN_BOTTOM),
    0,
  );

  const componentNodes: Array<Node<ComponentNodeData>> = graph.nodes.map<Node<ComponentNodeData> | null>((node) => {
    const group = findNodeGroup(graph.groups, node.id);
    const groupLayout = group ? groupLayouts.get(group.id) : null;
    const nodeData: ComponentNodeData = {
      nodeId: node.id,
      label: node.name,
      target: node.target,
      enabled: node.enabled,
      frozen: Boolean(node.training?.frozen),
      initCheckpoint: node.training?.init_checkpoint ?? null,
      strictLoad: node.training?.strict_load ?? true,
      group: node.template?.prefix ?? null,
      status: componentStatus(graph, node.id),
      inputCount: node.inputs.length,
      outputCount: node.outputs.length,
      params: node.params ?? {},
      structure: node.structure ?? null,
      inputs: node.inputs,
      outputs: node.outputs,
      diagnostics: graph.diagnostics.filter((diagnostic) => diagnostic.component === node.id),
      selected: options.selectedNodeId === node.id,
      canEditDraft: Boolean(options.canEditDraft),
      onUpdateNode: options.onUpdateNode,
      onUpdateTraining: options.onUpdateTraining,
      onUpdatePortPath: options.onUpdatePortPath,
      onUpdateParam: options.onUpdateParam,
      onDeleteComponent: options.onDeleteComponent,
    };

    if (group && groupLayout) {
      if (collapsedGroupIds.has(group.id)) {
        return null;
      }
      const memberIndex = groupLayout.nodeIndexById.get(node.id) ?? 0;

      return {
        id: node.id,
        type: "component",
        parentId: group.id,
        extent: "parent" as const,
        position: positionFor(options, node.id, { x: 24, y: GROUP_HEADER + memberIndex * GROUP_NODE_GAP }),
        data: nodeData,
        zIndex: 1,
      };
    }

    const position =
      node.id === "datamodule"
        ? { x: EXTERNAL_X, y: groupStackHeight }
        : node.id === "task.loss"
          ? { x: LOSS_X, y: groupStackHeight + lossIndex++ * 160 }
          : { x: COMPONENT_X, y: groupStackHeight + ungroupedIndex++ * 160 };

    return {
      id: node.id,
      type: "component",
      position: positionFor(options, node.id, position),
      data: nodeData,
    };
  }).filter(isDefined);

  const edges = buildEdges(graph, collapsedGroupIds, nodeGroupById, options);

  return {
    nodes: [...externalNodes, ...groupNodes, ...componentNodes],
    edges,
  };
}

function buildEdges(
  graph: GraphDocument,
  collapsedGroupIds: ReadonlySet<string>,
  nodeGroupById: ReadonlyMap<string, string>,
  options: GraphAdapterOptions,
): Array<Edge<GraphEdgeData>> {
  const edges: Array<Edge<GraphEdgeData>> = [];
  const outputEndpointByPath = buildOutputEndpointMap(graph);
  const aggregatedEdges = new Map<
    string,
    {
      source: string;
      target: string;
      status: EdgeStatus;
      paths: Set<string>;
      diagnosticIds: Set<string>;
    }
  >();

  for (const edge of graph.edges) {
    const sourceEndpoint = resolveSourceEndpoint(edge, outputEndpointByPath);
    const originalSource = sourceEndpoint.nodeId;
    const originalTarget = edge.target.component ?? edge.target.path;
    const source = resolveEndpoint(originalSource, collapsedGroupIds, nodeGroupById);
    const target = resolveEndpoint(originalTarget, collapsedGroupIds, nodeGroupById);
    if (source === target) {
      continue;
    }

    const isAggregated = source !== originalSource || target !== originalTarget;
    if (!isAggregated) {
      edges.push(
        makeEdge({
          id: edge.id,
          source,
          target,
          sourcePort: sourceEndpoint.port,
          targetPort: edge.target.port,
          status: edge.status,
          path: edge.target.path,
          diagnosticIds: edge.diagnostic_ids,
          selected: options.selectedEdgeId === edge.id,
          editable: Boolean(options.canEditDraft),
        }),
      );
      continue;
    }

    const key = `${source}->${target}`;
    const existing = aggregatedEdges.get(key);
    if (existing) {
      existing.status = worseStatus(existing.status, edge.status);
      existing.paths.add(edge.target.path);
      edge.diagnostic_ids.forEach((diagnosticId) => existing.diagnosticIds.add(diagnosticId));
      continue;
    }

    aggregatedEdges.set(key, {
      source,
      target,
      status: edge.status,
      paths: new Set([edge.target.path]),
      diagnosticIds: new Set(edge.diagnostic_ids),
    });
  }

  for (const [key, edge] of aggregatedEdges.entries()) {
    const paths = [...edge.paths];
    const id = `group-edge:${key}`;
    edges.push(
      makeEdge({
        id,
        source: edge.source,
        target: edge.target,
        sourcePort: null,
        targetPort: null,
        status: edge.status,
        path: paths.length === 1 ? paths[0] : `${paths.length} 条折叠连线`,
        diagnosticIds: [...edge.diagnosticIds],
        selected: options.selectedEdgeId === id,
        editable: false,
      }),
    );
  }

  return edges;
}

interface MakeEdgeOptions {
  id: string;
  source: string;
  target: string;
  sourcePort: string | null;
  targetPort: string | null;
  status: EdgeStatus;
  path: string;
  diagnosticIds: string[];
  selected?: boolean;
  editable?: boolean;
}

function makeEdge(options: MakeEdgeOptions): Edge<GraphEdgeData>;
function makeEdge(
  id: string,
  source: string,
  target: string,
  status: EdgeStatus,
  path: string,
  diagnosticIds: string[],
): Edge<GraphEdgeData>;
function makeEdge(
  optionsOrId: MakeEdgeOptions | string,
  sourceArg?: string,
  targetArg?: string,
  statusArg?: EdgeStatus,
  pathArg?: string,
  diagnosticIdsArg?: string[],
): Edge<GraphEdgeData> {
  const options =
    typeof optionsOrId === "string"
      ? {
          id: optionsOrId,
          source: sourceArg ?? "",
          target: targetArg ?? "",
          sourcePort: null,
          targetPort: null,
          status: statusArg ?? "unknown",
          path: pathArg ?? "",
          diagnosticIds: diagnosticIdsArg ?? [],
        }
      : optionsOrId;
  const selected = Boolean(options.selected);
  const editable = Boolean(options.editable);
  const stroke = selected ? "#15131f" : edgeColor(options.path);

  return {
    id: options.id,
    source: options.source,
    target: options.target,
    sourceHandle: options.sourcePort ? portHandleId("out", options.sourcePort) : undefined,
    targetHandle: options.targetPort ? portHandleId("in", options.targetPort) : undefined,
    type: "step",
    selected,
    selectable: true,
    deletable: editable,
    reconnectable: editable,
    focusable: true,
    interactionWidth: 28,
    animated: options.status === "error",
    style: {
      stroke,
      strokeWidth: selected ? 4 : options.status === "error" ? 3 : 2,
      strokeDasharray: edgeDash(options.status),
    },
    markerEnd: {
      type: MarkerType.ArrowClosed,
      color: stroke,
      width: 16,
      height: 16,
    },
    data: {
      status: options.status,
      path: options.path,
      color: stroke,
      diagnosticIds: options.diagnosticIds,
    },
  };
}

function buildOutputEndpointMap(graph: GraphDocument): Map<string, { nodeId: string; port: string }> {
  const outputEndpointByPath = new Map<string, { nodeId: string; port: string }>();
  for (const node of graph.nodes) {
    for (const port of node.outputs) {
      if (!port.path || outputEndpointByPath.has(port.path)) {
        continue;
      }
      outputEndpointByPath.set(port.path, { nodeId: node.id, port: port.name });
    }
  }
  return outputEndpointByPath;
}

function resolveSourceEndpoint(
  edge: GraphDocument["edges"][number],
  outputEndpointByPath: ReadonlyMap<string, { nodeId: string; port: string }>,
): { nodeId: string; port: string | null } {
  if (edge.source.component) {
    return { nodeId: edge.source.component, port: edge.source.port };
  }
  const outputEndpoint = outputEndpointByPath.get(edge.source.path);
  if (outputEndpoint) {
    return outputEndpoint;
  }
  return { nodeId: externalInputNodeId(edge.source.path), port: null };
}

function buildGroupLayouts(
  groups: GraphGroup[],
  collapsedGroupIds: ReadonlySet<string>,
): Map<string, { y: number; height: number; nodeIndexById: Map<string, number> }> {
  const layouts = new Map<string, { y: number; height: number; nodeIndexById: Map<string, number> }>();
  let y = 0;

  for (const group of groups) {
    const height = collapsedGroupIds.has(group.id)
      ? COLLAPSED_GROUP_HEIGHT
      : Math.max(220, GROUP_HEADER + group.node_ids.length * GROUP_NODE_GAP + 28);
    layouts.set(group.id, {
      y,
      height,
      nodeIndexById: new Map(group.node_ids.map((nodeId, index) => [nodeId, index])),
    });
    y += height + GROUP_MARGIN_BOTTOM;
  }

  return layouts;
}

function buildNodeGroupMap(groups: GraphGroup[]): Map<string, string> {
  const nodeGroupById = new Map<string, string>();
  for (const group of groups) {
    for (const nodeId of group.node_ids) {
      nodeGroupById.set(nodeId, group.id);
    }
  }
  return nodeGroupById;
}

function findNodeGroup(groups: GraphGroup[], nodeId: string): GraphGroup | null {
  return groups.find((group) => group.node_ids.includes(nodeId)) ?? null;
}

function resolveEndpoint(
  nodeId: string,
  collapsedGroupIds: ReadonlySet<string>,
  nodeGroupById: ReadonlyMap<string, string>,
): string {
  const groupId = nodeGroupById.get(nodeId);
  if (groupId && collapsedGroupIds.has(groupId)) {
    return groupId;
  }
  return nodeId;
}

function componentStatus(graph: GraphDocument, componentId: string): EdgeStatus {
  const severities = graph.diagnostics
    .filter((diagnostic) => diagnostic.component === componentId)
    .map((diagnostic) => diagnostic.severity);
  if (severities.includes("error")) {
    return "error";
  }
  if (severities.includes("warning")) {
    return "warning";
  }
  return "ok";
}

const EDGE_PALETTE = [
  "#1d8a83",
  "#4577d4",
  "#9b5fc0",
  "#c45b8c",
  "#d0742f",
  "#66853a",
  "#2e8aa8",
  "#b45836",
  "#5c6bc0",
  "#a0712b",
];

function edgeColor(path: string): string {
  let hash = 0;
  for (let index = 0; index < path.length; index += 1) {
    hash = (hash * 31 + path.charCodeAt(index)) >>> 0;
  }
  return EDGE_PALETTE[hash % EDGE_PALETTE.length];
}

function edgeDash(status: EdgeStatus): string | undefined {
  if (status === "error") {
    return "2 5";
  }
  if (status === "warning") {
    return "7 4";
  }
  if (status === "unknown") {
    return "3 5";
  }
  return undefined;
}

function portHandleId(direction: "in" | "out", port: string): string {
  return `${direction}:${port}`;
}

function positionFor(
  options: GraphAdapterOptions,
  nodeId: string,
  fallback: { x: number; y: number },
): { x: number; y: number } {
  return options.nodePositions?.[nodeId] ?? fallback;
}

function worseStatus(left: EdgeStatus, right: EdgeStatus): EdgeStatus {
  const order: Record<EdgeStatus, number> = {
    ok: 0,
    unknown: 1,
    warning: 2,
    error: 3,
  };
  return order[right] > order[left] ? right : left;
}

function externalInputNodeId(path: string): string {
  return `input:${path}`;
}

function unique<T>(values: T[]): T[] {
  return Array.from(new Set(values));
}

function isDefined<T>(value: T | null): value is T {
  return value !== null;
}
