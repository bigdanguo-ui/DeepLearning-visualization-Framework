import type { GraphDocument, GraphNode, GraphPort } from "./graphContract";

export interface NodePatch {
  name?: string;
  target?: string;
  enabled?: boolean;
}

export interface PortPathPatch {
  componentId: string;
  direction: "inputs" | "outputs";
  portName: string;
  path: string | null;
}

export function updateNode(graph: GraphDocument, componentId: string, patch: NodePatch): GraphDocument {
  return {
    ...graph,
    nodes: graph.nodes.map((node) => (node.id === componentId ? patchNode(node, patch) : node)),
    metadata: markEdited(graph.metadata),
  };
}

export function updatePortPath(graph: GraphDocument, patch: PortPathPatch): GraphDocument {
  const trimmedPath = patch.path?.trim() || null;

  return {
    ...graph,
    nodes: graph.nodes.map((node) =>
      node.id === patch.componentId
        ? {
            ...node,
            [patch.direction]: node[patch.direction].map((port) =>
              port.name === patch.portName ? patchPortPath(port, trimmedPath) : port,
            ),
          }
        : node,
    ),
    edges: graph.edges.map((edge) => {
      if (
        patch.direction === "inputs" &&
        edge.target.component === patch.componentId &&
        edge.target.port === patch.portName
      ) {
        return {
          ...edge,
          target: { ...edge.target, path: trimmedPath ?? "" },
        };
      }

      if (
        patch.direction === "outputs" &&
        edge.source.component === patch.componentId &&
        edge.source.port === patch.portName
      ) {
        return {
          ...edge,
          source: { ...edge.source, path: trimmedPath ?? "" },
        };
      }

      return edge;
    }),
    metadata: markEdited(graph.metadata),
  };
}

function patchNode(node: GraphNode, patch: NodePatch): GraphNode {
  return {
    ...node,
    name: patch.name ?? node.name,
    target: patch.target ?? node.target,
    enabled: patch.enabled ?? node.enabled,
  };
}

function patchPortPath(port: GraphPort, path: string | null): GraphPort {
  return {
    ...port,
    path,
  };
}

function markEdited(metadata: Record<string, unknown>): Record<string, unknown> {
  return {
    ...metadata,
    edited_in_gui: true,
  };
}
