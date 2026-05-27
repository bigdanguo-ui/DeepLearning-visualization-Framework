import type { CatalogComponent, ComponentCatalogDocument, CatalogDataModule, CatalogLoss, CatalogPort } from "./componentCatalogClient";
import type { ConfigDraft } from "./configCompilerClient";
import { componentTrainingState } from "./configDraftEditing";
import type {
  EdgeStatus,
  GraphDocument,
  GraphEdgeEndpoint,
  GraphGroup,
  GraphNode,
  GraphPort,
  TensorSpec,
} from "./graphContract";

type DraftComponent = Record<string, unknown> & {
  name?: unknown;
  target?: unknown;
  order?: unknown;
  enabled?: unknown;
  params?: unknown;
  inputs?: unknown;
  outputs?: unknown;
  template?: unknown;
};

const UNKNOWN_SPEC: TensorSpec = {
  role: "unknown",
  shape: [],
  dtype: "unknown",
  constraints: [],
};

export function graphFromConfigDraft(draft: ConfigDraft, catalog: ComponentCatalogDocument): GraphDocument {
  const catalogByTarget = new Map(catalog.components.map((component) => [component.target, component]));
  const datamoduleByTarget = new Map(catalog.datamodules.map((datamodule) => [datamodule.target, datamodule]));
  const lossByTarget = new Map(catalog.losses.map((loss) => [loss.target, loss]));
  const components = draftComponents(draft)
    .map((component, index) => ({ component, index }))
    .sort((left, right) => componentOrder(left.component, left.index) - componentOrder(right.component, right.index));

  const nodes: GraphNode[] = [];
  const edges: GraphDocument["edges"] = [];
  const pathSources = new Map<string, { source: GraphEdgeEndpoint; spec: TensorSpec }>();
  const datamodule = specialNodeOf(draft.datamodule);
  const datamoduleTarget = String(datamodule.target ?? "");
  const catalogDataModule = datamoduleByTarget.get(datamoduleTarget) ?? null;
  if (datamoduleTarget) {
    const outputs = draftPorts(
      Object.fromEntries(Object.keys(catalogDataModule?.batch_interface.outputs ?? {}).map((name) => [name, `batch.${name}`])),
      catalogDataModule?.batch_interface.outputs ?? {},
    );
    nodes.push({
      id: "datamodule",
      name: "datamodule",
      order: -1000,
      target: datamoduleTarget,
      enabled: datamodule.enabled !== false,
      params: mappingOfUnknown(datamodule.params),
      inputs: [],
      outputs,
    });
    for (const port of outputs) {
      if (!port.path) {
        continue;
      }
      pathSources.set(port.path, {
        source: { component: "datamodule", port: port.name, path: port.path },
        spec: port.spec,
      });
    }
  }

  for (const { component, index } of components) {
    const name = String(component.name ?? "");
    const target = String(component.target ?? "");
    const catalogComponent = catalogByTarget.get(target) ?? null;
    const inputs = draftPorts(mappingOf(component.inputs), catalogComponent?.interface.inputs ?? {});
    const outputs = draftPorts(mappingOf(component.outputs), catalogComponent?.interface.outputs ?? {});
    const node: GraphNode = {
      id: name,
      name,
      order: componentOrder(component, index),
      target,
      enabled: component.enabled !== false,
      training: trainingStateForGraph(draft, name),
      params: mappingOfUnknown(component.params),
      inputs,
      outputs,
    };
    const template = templateOf(component.template);
    if (template) {
      node.template = template;
    }
    if (catalogComponent?.structure) {
      node.structure = catalogComponent.structure;
    }
    nodes.push(node);

    if (node.enabled) {
      for (const port of inputs) {
        if (!port.path) {
          continue;
        }
        const knownSource = pathSources.get(port.path);
        const source =
          knownSource?.source ??
          ({
            component: null,
            port: null,
            path: port.path,
          } satisfies GraphEdgeEndpoint);
        edges.push({
          id: `draft-edge:${port.path}->${name}.${port.name}`,
          source,
          target: { component: name, port: port.name, path: port.path },
          status: edgeStatusForDraftInput(port.path, knownSource),
          diagnostic_ids: [],
        });
      }

      for (const port of outputs) {
        if (!port.path) {
          continue;
        }
        pathSources.set(port.path, {
          source: { component: name, port: port.name, path: port.path },
          spec: port.spec,
        });
      }
    }
  }

  const loss = specialNodeOf(draft.loss);
  const lossTarget = String(loss.target ?? "");
  const catalogLoss = lossByTarget.get(lossTarget) ?? null;
  if (lossTarget) {
    const pathParams = stringMappingOf(loss.path_params) ?? catalogLoss?.path_params ?? {};
    const inputs = lossPorts(catalogLoss?.loss_interface.inputs ?? {}, mappingOfUnknown(loss.params), pathParams);
    nodes.push({
      id: "task.loss",
      name: "task.loss",
      order: nodes.length,
      target: lossTarget,
      enabled: loss.enabled !== false,
      params: mappingOfUnknown(loss.params),
      inputs,
      outputs: [],
    });
    for (const port of inputs) {
      if (!port.path) {
        continue;
      }
      const knownSource = pathSources.get(port.path);
      const source =
        knownSource?.source ??
        ({
          component: null,
          port: null,
          path: port.path,
        } satisfies GraphEdgeEndpoint);
      edges.push({
        id: `draft-edge:${port.path}->task.loss.${port.name}`,
        source,
        target: { component: "task.loss", port: port.name, path: port.path },
        status: edgeStatusForDraftInput(port.path, knownSource),
        diagnostic_ids: [],
      });
    }
  }

  return {
    schema_version: "gui.graph.v1",
    metadata: {
      config_path: "frontend-session",
      generator: "gui.session_preview",
      resolved: false,
      session_preview: true,
      edited_in_gui: true,
      experiment_name: draft.metadata?.experiment_name ?? "",
    },
    groups: groupsFromNodes(nodes),
    nodes,
    edges,
    diagnostics: [],
  };
}

function draftComponents(draft: ConfigDraft): DraftComponent[] {
  if (!Array.isArray(draft.components)) {
    return [];
  }
  return draft.components.map(objectOf);
}

function componentOrder(component: DraftComponent, fallback: number): number {
  const order = Number(component.order);
  return Number.isFinite(order) ? order : fallback;
}

function draftPorts(mapping: Record<string, string>, catalogPorts: Record<string, CatalogPort>): GraphPort[] {
  const names = unique([...Object.keys(catalogPorts), ...Object.keys(mapping)]);
  return names.map((name) => {
    const spec = catalogPorts[name];
    return {
      name,
      path: mapping[name] ?? null,
      required: Boolean(spec?.required),
      spec: spec ? tensorSpecFromCatalogPort(spec) : UNKNOWN_SPEC,
    };
  });
}

function lossPorts(
  catalogPorts: Record<string, CatalogPort>,
  params: Record<string, unknown>,
  pathParams: Record<string, string>,
): GraphPort[] {
  return Object.entries(catalogPorts).map(([path, spec]) => ({
    name: String(params[pathParams[path]] ?? path),
    path: String(params[pathParams[path]] ?? path),
    required: Boolean(spec.required),
    spec: tensorSpecFromCatalogPort(spec),
  }));
}

function tensorSpecFromCatalogPort(port: CatalogPort): TensorSpec {
  return {
    role: port.role,
    shape: port.shape,
    dtype: port.dtype,
    constraints: port.constraints ?? [],
  };
}

function edgeStatusForDraftInput(
  path: string,
  knownSource: { source: GraphEdgeEndpoint; spec: TensorSpec } | undefined,
): EdgeStatus {
  if (knownSource || path.startsWith("batch.")) {
    return "ok";
  }
  return "unknown";
}

function groupsFromNodes(nodes: GraphNode[]): GraphGroup[] {
  const byPrefix = new Map<string, GraphGroup>();
  for (const node of nodes) {
    if (!node.template) {
      continue;
    }
    const group =
      byPrefix.get(node.template.prefix) ??
      ({
        id: node.template.prefix,
        kind: "component_template",
        template: node.template.name,
        prefix: node.template.prefix,
        node_ids: [],
      } satisfies GraphGroup);
    group.node_ids.push(node.id);
    byPrefix.set(group.id, group);
  }
  return [...byPrefix.values()];
}

function templateOf(value: unknown): GraphNode["template"] | null {
  const template = objectOf(value);
  const name = String(template.name ?? "");
  const prefix = String(template.prefix ?? "");
  const stage = String(template.stage ?? "");
  if (!name || !prefix || !stage) {
    return null;
  }
  return { name, prefix, stage };
}

function objectOf(value: unknown): DraftComponent {
  if (typeof value === "object" && value !== null && !Array.isArray(value)) {
    return { ...(value as DraftComponent) };
  }
  return {};
}

function specialNodeOf(value: unknown): DraftComponent {
  return objectOf(value);
}

function mappingOf(value: unknown): Record<string, string> {
  if (typeof value !== "object" || value === null || Array.isArray(value)) {
    return {};
  }
  const result: Record<string, string> = {};
  for (const [key, candidate] of Object.entries(value)) {
    if (typeof candidate === "string") {
      result[key] = candidate;
    }
  }
  return result;
}

function mappingOfUnknown(value: unknown): Record<string, unknown> {
  if (typeof value !== "object" || value === null || Array.isArray(value)) {
    return {};
  }
  return { ...value };
}

function stringMappingOf(value: unknown): Record<string, string> | null {
  if (typeof value !== "object" || value === null || Array.isArray(value)) {
    return null;
  }
  const result: Record<string, string> = {};
  for (const [key, candidate] of Object.entries(value)) {
    if (typeof candidate === "string") {
      result[key] = candidate;
    }
  }
  return result;
}

function unique<T>(values: T[]): T[] {
  return Array.from(new Set(values));
}

function trainingStateForGraph(draft: ConfigDraft, componentName: string): GraphNode["training"] {
  const state = componentTrainingState(draft, componentName);
  return {
    frozen: state.frozen,
    init_checkpoint: state.initCheckpoint,
    strict_load: state.strictLoad,
  };
}
