import type { ConfigDraft } from "./configCompilerClient";
import type { CatalogComponent, CatalogDataModule, CatalogLoss } from "./componentCatalogClient";

export interface DraftPortPathPatch {
  componentId: string;
  direction: "inputs" | "outputs";
  portName: string;
  path: string | null;
}

export interface ComponentTrainingPatch {
  frozen?: boolean;
  initCheckpoint?: string | null;
  strictLoad?: boolean;
}

export interface ComponentTrainingState {
  frozen: boolean;
  initCheckpoint: string | null;
  strictLoad: boolean;
}

type DraftComponent = Record<string, unknown> & {
  name?: unknown;
  target?: unknown;
  inputs?: unknown;
  outputs?: unknown;
};

type DraftSpecialNode = Record<string, unknown> & {
  target?: unknown;
  params?: unknown;
};

type DraftTask = Record<string, unknown> & {
  freeze?: unknown;
  init_components?: unknown;
};

const EXPERIMENT_NAME_PATTERN = /^[A-Za-z0-9_.-]+$/;
const COMPONENT_NAME_PATTERN = /^[A-Za-z0-9_.-]+$/;
const WINDOWS_RESERVED_NAMES = new Set([
  "CON",
  "PRN",
  "AUX",
  "NUL",
  ...Array.from({ length: 9 }, (_, index) => `COM${index + 1}`),
  ...Array.from({ length: 9 }, (_, index) => `LPT${index + 1}`),
]);

export function createConfigDraft({
  experimentName,
  displayName,
}: {
  experimentName: string;
  displayName: string;
}): ConfigDraft {
  const name = experimentName.trim();
  if (!isSafeExperimentName(name)) {
    throw new Error("metadata.experiment_name must be a filesystem-safe slug.");
  }
  return {
    schema_version: "gui.session.v1",
    metadata: {
      experiment_name: name,
      base_config_path: "configs/base_train.yaml",
    },
    experiment: {
      name,
      ...(displayName.trim() ? { display_name: displayName.trim() } : {}),
    },
    components: [],
  };
}

export function addDraftComponentFromCatalog(
  draft: ConfigDraft,
  component: CatalogComponent,
  componentName: string,
): ConfigDraft {
  const name = uniqueDraftComponentName(draft, componentName);
  const components = Array.isArray(draft.components) ? draft.components : [];

  return {
    ...draft,
    components: [
      ...components,
      {
        name,
        target: component.target,
        order: components.length,
        params: { ...component.default_params },
        inputs: {},
        outputs: Object.fromEntries(
          Object.keys(component.interface.outputs).map((port) => [port, `${name}.${port}`]),
        ),
      },
    ],
  };
}

export function setDraftDataModuleFromCatalog(draft: ConfigDraft, datamodule: CatalogDataModule): ConfigDraft {
  return {
    ...draft,
    datamodule: {
      target: datamodule.target,
      params: { ...datamodule.default_params },
    },
  };
}

export function setDraftLossFromCatalog(draft: ConfigDraft, loss: CatalogLoss): ConfigDraft {
  return {
    ...draft,
    loss: {
      target: loss.target,
      params: { ...loss.default_params },
      path_params: { ...(loss.path_params ?? {}) },
    },
  };
}

export function updateDraftSpecialNodeTarget(
  draft: ConfigDraft,
  nodeId: "datamodule" | "task.loss",
  target: string,
): ConfigDraft {
  const key = specialNodeKey(nodeId);
  return {
    ...draft,
    [key]: {
      ...specialNodeOf(draft[key]),
      target,
    },
  };
}

export function updateDraftSpecialNodeParam(
  draft: ConfigDraft,
  nodeId: "datamodule" | "task.loss",
  paramName: string,
  value: unknown,
): ConfigDraft {
  const key = specialNodeKey(nodeId);
  const node = specialNodeOf(draft[key]);
  return {
    ...draft,
    [key]: {
      ...node,
      params: setNestedParam(mappingOfUnknown(node.params), paramName, value),
    },
  };
}

export function removeDraftSpecialNode(draft: ConfigDraft, nodeId: "datamodule" | "task.loss"): ConfigDraft {
  const key = specialNodeKey(nodeId);
  const { [key]: _removed, ...rest } = draft;
  return rest;
}

export function updateDraftComponentTarget(
  draft: ConfigDraft,
  componentName: string,
  target: string,
): ConfigDraft {
  return updateDraftComponent(draft, componentName, (component) => ({
    ...component,
    target,
  }));
}

export function renameDraftComponent(draft: ConfigDraft, oldName: string, newName: string): ConfigDraft {
  const components = Array.isArray(draft.components) ? draft.components : [];
  const name = uniqueDraftComponentName(draft, newName, oldName);

  const renamedComponent = objectOf(
    components.find((item) => String(objectOf(item).name ?? "") === oldName),
  );
  const pathReplacements = outputPathReplacements(renamedComponent, oldName, name);
  const task = draft.task === undefined ? undefined : renameTaskComponentReferences(taskOf(draft.task), oldName, name);

  return {
    ...draft,
    ...(task === undefined ? {} : { task }),
    components: components.map((item) => {
      const component = objectOf(item);
      const nextComponent =
        String(component.name ?? "") === oldName
          ? {
              ...component,
              name,
              outputs: replaceMappingValues(component.outputs, pathReplacements),
            }
          : component;
      return {
        ...nextComponent,
        inputs: replaceMappingValues(nextComponent.inputs, pathReplacements),
      };
    }),
  };
}

export function uniqueDraftComponentName(draft: ConfigDraft, requestedName: string, exceptName?: string): string {
  const baseName = requestedName.trim();
  if (!isSafeComponentName(baseName)) {
    throw new Error("component name must be a safe id using A-Z, a-z, 0-9, '_', '-' and '.'.");
  }
  const components = Array.isArray(draft.components) ? draft.components : [];
  const existing = new Set(
    components
      .map((item) => String(objectOf(item).name ?? ""))
      .filter((name) => name && name !== exceptName),
  );
  if (!existing.has(baseName)) {
    return baseName;
  }
  let index = 2;
  while (existing.has(`${baseName}_${index}`)) {
    index += 1;
  }
  return `${baseName}_${index}`;
}

export function updateDraftComponentEnabled(
  draft: ConfigDraft,
  componentName: string,
  enabled: boolean,
): ConfigDraft {
  return updateDraftComponent(draft, componentName, (component) => ({
    ...component,
    enabled,
  }));
}

export function removeDraftComponent(draft: ConfigDraft, componentName: string): ConfigDraft {
  const components = Array.isArray(draft.components) ? draft.components : [];
  const task = draft.task === undefined ? undefined : removeTaskComponentReferences(taskOf(draft.task), componentName);
  return {
    ...draft,
    ...(task === undefined ? {} : { task }),
    components: components
      .filter((item) => String(objectOf(item).name ?? "") !== componentName)
      .map((item, order) => ({
        ...objectOf(item),
        order,
      })),
  };
}

export function updateDraftComponentTraining(
  draft: ConfigDraft,
  componentName: string,
  patch: ComponentTrainingPatch,
): ConfigDraft {
  let task = taskOf(draft.task);
  if (patch.frozen !== undefined) {
    task = {
      ...task,
      freeze: setComponentFrozen(freezeOf(task.freeze), componentName, patch.frozen),
    };
  }
  if (patch.initCheckpoint !== undefined) {
    task = {
      ...task,
      init_components: setComponentInitCheckpoint(task.init_components, componentName, patch.initCheckpoint),
    };
  }
  if (patch.strictLoad !== undefined) {
    task = {
      ...task,
      init_components: setComponentStrictLoad(task.init_components, componentName, patch.strictLoad),
    };
  }
  return {
    ...draft,
    task,
  };
}

export function componentTrainingState(draft: ConfigDraft, componentName: string): ComponentTrainingState {
  const task = taskOf(draft.task);
  const initCfg = mappingOfUnknown(mappingOfUnknown(task.init_components)[componentName]);
  const checkpoint = typeof initCfg.checkpoint === "string" && initCfg.checkpoint.trim() ? initCfg.checkpoint : null;
  return {
    frozen: isComponentFrozen(freezeOf(task.freeze), componentName),
    initCheckpoint: checkpoint,
    strictLoad: typeof initCfg.strict_load === "boolean" ? initCfg.strict_load : true,
  };
}

export function updateDraftPortPath(draft: ConfigDraft, patch: DraftPortPathPatch): ConfigDraft {
  const path = patch.path?.trim() || null;

  return updateDraftComponent(draft, patch.componentId, (component) => {
    const mapping = mappingOf(component[patch.direction]);
    if (path) {
      mapping[patch.portName] = path;
    } else {
      delete mapping[patch.portName];
    }
    return {
      ...component,
      [patch.direction]: mapping,
    };
  });
}

export function updateDraftComponentParam(
  draft: ConfigDraft,
  componentName: string,
  paramName: string,
  value: unknown,
): ConfigDraft {
  return updateDraftComponent(draft, componentName, (component) => ({
    ...component,
    params: setNestedParam(mappingOfUnknown(component.params), paramName, value),
  }));
}

function updateDraftComponent(
  draft: ConfigDraft,
  componentName: string,
  updater: (component: DraftComponent) => DraftComponent,
): ConfigDraft {
  const components = Array.isArray(draft.components) ? draft.components : [];
  return {
    ...draft,
    components: components.map((item) => {
      const component = objectOf(item);
      if (String(component.name ?? "") !== componentName) {
        return item;
      }
      return updater(component);
    }),
  };
}

function objectOf(value: unknown): DraftComponent {
  if (typeof value === "object" && value !== null && !Array.isArray(value)) {
    return { ...(value as DraftComponent) };
  }
  return {};
}

function specialNodeOf(value: unknown): DraftSpecialNode {
  if (typeof value === "object" && value !== null && !Array.isArray(value)) {
    return { ...(value as DraftSpecialNode) };
  }
  return {};
}

function taskOf(value: unknown): DraftTask {
  if (typeof value === "object" && value !== null && !Array.isArray(value)) {
    return { ...(value as DraftTask) };
  }
  return {};
}

function freezeOf(value: unknown): { default: boolean; modules: string[]; trainable_modules: string[] } {
  const freeze = mappingOfUnknown(value);
  return {
    default: Boolean(freeze.default),
    modules: stringList(freeze.modules),
    trainable_modules: stringList(freeze.trainable_modules),
  };
}

function isComponentFrozen(
  freeze: { default: boolean; modules: string[]; trainable_modules: string[] },
  componentName: string,
): boolean {
  let frozen = freeze.default;
  if (freeze.modules.includes("all") || freeze.modules.includes(componentName)) {
    frozen = true;
  }
  if (freeze.trainable_modules.includes("all") || freeze.trainable_modules.includes(componentName)) {
    frozen = false;
  }
  return frozen;
}

function setComponentFrozen(
  freeze: { default: boolean; modules: string[]; trainable_modules: string[] },
  componentName: string,
  frozen: boolean,
): { default: boolean; modules: string[]; trainable_modules: string[] } {
  let modules = withoutName(freeze.modules, componentName);
  let trainableModules = withoutName(freeze.trainable_modules, componentName);
  if (frozen) {
    if (!freeze.default && !modules.includes("all")) {
      modules = appendUnique(modules, componentName);
    }
  } else if (freeze.default || modules.includes("all")) {
    trainableModules = appendUnique(trainableModules, componentName);
  }
  return {
    default: freeze.default,
    modules,
    trainable_modules: trainableModules,
  };
}

function setComponentInitCheckpoint(
  value: unknown,
  componentName: string,
  checkpointValue: string | null,
): Record<string, unknown> {
  const initComponents = mappingOfUnknown(value);
  const checkpoint = checkpointValue?.trim() ?? "";
  if (!checkpoint) {
    const { [componentName]: _removed, ...rest } = initComponents;
    return rest;
  }
  const current = mappingOfUnknown(initComponents[componentName]);
  return {
    ...initComponents,
    [componentName]: {
      ...current,
      checkpoint,
      strict_load: typeof current.strict_load === "boolean" ? current.strict_load : true,
    },
  };
}

function setComponentStrictLoad(value: unknown, componentName: string, strictLoad: boolean): Record<string, unknown> {
  const initComponents = mappingOfUnknown(value);
  const current = mappingOfUnknown(initComponents[componentName]);
  return {
    ...initComponents,
    [componentName]: {
      ...current,
      strict_load: strictLoad,
    },
  };
}

function renameTaskComponentReferences(task: DraftTask, oldName: string, newName: string): DraftTask {
  const initComponents = mappingOfUnknown(task.init_components);
  const renamedInit = { ...initComponents };
  if (Object.prototype.hasOwnProperty.call(renamedInit, oldName)) {
    renamedInit[newName] = renamedInit[oldName];
    delete renamedInit[oldName];
  }
  const freeze = freezeOf(task.freeze);
  return {
    ...task,
    freeze: {
      default: freeze.default,
      modules: replaceName(freeze.modules, oldName, newName),
      trainable_modules: replaceName(freeze.trainable_modules, oldName, newName),
    },
    init_components: renamedInit,
  };
}

function removeTaskComponentReferences(task: DraftTask, componentName: string): DraftTask {
  const initComponents = mappingOfUnknown(task.init_components);
  const { [componentName]: _removed, ...restInit } = initComponents;
  const freeze = freezeOf(task.freeze);
  return {
    ...task,
    freeze: {
      default: freeze.default,
      modules: withoutName(freeze.modules, componentName),
      trainable_modules: withoutName(freeze.trainable_modules, componentName),
    },
    init_components: restInit,
  };
}

function specialNodeKey(nodeId: "datamodule" | "task.loss"): "datamodule" | "loss" {
  return nodeId === "datamodule" ? "datamodule" : "loss";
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

function stringList(value: unknown): string[] {
  return Array.isArray(value) ? value.map(String) : [];
}

function withoutName(values: string[], name: string): string[] {
  return values.filter((value) => value !== name);
}

function replaceName(values: string[], oldName: string, newName: string): string[] {
  return values.map((value) => (value === oldName ? newName : value));
}

function appendUnique(values: string[], name: string): string[] {
  return values.includes(name) ? values : [...values, name];
}

function setNestedParam(params: Record<string, unknown>, path: string, value: unknown): Record<string, unknown> {
  const parts = path.split(".").map((part) => part.trim()).filter(Boolean);
  if (parts.length === 0) {
    return params;
  }
  return setNestedParamParts(params, parts, value);
}

function setNestedParamParts(current: Record<string, unknown>, parts: string[], value: unknown): Record<string, unknown> {
  const [head, ...tail] = parts;
  if (!head) {
    return current;
  }
  if (tail.length === 0) {
    return {
      ...current,
      [head]: value,
    };
  }
  return {
    ...current,
    [head]: setNestedParamParts(mappingOfUnknown(current[head]), tail, value),
  };
}

function outputPathReplacements(
  component: DraftComponent,
  oldName: string,
  newName: string,
): Record<string, string> {
  const replacements: Record<string, string> = {};
  const outputs = mappingOf(component.outputs);
  for (const [portName, path] of Object.entries(outputs)) {
    const defaultPath = `${oldName}.${portName}`;
    if (path === defaultPath) {
      replacements[path] = `${newName}.${portName}`;
    }
  }
  return replacements;
}

function replaceMappingValues(value: unknown, replacements: Record<string, string>): Record<string, string> {
  const mapping = mappingOf(value);
  if (Object.keys(replacements).length === 0) {
    return mapping;
  }
  return Object.fromEntries(
    Object.entries(mapping).map(([key, path]) => [key, replacements[path] ?? path]),
  );
}

function isSafeExperimentName(value: string): boolean {
  if (!value || value === "." || value === "..") {
    return false;
  }
  if (!EXPERIMENT_NAME_PATTERN.test(value)) {
    return false;
  }
  return !WINDOWS_RESERVED_NAMES.has(value.split(".", 1)[0].toUpperCase());
}

function isSafeComponentName(value: string): boolean {
  if (!value || value === "." || value === "..") {
    return false;
  }
  if (!COMPONENT_NAME_PATTERN.test(value)) {
    return false;
  }
  return !(value.startsWith(".") || value.endsWith(".") || value.includes(".."));
}
