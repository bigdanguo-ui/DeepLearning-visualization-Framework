export type Severity = "error" | "warning" | "info";
export type EdgeStatus = "ok" | "warning" | "error" | "unknown";

export interface TensorSpec {
  role: string;
  shape: Array<string | number>;
  dtype: string;
  constraints: string[];
}

export interface GraphPort {
  name: string;
  path: string | null;
  required: boolean;
  spec: TensorSpec;
}

export interface StructureSection {
  name: string;
  role: string;
  params: string[];
  repeat_from: string | null;
  description: string;
}

export interface ComponentStructure {
  sections: StructureSection[];
}

export interface ComponentTrainingState {
  frozen: boolean;
  init_checkpoint: string | null;
  strict_load: boolean;
}

export interface GraphNode {
  id: string;
  name: string;
  order: number;
  target: string;
  enabled: boolean;
  training?: ComponentTrainingState;
  params?: Record<string, unknown>;
  template?: {
    name: string;
    prefix: string;
    stage: string;
  };
  structure?: ComponentStructure;
  inputs: GraphPort[];
  outputs: GraphPort[];
}

export interface GraphEdgeEndpoint {
  component: string | null;
  port: string | null;
  path: string;
}

export interface GraphEdge {
  id: string;
  source: GraphEdgeEndpoint;
  target: GraphEdgeEndpoint;
  status: EdgeStatus;
  diagnostic_ids: string[];
}

export interface GraphDiagnostic {
  id: string;
  severity: Severity;
  code: string;
  message: string;
  component: string | null;
  port: string | null;
  path: string | null;
  expected: TensorSpec | null;
  actual: TensorSpec | null;
}

export interface GraphGroup {
  id: string;
  kind: "component_template";
  template: string;
  prefix: string;
  node_ids: string[];
}

export interface GraphDocument {
  schema_version: "gui.graph.v1";
  metadata: Record<string, unknown>;
  groups: GraphGroup[];
  nodes: GraphNode[];
  edges: GraphEdge[];
  diagnostics: GraphDiagnostic[];
}
