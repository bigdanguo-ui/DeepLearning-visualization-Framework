import type { ComponentStructure, TensorSpec } from "./graphContract";

export interface CatalogPort extends TensorSpec {
  required: boolean;
  description: string;
}

export interface CatalogComponent {
  name: string;
  module: string;
  target: string;
  doc: string;
  interface: {
    inputs: Record<string, CatalogPort>;
    outputs: Record<string, CatalogPort>;
  };
  structure: ComponentStructure | null;
  default_params: Record<string, unknown>;
}

export interface CatalogDataModule {
  name: string;
  module: string;
  target: string;
  doc: string;
  batch_interface: {
    outputs: Record<string, CatalogPort>;
  };
  default_params: Record<string, unknown>;
}

export interface CatalogLoss {
  name: string;
  module: string;
  target: string;
  doc: string;
  loss_interface: {
    inputs: Record<string, CatalogPort>;
  };
  path_params?: Record<string, string>;
  default_params: Record<string, unknown>;
}

export interface CatalogTemplate {
  name: string;
  path: string;
  component_count: number;
  stages: string[];
}

export interface ComponentCatalogDocument {
  schema_version: "gui.component_catalog.v1";
  metadata: Record<string, unknown>;
  datamodules: CatalogDataModule[];
  components: CatalogComponent[];
  losses: CatalogLoss[];
  templates?: CatalogTemplate[];
}

type FetchLike = typeof fetch;

export async function loadComponentCatalog(fetchImpl: FetchLike = fetch): Promise<ComponentCatalogDocument> {
  const response = await fetchImpl("/api/gui/component-catalog", { method: "GET" });
  const payload = await response.json();
  if (!response.ok) {
    throw new Error("error" in payload && payload.error ? String(payload.error) : `组件库加载失败: HTTP ${response.status}`);
  }
  const catalog = payload as ComponentCatalogDocument;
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
