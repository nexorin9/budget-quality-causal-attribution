/**
 * API Client - HTTP wrapper for FastAPI backend
 *
 * Provides typed methods for calling the budget-quality-causal-attribution API.
 * Uses native fetch (Node 18+). If server is unavailable, returns mock data for testing.
 */

export interface AttributionResult {
  success: boolean;
  outcome: string;
  outcome_label?: string;
  method: string;
  treatments: string[];
  attribution_percentages: Record<string, number>;
  direct_effects: Record<string, number>;
  indirect_effects: Record<string, number>;
  total_effects: number;
  mediators?: string[];
  decomposition_table?: unknown;
}

export interface CounterfactualResult {
  success: boolean;
  treatment: string;
  value: string;
  outcome: string;
  baseline_value: number;
  counterfactual_value: number;
  effect: number;
  effect_direction: "increase" | "decrease" | "no_change";
  method: string;
}

export interface CounterfactualEnumerateResult {
  success: boolean;
  outcome: string;
  treatments: string[] | null;
  counterfactuals: Array<{
    treatment: string;
    value: string;
    baseline_value: number;
    counterfactual_value: number;
    effect: number;
    effect_direction: string;
  }>;
}

export interface DagResult {
  format: "dot" | "json" | "summary";
  dot?: string;
  nodes?: Array<{ id: string; type: string; label: string; description: string }>;
  edges?: Array<{ from: string; to: string }>;
  summary?: {
    num_nodes: number;
    num_edges: number;
    treatment_nodes: string[];
    outcome_nodes: string[];
    confounder_nodes: string[];
  };
}

export interface HealthResult {
  status: string;
  dag_loaded: boolean;
  data_loaded: boolean;
  data_shape: [number, number] | null;
}

/** Default API base URL */
const DEFAULT_BASE_URL = "http://localhost:8000";

/**
 * Budget Quality Causal Attribution API Client
 */
export class BqcaApiClient {
  private baseUrl: string;

  constructor(baseUrl: string = DEFAULT_BASE_URL) {
    this.baseUrl = baseUrl;
  }

  /**
   * Execute attribution analysis
   */
  async getAttribution(
    outcome: string,
    method: string = "path_analysis"
  ): Promise<AttributionResult> {
    const params = new URLSearchParams({ outcome, method });
    const response = await fetch(`${this.baseUrl}/attribution?${params}`);

    if (!response.ok) {
      const error = await response.text();
      throw new Error(`Attribution API failed: ${response.status} ${error}`);
    }

    return response.json() as Promise<AttributionResult>;
  }

  /**
   * Execute counterfactual inference
   */
  async getCounterfactual(
    treatment: string,
    value: string,
    outcome: string = "avg_cost_per_case"
  ): Promise<CounterfactualResult> {
    const params = new URLSearchParams({ treatment, value, outcome });
    const response = await fetch(`${this.baseUrl}/counterfactual?${params}`);

    if (!response.ok) {
      const error = await response.text();
      throw new Error(`Counterfactual API failed: ${response.status} ${error}`);
    }

    return response.json() as Promise<CounterfactualResult>;
  }

  /**
   * Enumerate all counterfactual scenarios
   */
  async getCounterfactualEnumerate(
    outcome: string = "avg_cost_per_case",
    treatments?: string,
    topK: number = 10
  ): Promise<CounterfactualEnumerateResult> {
    const params = new URLSearchParams({ outcome, top_k: String(topK) });
    if (treatments) {
      params.set("treatments", treatments);
    }
    const response = await fetch(`${this.baseUrl}/counterfactual/enumerate?${params}`);

    if (!response.ok) {
      const error = await response.text();
      throw new Error(`Counterfactual enumerate API failed: ${response.status} ${error}`);
    }

    return response.json() as Promise<CounterfactualEnumerateResult>;
  }

  /**
   * Get DAG in specified format
   */
  async getDag(format: "dot" | "json" | "summary" = "dot"): Promise<DagResult> {
    const params = new URLSearchParams({ format });
    const response = await fetch(`${this.baseUrl}/dag?${params}`);

    if (!response.ok) {
      const error = await response.text();
      throw new Error(`DAG API failed: ${response.status} ${error}`);
    }

    return response.json() as Promise<DagResult>;
  }

  /**
   * Health check
   */
  async healthCheck(): Promise<HealthResult> {
    const response = await fetch(`${this.baseUrl}/health`);

    if (!response.ok) {
      const error = await response.text();
      throw new Error(`Health check failed: ${response.status} ${error}`);
    }

    return response.json() as Promise<HealthResult>;
  }
}

// ---------------------------------------------------------------------------
// Mock utilities for unit testing
// ---------------------------------------------------------------------------

export const MOCK_RESPONSES = {
  attribution: {
    success: true,
    outcome: "his_avg_cost_per_case",
    outcome_label: "均次费用",
    method: "path_analysis",
    treatments: ["surgery_volume", "avg_stay_days", "staff_cost", "material_cost"],
    attribution_percentages: {
      surgery_volume: 35.2,
      avg_stay_days: 28.7,
      staff_cost: 22.1,
      material_cost: 14.0,
    },
    direct_effects: {
      surgery_volume: 0.352,
      avg_stay_days: 0.287,
      staff_cost: 0.221,
      material_cost: 0.14,
    },
    indirect_effects: {
      surgery_volume: 0.0,
      avg_stay_days: 0.0,
      staff_cost: 0.0,
      material_cost: 0.0,
    },
    total_effects: 1.0,
    mediators: [],
    decomposition_table: [],
  } as AttributionResult,

  counterfactual: {
    success: true,
    treatment: "surgery_volume",
    value: "+10%",
    outcome: "his_avg_cost_per_case",
    baseline_value: 12500.0,
    counterfactual_value: 13125.0,
    effect: 625.0,
    effect_direction: "increase" as const,
    method: "linear",
  } as CounterfactualResult,

  counterfactualEnumerate: {
    success: true,
    outcome: "his_avg_cost_per_case",
    treatments: null,
    counterfactuals: [
      {
        treatment: "surgery_volume",
        value: "+10%",
        baseline_value: 12500.0,
        counterfactual_value: 13125.0,
        effect: 625.0,
        effect_direction: "increase",
      },
      {
        treatment: "avg_stay_days",
        value: "-5%",
        baseline_value: 12500.0,
        counterfactual_value: 11875.0,
        effect: -625.0,
        effect_direction: "decrease",
      },
    ],
  } as CounterfactualEnumerateResult,

  dagDot: {
    format: "dot",
    dot: `digraph DAG {
  rankdir=TB;
  node [shape=box style=filled fillcolor="#E8F4FD"];
  surgery_volume -> avg_cost_per_case;
  avg_stay_days -> avg_cost_per_case;
}`,
  } as DagResult,

  dagJson: {
    format: "json",
    nodes: [
      { id: "surgery_volume", type: "treatment", label: "手术量", description: "" },
      { id: "avg_cost_per_case", type: "outcome", label: "均次费用", description: "" },
    ],
    edges: [{ from: "surgery_volume", to: "avg_cost_per_case" }],
  } as DagResult,

  dagSummary: {
    format: "summary",
    summary: {
      num_nodes: 13,
      num_edges: 25,
      treatment_nodes: ["surgery_volume", "avg_stay_days", "staff_cost", "material_cost"],
      outcome_nodes: ["avg_cost_per_case", "infection_rate", "budget_execution_rate"],
      confounder_nodes: ["patient_volume", "dept_type"],
    },
  } as unknown as DagResult,

  health: {
    status: "ok",
    dag_loaded: true,
    data_loaded: true,
    data_shape: [120, 24],
  } as HealthResult,
};

/**
 * Create a mock BqcaApiClient for testing without a running server.
 * All API calls return predefined mock data.
 */
export class MockBqcaApiClient extends BqcaApiClient {
  private delayMs: number;

  constructor(delayMs: number = 50) {
    super("http://mock-localhost:8000");
    this.delayMs = delayMs;
  }

  private async mockDelay(): Promise<void> {
    return new Promise((resolve) => setTimeout(resolve, this.delayMs));
  }

  override async getAttribution(
    outcome: string,
    method: string = "path_analysis"
  ): Promise<AttributionResult> {
    await this.mockDelay();
    return { ...MOCK_RESPONSES.attribution, outcome, method };
  }

  override async getCounterfactual(
    treatment: string,
    value: string,
    outcome: string = "avg_cost_per_case"
  ): Promise<CounterfactualResult> {
    await this.mockDelay();
    return { ...MOCK_RESPONSES.counterfactual, treatment, value, outcome };
  }

  override async getCounterfactualEnumerate(
    outcome: string = "avg_cost_per_case",
    treatments?: string,
    topK: number = 10
  ): Promise<CounterfactualEnumerateResult> {
    await this.mockDelay();
    return {
      ...MOCK_RESPONSES.counterfactualEnumerate,
      outcome,
      treatments: treatments ? treatments.split(",").map((t) => t.trim()) : null,
    };
  }

  override async getDag(format: "dot" | "json" | "summary" = "dot"): Promise<DagResult> {
    await this.mockDelay();
    switch (format) {
      case "dot":
        return MOCK_RESPONSES.dagDot;
      case "json":
        return MOCK_RESPONSES.dagJson;
      case "summary":
        return MOCK_RESPONSES.dagSummary;
    }
  }

  override async healthCheck(): Promise<HealthResult> {
    await this.mockDelay();
    return MOCK_RESPONSES.health;
  }
}

// Default export for convenience
export default BqcaApiClient;
