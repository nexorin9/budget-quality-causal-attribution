/**
 * Unit tests for API Client
 *
 * Tests MockBqcaApiClient responses to verify the client interface works correctly.
 * Run with: npx ts-node src/api_client.test.ts
 */

import {
  BqcaApiClient,
  MockBqcaApiClient,
  MOCK_RESPONSES,
  AttributionResult,
  CounterfactualResult,
  CounterfactualEnumerateResult,
  DagResult,
  HealthResult,
} from "./api_client";

// Test counters
let passed = 0;
let failed = 0;

function assert(condition: boolean, message: string): void {
  if (condition) {
    console.log(`  ✓ ${message}`);
    passed++;
  } else {
    console.error(`  ✗ ${message}`);
    failed++;
  }
}

function assertEqual<T>(actual: T, expected: T, message: string): void {
  const isEqual = JSON.stringify(actual) === JSON.stringify(expected);
  if (isEqual) {
    console.log(`  ✓ ${message}`);
    passed++;
  } else {
    console.error(`  ✗ ${message}`);
    console.error(`    Expected: ${JSON.stringify(expected)}`);
    console.error(`    Actual:   ${JSON.stringify(actual)}`);
    failed++;
  }
}

async function runTests(): Promise<void> {
  console.log("\n=== API Client Unit Tests ===\n");

  const client = new MockBqcaApiClient(10); // 10ms delay

  // Test 1: getAttribution
  console.log("Test: getAttribution");
  try {
    const result = await client.getAttribution("his_avg_cost_per_case", "path_analysis");
    assert(result.success === true, "attribution success is true");
    assert(result.outcome === "his_avg_cost_per_case", "outcome matches request");
    assert(result.method === "path_analysis", "method matches request");
    assert(typeof result.attribution_percentages === "object", "has attribution_percentages");
    const percentages = result.attribution_percentages;
    const total = Object.values(percentages).reduce((sum, v) => sum + v, 0);
    assert(Math.abs(total - 100) < 0.1, `attribution percentages sum to ~100 (got ${total.toFixed(1)})`);
    assert(Array.isArray(result.treatments), "treatments is an array");
    assert(typeof result.direct_effects === "object", "has direct_effects");
    assert(typeof result.indirect_effects === "object", "has indirect_effects");
  } catch (e) {
    console.error(`  ✗ Exception: ${e}`);
    failed++;
  }

  // Test 2: getCounterfactual
  console.log("\nTest: getCounterfactual");
  try {
    const result = await client.getCounterfactual("surgery_volume", "+10%", "his_avg_cost_per_case");
    assert(result.success === true, "counterfactual success is true");
    assert(result.treatment === "surgery_volume", "treatment matches request");
    assert(result.value === "+10%", "value matches request");
    assert(result.outcome === "his_avg_cost_per_case", "outcome matches request");
    assert(typeof result.baseline_value === "number", "baseline_value is number");
    assert(typeof result.counterfactual_value === "number", "counterfactual_value is number");
    assert(typeof result.effect === "number", "effect is number");
    assert(
      result.effect_direction === "increase" ||
        result.effect_direction === "decrease" ||
        result.effect_direction === "no_change",
      "effect_direction is valid enum value"
    );
    // Verify effect calculation
    const expectedEffect = result.counterfactual_value - result.baseline_value;
    assert(Math.abs(result.effect - expectedEffect) < 0.01, "effect equals counterfactual - baseline");
  } catch (e) {
    console.error(`  ✗ Exception: ${e}`);
    failed++;
  }

  // Test 3: getCounterfactualEnumerate
  console.log("\nTest: getCounterfactualEnumerate");
  try {
    const result = await client.getCounterfactualEnumerate("his_avg_cost_per_case", undefined, 10);
    assert(result.success === true, "enumerate success is true");
    assert(result.outcome === "his_avg_cost_per_case", "outcome matches request");
    assert(Array.isArray(result.counterfactuals), "counterfactuals is an array");
    if (result.counterfactuals.length > 0) {
      const first = result.counterfactuals[0];
      assert(typeof first.treatment === "string", "counterfactual item has treatment");
      assert(typeof first.value === "string", "counterfactual item has value");
      assert(typeof first.effect === "number", "counterfactual item has effect");
    }
  } catch (e) {
    console.error(`  ✗ Exception: ${e}`);
    failed++;
  }

  // Test 4: getDag with dot format
  console.log("\nTest: getDag (dot format)");
  try {
    const result = await client.getDag("dot");
    assert(result.format === "dot", "format is dot");
    assert(typeof result.dot === "string", "has dot string");
    assert(result.dot!.includes("digraph"), "dot string contains digraph");
  } catch (e) {
    console.error(`  ✗ Exception: ${e}`);
    failed++;
  }

  // Test 5: getDag with json format
  console.log("\nTest: getDag (json format)");
  try {
    const result = await client.getDag("json");
    assert(result.format === "json", "format is json");
    assert(Array.isArray(result.nodes), "has nodes array");
    assert(Array.isArray(result.edges), "has edges array");
    if (result.nodes && result.nodes.length > 0) {
      assert(typeof result.nodes[0].id === "string", "node has id");
      assert(typeof result.nodes[0].type === "string", "node has type");
    }
  } catch (e) {
    console.error(`  ✗ Exception: ${e}`);
    failed++;
  }

  // Test 6: getDag with summary format
  console.log("\nTest: getDag (summary format)");
  try {
    const result = await client.getDag("summary");
    assert(result.format === "summary", "format is summary");
    assert(result.summary !== undefined, "has summary object");
    assert(typeof result.summary!.num_nodes === "number", "summary has num_nodes");
    assert(typeof result.summary!.num_edges === "number", "summary has num_edges");
    assert(Array.isArray(result.summary!.treatment_nodes), "summary has treatment_nodes");
    assert(Array.isArray(result.summary!.outcome_nodes), "summary has outcome_nodes");
  } catch (e) {
    console.error(`  ✗ Exception: ${e}`);
    failed++;
  }

  // Test 7: healthCheck
  console.log("\nTest: healthCheck");
  try {
    const result = await client.healthCheck();
    assert(result.status === "ok", "status is ok");
    assert(typeof result.dag_loaded === "boolean", "dag_loaded is boolean");
    assert(typeof result.data_loaded === "boolean", "data_loaded is boolean");
    assert(Array.isArray(result.data_shape), "data_shape is array");
  } catch (e) {
    console.error(`  ✗ Exception: ${e}`);
    failed++;
  }

  // Test 8: MockBqcaApiClient delay works
  console.log("\nTest: Mock delay behavior");
  try {
    const start = Date.now();
    await client.healthCheck();
    const elapsed = Date.now() - start;
    assert(elapsed >= 8, `delay is respected (${elapsed}ms >= 8ms)`);
  } catch (e) {
    console.error(`  ✗ Exception: ${e}`);
    failed++;
  }

  // Test 9: Mock responses match expected structure
  console.log("\nTest: MOCK_RESPONSES have correct types");
  try {
    assertEqual(
      typeof MOCK_RESPONSES.attribution,
      "object",
      "MOCK_RESPONSES.attribution is object"
    );
    assertEqual(
      typeof MOCK_RESPONSES.counterfactual,
      "object",
      "MOCK_RESPONSES.counterfactual is object"
    );
    assertEqual(
      MOCK_RESPONSES.health.status,
      "ok",
      "health mock status is ok"
    );
  } catch (e) {
    console.error(`  ✗ Exception: ${e}`);
    failed++;
  }

  // Summary
  console.log(`\n=== Results: ${passed} passed, ${failed} failed ===\n`);

  if (failed > 0) {
    process.exit(1);
  }
}

// Run tests
runTests().catch((e) => {
  console.error("Test runner failed:", e);
  process.exit(1);
});
