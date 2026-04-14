/**
 * JSON Exporter - Export analysis results to structured JSON files for BI tools
 *
 * Captures output from Python backend and writes to specified directory.
 */

import { runPythonAnalysis, PythonResult } from "./pythonbridge";
import * as fs from "fs";
import * as path from "path";

export interface ExportOptions {
  type: "attribution" | "counterfactual" | "ewma" | "enumerate" | "sensitivity";
  format: "json";
  outputDir: string;
  outcome?: string;
  dept?: string;
  treatment?: string;
  value?: string;
  method?: string;
  indicator?: string;
  lambda?: string;
  treatments?: string;
  topK?: string;
}

/**
 * Convert mode name to CLI argument flag
 */
function getModeFlag(type: ExportOptions["type"]): string {
  switch (type) {
    case "counterfactual":
      return "--counterfactual";
    case "ewma":
      return "--ewma";
    case "enumerate":
      return "--enumerate";
    case "sensitivity":
      return "--sensitivity";
    case "attribution":
    default:
      return "";
  }
}

/**
 * Get the filename prefix based on export type
 */
function getFilePrefix(type: ExportOptions["type"]): string {
  switch (type) {
    case "counterfactual":
      return "counterfactual";
    case "ewma":
      return "ewma";
    case "enumerate":
      return "enumerate";
    case "sensitivity":
      return "sensitivity";
    case "attribution":
    default:
      return "attribution";
  }
}

/**
 * Export analysis results to a JSON file.
 *
 * @param options Export options
 * @returns Path to the exported JSON file
 */
export async function exportToJson(options: ExportOptions): Promise<string> {
  // Build Python arguments
  const args: string[] = [];

  // Add mode flag if needed
  const modeFlag = getModeFlag(options.type);
  if (modeFlag) {
    args.push(modeFlag);
  }

  // Add outcome if specified
  if (options.outcome) {
    args.push("--outcome", options.outcome);
  }

  // Add department
  if (options.dept) {
    args.push("--dept", options.dept);
  }

  // Add treatment (for counterfactual)
  if (options.treatment) {
    args.push("--treatment", options.treatment);
  }

  // Add value (for counterfactual)
  if (options.value) {
    args.push("--value", options.value);
  }

  // Add method (for attribution/sensitivity)
  if (options.method) {
    args.push("--method", options.method);
  }

  // Add indicator (for ewma)
  if (options.indicator) {
    args.push("--indicator", options.indicator);
  }

  // Add lambda (for ewma)
  if (options.lambda) {
    args.push("--lambda", options.lambda);
  }

  // Add treatments list (for enumerate)
  if (options.treatments) {
    args.push("--treatments", options.treatments);
  }

  // Add top-k (for enumerate)
  if (options.topK) {
    args.push("--top-k", options.topK);
  }

  // Always output JSON format
  args.push("--output", "json");

  // Run Python analysis and capture result
  const result: PythonResult = await new Promise((resolve) => {
    // eslint-disable-next-line @typescript-eslint/no-var-requires
    const pathModule = require("path");
    const projectRoot = pathModule.resolve(__dirname, "..", "..", "..");
    const pythonDir = pathModule.resolve(projectRoot, "src", "python");
    const pythonScript = pathModule.resolve(pythonDir, "main.py");

    const { spawn } = require("child_process");
    const pythonExe = process.platform === "win32" ? "python" : "python3";

    const child = spawn(pythonExe, [pythonScript, ...args], {
      cwd: pythonDir,
    });

    let stdout = "";
    let stderr = "";

    child.stdout?.on("data", (chunk: Buffer) => {
      stdout += chunk.toString();
    });

    child.stderr?.on("data", (chunk: Buffer) => {
      stderr += chunk.toString();
    });

    child.on("close", (code: number | null) => {
      resolve({
        success: code === 0,
        stdout,
        stderr,
        exitCode: code ?? -1,
      });
    });

    child.on("error", (err: Error) => {
      resolve({
        success: false,
        stdout: "",
        stderr: `Failed to start Python: ${err.message}`,
        exitCode: -1,
      });
    });
  });

  // Ensure output directory exists
  const outputDir = path.resolve(options.outputDir);
  fs.mkdirSync(outputDir, { recursive: true });

  // Generate filename with timestamp
  const timestamp = Date.now();
  const prefix = getFilePrefix(options.type);
  const filename = `bqca_${prefix}_${timestamp}.json`;
  const outputPath = path.join(outputDir, filename);

  if (!result.success) {
    // Write error to file instead of crashing
    const errorResult = {
      success: false,
      error: result.stderr || `Python exited with code ${result.exitCode}`,
      mode: options.type,
      timestamp: new Date().toISOString(),
    };
    fs.writeFileSync(outputPath, JSON.stringify(errorResult, null, 2), "utf-8");
    console.error(`[bqca] Export completed with errors: ${outputPath}`);
    return outputPath;
  }

  // Parse stdout to check if it's valid JSON
  let jsonContent: string;
  try {
    // Try to parse and re-stringify to validate JSON
    const parsed = JSON.parse(result.stdout);
    jsonContent = JSON.stringify(parsed, null, 2);
  } catch {
    // If stdout is not valid JSON, wrap it
    jsonContent = result.stdout;
  }

  // Write to file
  fs.writeFileSync(outputPath, jsonContent, "utf-8");
  console.log(`[bqca] Exported ${options.type} results to: ${outputPath}`);

  return outputPath;
}

/**
 * Parse export options from CLI arguments
 */
export function parseExportOptions(
  format: string,
  output: string,
  type: string,
  outcome: string,
  dept: string,
  treatment?: string,
  value?: string,
  method?: string,
  indicator?: string,
  lambda?: string,
  treatments?: string,
  topK?: string
): ExportOptions {
  return {
    format: format as "json",
    outputDir: output,
    type: type as ExportOptions["type"],
    outcome,
    dept,
    treatment,
    value,
    method,
    indicator,
    lambda,
    treatments,
    topK,
  };
}

/**
 * Register the export command with Commander
 */
export async function handleExport(
  options: {
    format: string;
    output: string;
    type: string;
    outcome: string;
    dept: string;
    treatment?: string;
    value?: string;
    method?: string;
    indicator?: string;
    lambda?: string;
    treatments?: string;
    topK?: string;
  }
): Promise<void> {
  const exportOptions = parseExportOptions(
    options.format,
    options.output,
    options.type,
    options.outcome,
    options.dept,
    options.treatment,
    options.value,
    options.method,
    options.indicator,
    options.lambda,
    options.treatments,
    options.topK
  );

  try {
    await exportToJson(exportOptions);
  } catch (err) {
    console.error("[bqca] Export failed:", err);
    process.exit(1);
  }
}
