/**
 * Python Bridge - spawn Python subprocess for budget-quality-causal-attribution
 *
 * Runs Python main.py with appropriate arguments and captures output.
 */

import { spawn } from "child_process";

/** Result from a Python bridge call */
export interface PythonResult {
  success: boolean;
  stdout: string;
  stderr: string;
  exitCode: number;
}

/** Output format from Python side */
export type OutputFormat = "cli" | "json" | "html" | "dot" | "svg";

/**
 * Detect the project root directory (budget-quality-causal-attribution/).
 * Resolves from this file: src/ts/src/pythonbridge.ts
 * Up 3 levels: src/ts/src -> src/ts -> budget-quality-causal-attribution
 */
function detectProjectRoot(): string {
  // Use require to get __dirname in CommonJS context
  // eslint-disable-next-line @typescript-eslint/no-var-requires
  const path = require("path");
  return path.resolve(__dirname, "..", "..", "..");
}

/**
 * Build the Python command arguments based on the analysis mode.
 */
function buildPythonArgs(options: Record<string, unknown>): string[] {
  const args: string[] = [];

  if (options.mode === "attribution") {
    if (options.outcome) args.push("--outcome", String(options.outcome));
    if (options.method) args.push("--method", String(options.method));
    if (options.dept) args.push("--dept", String(options.dept));
    if (options.treatments) args.push("--treatments", String(options.treatments));
    if (options.output) args.push("--output", String(options.output));
    return args;
  }

  if (options.mode === "counterfactual") {
    args.push("--counterfactual");
    if (options.treatment) args.push("--treatment", String(options.treatment));
    if (options.value) args.push("--value", String(options.value));
    if (options.outcome) args.push("--outcome", String(options.outcome));
    if (options.dept) args.push("--dept", String(options.dept));
    if (options.output) args.push("--output", String(options.output));
    return args;
  }

  if (options.mode === "enumerate") {
    args.push("--enumerate");
    if (options.outcome) args.push("--outcome", String(options.outcome));
    if (options.treatments) args.push("--treatments", String(options.treatments));
    if (options.dept) args.push("--dept", String(options.dept));
    if (options.topK) args.push("--top-k", String(options.topK));
    if (options.output) args.push("--output", String(options.output));
    return args;
  }

  if (options.mode === "ewma") {
    args.push("--ewma");
    if (options.dept) args.push("--dept", String(options.dept));
    if (options.indicator) args.push("--indicator", String(options.indicator));
    if (options.lambda) args.push("--lambda", String(options.lambda));
    if (options.output) args.push("--output", String(options.output));
    return args;
  }

  if (options.mode === "dag") {
    args.push("--dag");
    if (options.output) args.push("--output", String(options.output));
    if (options.outputPath) args.push("--html-path", String(options.outputPath));
    return args;
  }

  if (options.mode === "sensitivity") {
    args.push("--sensitivity");
    if (options.outcome) args.push("--outcome", String(options.outcome));
    if (options.method) args.push("--method", String(options.method));
    if (options.dept) args.push("--dept", String(options.dept));
    if (options.output) args.push("--output", String(options.output));
    return args;
  }

  if (options.outcome) args.push("--outcome", String(options.outcome));
  if (options.output) args.push("--output", String(options.output));

  return args;
}

/**
 * Spawn Python and run the analysis.
 */
export async function runPythonAnalysis(
  options: Record<string, unknown>
): Promise<PythonResult> {
  return new Promise((resolve) => {
    // eslint-disable-next-line @typescript-eslint/no-var-requires
    const path = require("path");
    const projectRoot = detectProjectRoot();
    const pythonDir = path.resolve(projectRoot, "src", "python");
    const pythonScript = path.resolve(pythonDir, "main.py");
    const args = buildPythonArgs(options);

    // Use python on Windows, python3 on Unix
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

    child.on("close", (code) => {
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
}

/**
 * Run Python analysis and output result to console.
 */
export async function runWithOutput(
  options: Record<string, unknown>,
  outputFormat: OutputFormat = "cli"
): Promise<void> {
  const result = await runPythonAnalysis(options);

  if (!result.success && result.stdout === "") {
    console.error("[bqca] Python error:");
    if (result.stderr) {
      console.error(result.stderr.trim());
    } else {
      console.error(`Exit code: ${result.exitCode}`);
    }
    return;
  }

  if (result.stdout) {
    process.stdout.write(result.stdout);
  }

  if (result.stderr && result.stderr.trim()) {
    console.error("[bqca] Warning:", result.stderr.trim());
  }

  if (!result.success) {
    process.exit(result.exitCode);
  }
}
