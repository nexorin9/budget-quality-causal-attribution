/**
 * CLI 命令处理器 - TypeScript CLI 参数解析与命令定义
 *
 * 本模块导出各命令的 action 处理器，供 index.ts 的 Commander 使用。
 */

import { runWithOutput } from "./pythonbridge";
import type { OutputFormat } from "./pythonbridge";

/**
 * Attribution 命令处理器
 */
export async function handleAttribution(
  options: {
    outcome?: string;
    method?: string;
    dept?: string;
    treatments?: string;
    output?: string;
  },
  outputFormat: OutputFormat
): Promise<void> {
  await runWithOutput(
    {
      mode: "attribution",
      outcome: options.outcome,
      method: options.method,
      dept: options.dept,
      treatments: options.treatments,
      output: outputFormat,
    },
    outputFormat
  );
}

/**
 * Counterfactual 命令处理器
 */
export async function handleCounterfactual(
  options: {
    treatment?: string;
    value?: string;
    outcome?: string;
    dept?: string;
    output?: string;
  },
  outputFormat: OutputFormat
): Promise<void> {
  await runWithOutput(
    {
      mode: "counterfactual",
      treatment: options.treatment,
      value: options.value,
      outcome: options.outcome,
      dept: options.dept,
      output: outputFormat,
    },
    outputFormat
  );
}

/**
 * Enumerate 命令处理器
 */
export async function handleEnumerate(
  options: {
    outcome?: string;
    treatments?: string;
    dept?: string;
    topK?: string;
    output?: string;
  },
  outputFormat: OutputFormat
): Promise<void> {
  await runWithOutput(
    {
      mode: "enumerate",
      outcome: options.outcome,
      treatments: options.treatments,
      dept: options.dept,
      topK: options.topK,
      output: outputFormat,
    },
    outputFormat
  );
}

/**
 * EWMA 命令处理器
 */
export async function handleEwma(
  options: {
    dept?: string;
    indicator?: string;
    lambda?: string;
    output?: string;
  },
  outputFormat: OutputFormat
): Promise<void> {
  await runWithOutput(
    {
      mode: "ewma",
      dept: options.dept,
      indicator: options.indicator,
      lambda: options.lambda,
      output: outputFormat,
    },
    outputFormat
  );
}

/**
 * DAG 命令处理器
 */
export async function handleDag(
  options: {
    output?: string;
  },
  outputFormat: OutputFormat
): Promise<void> {
  await runWithOutput(
    {
      mode: "dag",
      output: options.output,
    },
    outputFormat
  );
}

/**
 * Sensitivity 命令处理器
 */
export async function handleSensitivity(
  options: {
    outcome?: string;
    method?: string;
    dept?: string;
    output?: string;
  },
  outputFormat: OutputFormat
): Promise<void> {
  await runWithOutput(
    {
      mode: "sensitivity",
      outcome: options.outcome,
      method: options.method,
      dept: options.dept,
      output: outputFormat,
    },
    outputFormat
  );
}

/**
 * View 命令处理器 - 使用系统命令打开HTML文件
 */
export async function handleView(reportPath: string): Promise<void> {
  const pathModule = await import("path");
  const { spawn } = await import("child_process");

  const filePath = pathModule.resolve(reportPath);
  const opener = process.platform === "win32" ? "cmd" : "open";
  const args =
    process.platform === "win32" ? ["/c", "start", "", filePath] : [filePath];

  try {
    spawn(opener, args, { detached: true, stdio: "ignore" }).unref();
    console.log(`[bqca] Opening: ${filePath}`);
  } catch (err) {
    console.error(`[bqca] Failed to open ${filePath}:`, err);
    process.exit(1);
  }
}
