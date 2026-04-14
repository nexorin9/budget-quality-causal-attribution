#!/usr/bin/env node
/**
 * 预算-质量因果归因反事实系统 - TypeScript CLI
 *
 * 主入口：支持 attribution / counterfactual / ewma / dag / sensitivity / view 命令
 */

import { Command } from "commander";
import { runWithOutput } from "./pythonbridge";

const program = new Command();

program
  .name("bqca")
  .description("预算-质量因果归因反事实系统 CLI")
  .version("1.0.0");

// attribution 命令
program
  .command("attribution")
  .description("执行归因分析")
  .option("--outcome <name>", "结果变量名称（DAG节点名，如 avg_cost_per_case）", "avg_cost_per_case")
  .option("--method <method>", "归因方法 (path_analysis/counterfactual/variance_decomposition)", "path_analysis")
  .option("--dept <dept>", "科室名称（默认 all）", "all")
  .option("--treatments <list>", "逗号分隔的治疗变量列表")
  .option("--output <format>", "输出格式 (cli/json/html)", "cli")
  .action(async (options) => {
    await runWithOutput(
      {
        mode: "attribution",
        outcome: options.outcome,
        method: options.method,
        dept: options.dept,
        treatments: options.treatments,
        output: options.output,
      },
      options.output
    );
  });

// counterfactual 命令
program
  .command("counterfactual")
  .description("执行反事实推断（单变量）")
  .option("--treatment <name>", "处理变量名称", "surgery_volume")
  .option("--value <val>", "处理值变化（如 +10%%、-5%%）", "+10%")
  .option("--outcome <name>", "结果变量名称", "his_avg_cost_per_case")
  .option("--dept <dept>", "科室名称（默认 all）", "all")
  .option("--output <format>", "输出格式 (cli/json)", "cli")
  .action(async (options) => {
    await runWithOutput(
      {
        mode: "counterfactual",
        treatment: options.treatment,
        value: options.value,
        outcome: options.outcome,
        dept: options.dept,
        output: options.output,
      },
      options.output
    );
  });

// enumerate 命令
program
  .command("enumerate")
  .description("枚举所有反事实场景")
  .option("--outcome <name>", "结果变量名称", "his_avg_cost_per_case")
  .option("--treatments <list>", "逗号分隔的治疗变量列表")
  .option("--dept <dept>", "科室名称（默认 all）", "all")
  .option("--top-k <n>", "仅返回前k个最显著结果")
  .option("--output <format>", "输出格式 (cli/json)", "cli")
  .action(async (options) => {
    await runWithOutput(
      {
        mode: "enumerate",
        outcome: options.outcome,
        treatments: options.treatments,
        dept: options.dept,
        topK: options.topK,
        output: options.output,
      },
      options.output
    );
  });

// ewma 命令
program
  .command("ewma")
  .description("生成EWMA控制图")
  .option("--dept <dept>", "科室名称或ID", "D001")
  .option("--indicator <name>", "指标名称（统一数据列名，含前缀如 his_avg_cost_per_case）", "his_avg_cost_per_case")
  .option("--lambda <n>", "EWMA平滑参数 λ", "0.3")
  .option("--output <format>", "输出格式 (cli/json/html)", "cli")
  .action(async (options) => {
    await runWithOutput(
      {
        mode: "ewma",
        dept: options.dept,
        indicator: options.indicator,
        lambda: options.lambda,
        output: options.output,
      },
      options.output
    );
  });

// dag 命令
program
  .command("dag")
  .description("生成或导出因果DAG")
  .option("--format <format>", "输出格式 (dot/svg)", "svg")
  .option("--path <path>", "输出文件路径", "dag.svg")
  .action(async (options) => {
    await runWithOutput(
      {
        mode: "dag",
        output: options.format,
        outputPath: options.path,
      },
      options.format === "dot" ? "cli" : "svg"
    );
  });

// sensitivity 命令
program
  .command("sensitivity")
  .description("执行敏感性分析")
  .option("--outcome <name>", "结果变量名称", "his_avg_cost_per_case")
  .option("--method <method>", "敏感性分析方法", "iv")
  .option("--dept <dept>", "科室名称（默认 all）", "all")
  .option("--output <format>", "输出格式 (cli/json)", "cli")
  .action(async (options) => {
    await runWithOutput(
      {
        mode: "sensitivity",
        outcome: options.outcome,
        method: options.method,
        dept: options.dept,
        output: options.output,
      },
      options.output
    );
  });

// view 命令
program
  .command("view")
  .description("打开HTML报告")
  .requiredOption("--report <path>", "报告文件路径")
  .action(async (options) => {
    const pathModule = await import("path");
    const { spawn } = await import("child_process");

    const filePath = pathModule.resolve(options.report);
    const opener = process.platform === "win32" ? "cmd" : "open";
    const args = process.platform === "win32" ? ["/c", "start", "", filePath] : [filePath];

    try {
      spawn(opener, args, { detached: true, stdio: "ignore" }).unref();
      console.log(`[bqca] Opening: ${filePath}`);
    } catch (err) {
      console.error(`[bqca] Failed to open ${filePath}:`, err);
      process.exit(1);
    }
  });

// export 命令
import { handleExport } from "./json_exporter";

program
  .command("export")
  .description("导出结果为结构化JSON")
  .option("--format <format>", "导出格式", "json")
  .option("--output <path>", "输出目录", "results/")
  .option("--type <type>", "导出类型 (attribution/counterfactual/ewma/enumerate/sensitivity)", "attribution")
  .option("--outcome <name>", "结果变量名称", "avg_cost_per_case")
  .option("--dept <dept>", "科室名称（默认 all）", "all")
  .option("--treatment <name>", "处理变量名称（用于反事实）")
  .option("--value <val>", "处理值变化（如 +10%%）")
  .option("--method <method>", "归因方法")
  .option("--indicator <name>", "指标名称（用于EWMA）")
  .option("--lambda <n>", "EWMA平滑参数 λ")
  .option("--treatments <list>", "逗号分隔的治疗变量列表")
  .option("--top-k <n>", "仅返回前k个最显著结果")
  .action(async (options) => {
    await handleExport({
      format: options.format,
      output: options.output,
      type: options.type,
      outcome: options.outcome,
      dept: options.dept,
      treatment: options.treatment,
      value: options.value,
      method: options.method,
      indicator: options.indicator,
      lambda: options.lambda,
      treatments: options.treatments,
      topK: options.topK,
    });
  });

program.parse(process.argv);
