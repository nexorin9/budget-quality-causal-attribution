/**
 * HTML 报告查看器 - 使用系统命令打开默认浏览器
 *
 * 导出 handleView 函数供 CLI 使用。
 */

import { spawn } from "child_process";
import * as path from "path";

/**
 * 使用系统默认程序打开 HTML 报告文件
 * @param reportPath - HTML 报告文件的绝对或相对路径
 */
export async function handleView(reportPath: string): Promise<void> {
  const filePath = path.resolve(reportPath);

  // 检查文件是否存在
  const fs = await import("fs");
  if (!fs.existsSync(filePath)) {
    console.error(`[bqca] 报告文件不存在: ${filePath}`);
    process.exit(1);
  }

  // 根据操作系统选择打开命令
  // Windows: cmd /c start "" "path"
  // macOS: open "path"
  // Linux: xdg-open "path"
  let opener: string;
  let args: string[];

  if (process.platform === "win32") {
    opener = "cmd";
    args = ["/c", "start", "", filePath];
  } else if (process.platform === "darwin") {
    opener = "open";
    args = [filePath];
  } else {
    opener = "xdg-open";
    args = [filePath];
  }

  try {
    // 使用 detached: true 和 stdio: 'ignore' 使子进程独立于父进程
    spawn(opener, args, { detached: true, stdio: "ignore" }).unref();
    console.log(`[bqca] 正在打开报告: ${filePath}`);
  } catch (err) {
    console.error(`[bqca] 无法打开报告文件:`, err);
    process.exit(1);
  }
}

/**
 * 注册 view 命令到 Commander 程序
 * 用于在 index.ts 中调用
 */
export function registerViewCommand(program: {
  command: (name: string) => {
    description: (desc: string) => {
      requiredOption: (opt: string, desc: string) => {
        action: (fn: (options: { report: string }) => Promise<void>) => void;
      };
    };
  };
}): void {
  program
    .command("view")
    .description("打开 HTML 报告")
    .requiredOption("--report <path>", "报告文件路径")
    .action(async (options: { report: string }) => {
      await handleView(options.report);
    });
}
