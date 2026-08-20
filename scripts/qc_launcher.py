#!/usr/bin/env python3
"""Small Tkinter launcher for the raw tactile QC viewer."""

from __future__ import annotations

import os
import queue
import subprocess
import sys
import threading
import tkinter as tk
import webbrowser
from pathlib import Path
from tkinter import filedialog, messagebox, ttk


ROOT_DIR = Path(__file__).resolve().parents[1]
VIEWER = ROOT_DIR / "scripts" / "view_raw_data.py"


class Launcher(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("Raw Tactile QC Viewer")
        self.geometry("760x500")
        self.minsize(680, 420)

        self.process: subprocess.Popen[str] | None = None
        self.log_queue: queue.Queue[str] = queue.Queue()
        self.url: str | None = None

        self.data_var = tk.StringVar()
        self.port_var = tk.StringVar(value="7800")
        self.auto_port_var = tk.BooleanVar(value=False)
        self.status_var = tk.StringVar(value="未启动")

        self.create_widgets()
        self.after(100, self.drain_log_queue)
        self.protocol("WM_DELETE_WINDOW", self.on_close)

    def create_widgets(self) -> None:
        outer = ttk.Frame(self, padding=14)
        outer.pack(fill=tk.BOTH, expand=True)

        path_row = ttk.Frame(outer)
        path_row.pack(fill=tk.X)
        ttk.Label(path_row, text="数据路径").pack(side=tk.LEFT)
        ttk.Entry(path_row, textvariable=self.data_var).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=8)
        ttk.Button(path_row, text="选择", command=self.choose_dir).pack(side=tk.LEFT)

        hint = ttk.Label(
            outer,
            text=r"例如：\\10.6.122.249\daimon-share\daimon_tele\daimon_tele\data",
            foreground="#555555",
        )
        hint.pack(fill=tk.X, pady=(4, 12))

        options = ttk.Frame(outer)
        options.pack(fill=tk.X)
        ttk.Label(options, text="端口").pack(side=tk.LEFT)
        self.port_entry = ttk.Entry(options, textvariable=self.port_var, width=8)
        self.port_entry.pack(side=tk.LEFT, padx=(8, 14))
        ttk.Checkbutton(options, text="自动选择端口", variable=self.auto_port_var, command=self.sync_port_state).pack(side=tk.LEFT)
        ttk.Label(options, textvariable=self.status_var, foreground="#1769aa").pack(side=tk.RIGHT)

        buttons = ttk.Frame(outer)
        buttons.pack(fill=tk.X, pady=12)
        self.start_button = ttk.Button(buttons, text="启动", command=self.start_server)
        self.start_button.pack(side=tk.LEFT)
        self.stop_button = ttk.Button(buttons, text="停止", command=self.stop_server, state=tk.DISABLED)
        self.stop_button.pack(side=tk.LEFT, padx=8)
        ttk.Button(buttons, text="打开浏览器", command=self.open_browser).pack(side=tk.LEFT)
        ttk.Button(buttons, text="清空日志", command=self.clear_log).pack(side=tk.RIGHT)

        self.log = tk.Text(outer, height=18, wrap=tk.WORD, state=tk.DISABLED)
        self.log.pack(fill=tk.BOTH, expand=True)

    def choose_dir(self) -> None:
        selected = filedialog.askdirectory(title="选择包含 episode_* 的数据目录")
        if selected:
            self.data_var.set(selected)

    def sync_port_state(self) -> None:
        if self.auto_port_var.get():
            self.port_entry.configure(state=tk.DISABLED)
        else:
            self.port_entry.configure(state=tk.NORMAL)

    def append_log(self, text: str) -> None:
        self.log.configure(state=tk.NORMAL)
        self.log.insert(tk.END, text)
        self.log.see(tk.END)
        self.log.configure(state=tk.DISABLED)

    def clear_log(self) -> None:
        self.log.configure(state=tk.NORMAL)
        self.log.delete("1.0", tk.END)
        self.log.configure(state=tk.DISABLED)

    def validate(self) -> tuple[Path, int] | None:
        data = self.data_var.get().strip().strip('"')
        if not data:
            messagebox.showerror("错误", "请输入或选择数据路径。")
            return None
        data_path = Path(data)
        if not data_path.exists():
            messagebox.showerror("错误", f"数据路径不存在：\n{data_path}")
            return None
        if self.auto_port_var.get():
            return data_path, 0
        try:
            port = int(self.port_var.get())
        except ValueError:
            messagebox.showerror("错误", "端口必须是数字。")
            return None
        if port < 0 or port > 65535:
            messagebox.showerror("错误", "端口范围必须是 0-65535。")
            return None
        return data_path, port

    def start_server(self) -> None:
        if self.process is not None and self.process.poll() is None:
            messagebox.showinfo("提示", "服务已经在运行。")
            return
        validated = self.validate()
        if validated is None:
            return
        data_path, port = validated
        cmd = [
            sys.executable,
            str(VIEWER),
            "--data",
            str(data_path),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--open-browser",
        ]
        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        try:
            self.process = subprocess.Popen(
                cmd,
                cwd=str(ROOT_DIR),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=env,
            )
        except OSError as exc:
            messagebox.showerror("启动失败", str(exc))
            return
        self.url = None
        self.status_var.set("运行中")
        self.start_button.configure(state=tk.DISABLED)
        self.stop_button.configure(state=tk.NORMAL)
        self.append_log("\n启动命令： " + " ".join(cmd) + "\n")
        threading.Thread(target=self.read_process_output, daemon=True).start()

    def read_process_output(self) -> None:
        assert self.process is not None
        assert self.process.stdout is not None
        for line in self.process.stdout:
            self.log_queue.put(line)
        code = self.process.wait()
        self.log_queue.put(f"\n服务已退出，退出码：{code}\n")
        self.log_queue.put("__PROCESS_EXITED__")

    def drain_log_queue(self) -> None:
        while True:
            try:
                line = self.log_queue.get_nowait()
            except queue.Empty:
                break
            if line == "__PROCESS_EXITED__":
                self.process = None
                self.status_var.set("已停止")
                self.start_button.configure(state=tk.NORMAL)
                self.stop_button.configure(state=tk.DISABLED)
                continue
            if line.startswith("viewer: "):
                self.url = line.split("viewer: ", 1)[1].strip()
            self.append_log(line)
        self.after(100, self.drain_log_queue)

    def open_browser(self) -> None:
        if self.url:
            webbrowser.open(self.url)
            return
        port = "7800" if self.auto_port_var.get() else self.port_var.get().strip()
        if port:
            webbrowser.open(f"http://127.0.0.1:{port}")

    def stop_server(self) -> None:
        if self.process is None or self.process.poll() is not None:
            return
        self.process.terminate()
        self.status_var.set("正在停止")

    def on_close(self) -> None:
        if self.process is not None and self.process.poll() is None:
            if not messagebox.askyesno("退出", "服务仍在运行，是否停止并退出？"):
                return
            self.stop_server()
        self.destroy()


def main() -> None:
    app = Launcher()
    app.mainloop()


if __name__ == "__main__":
    main()
