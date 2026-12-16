"""Windows system-tray app: tray icon, queue window and settings window.

Tk runs on the main thread; the tray icon runs detached; the queue manager
runs on its own thread. The UI refreshes on a timer, so worker threads never
touch Tk directly.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageDraw, ImageFont

from .config import APP_NAME, Settings
from .manager import Manager
from .providers import PROVIDERS

STATE_LABELS = {
    "waiting": "Waiting",
    "uploading": "Uploading",
    "processing": "Upscaling",
    "downloading": "Downloading",
    "done": "Done",
    "failed": "Failed",
}
GPU_LABELS = {
    "unknown": "GPU: checking...",
    "starting": "GPU: starting up (this can take a few minutes)",
    "online": "GPU: online",
    "offline": "GPU: offline. Start it, or turn on auto start in Settings",
    "stopping": "GPU: shutting down",
    "stopped": "GPU: stopped (it starts again when you add clips)",
    "not set up": "GPU: not set up yet. Open Settings",
}


def open_path(path: str | Path) -> None:
    if os.name == "nt":
        os.startfile(str(path))  # type: ignore[attr-defined]
    elif sys.platform == "darwin":
        subprocess.Popen(["open", str(path)])
    else:
        subprocess.Popen(["xdg-open", str(path)])


def make_icon(size: int = 64, busy: bool = False) -> Image.Image:
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    color = (230, 120, 30, 255) if busy else (40, 110, 220, 255)
    d.rounded_rectangle((2, 2, size - 2, size - 2), radius=size // 5, fill=color)
    try:
        font = ImageFont.truetype("arialbd.ttf", size // 2)
    except OSError:
        font = ImageFont.load_default()
    d.text((size / 2, size / 2), "4K", fill="white", font=font, anchor="mm")
    return img


def startup_script() -> Path:
    return (Path(os.environ.get("APPDATA", Path.home())) / "Microsoft" / "Windows" /
            "Start Menu" / "Programs" / "Startup" / f"{APP_NAME}.cmd")


def set_start_with_windows(enabled: bool) -> None:
    if os.name != "nt":
        return
    script = startup_script()
    if enabled:
        exe = sys.executable
        args = "" if getattr(sys, "frozen", False) else " -m upscale4k_tray"
        if exe.lower().endswith("python.exe"):
            exe = exe[:-10] + "pythonw.exe"
        script.write_text(f'@start "" "{exe}"{args}\r\n', encoding="utf-8")
    else:
        script.unlink(missing_ok=True)


class SettingsWindow(tk.Toplevel):
    def __init__(self, app: "TrayApp"):
        super().__init__(app.root)
        self.app = app
        self.title(f"{APP_NAME} settings")
        self.resizable(False, False)
        s = app.manager.settings
        self.vars: dict[str, tk.Variable] = {}
        frm = ttk.Frame(self, padding=12)
        frm.grid(sticky="nsew")
        row = 0

        def section(text: str) -> None:
            nonlocal row
            ttk.Label(frm, text=text, font=("Segoe UI", 10, "bold")).grid(
                row=row, column=0, columnspan=3, sticky="w", pady=(10 if row else 0, 4))
            row += 1

        def entry(label: str, key: str, browse: bool = False, secret: bool = False) -> None:
            nonlocal row
            var = tk.StringVar(value=str(getattr(s, key)))
            self.vars[key] = var
            ttk.Label(frm, text=label).grid(row=row, column=0, sticky="w")
            ttk.Entry(frm, textvariable=var, width=48, show="•" if secret else "").grid(
                row=row, column=1, sticky="we", padx=6)
            if browse:
                ttk.Button(frm, text="Browse...", command=lambda: self._browse(var)).grid(row=row, column=2)
            row += 1

        def choice(label: str, key: str, options: dict[str, str]) -> None:
            nonlocal row
            var = tk.StringVar(value=options.get(getattr(s, key), getattr(s, key)))
            var.options = options  # type: ignore[attr-defined]
            self.vars[key] = var
            ttk.Label(frm, text=label).grid(row=row, column=0, sticky="w")
            ttk.Combobox(frm, textvariable=var, values=list(options.values()),
                         state="readonly", width=45).grid(row=row, column=1, sticky="we", padx=6)
            row += 1

        def check(label: str, key: str) -> None:
            nonlocal row
            var = tk.BooleanVar(value=bool(getattr(s, key)))
            self.vars[key] = var
            ttk.Checkbutton(frm, text=label, variable=var).grid(row=row, column=0, columnspan=3, sticky="w")
            row += 1

        section("Folders")
        entry("Upscale In", "in_dir", browse=True)
        entry("Upscale Out", "out_dir", browse=True)
        check("Move finished originals to Upscale In\\Done", "move_done_originals")

        section("Output")
        choice("Footage", "content", {"live-action": "Live action (SeedVR2, best quality)",
                                      "anime": "Anime / cartoon (Real-ESRGAN, fast)"})
        choice("Resolution", "target", {"4k": "4K (2160p)", "1440p": "1440p", "1080p": "1080p"})
        choice("Format", "fmt", {"mp4-hevc": "MP4, H.265 10-bit (small, high quality)",
                                 "mp4-h264": "MP4, H.264 (plays everywhere)",
                                 "mov-prores": "MOV, ProRes 422 HQ (for editing)"})

        section("Cloud GPU")
        choice("Provider", "provider", {"manual": "My own server (I start and stop it)",
                                        "runpod": "RunPod", "vast": "Vast.ai"})
        entry("Server URL", "server_url")
        entry("Server token", "server_token", secret=True)
        entry("Provider API key", "provider_api_key", secret=True)
        entry("Pod / instance ID", "provider_instance_id")
        check("Start the GPU automatically when clips are waiting", "auto_start")
        check("Shut the GPU down when the queue is empty", "auto_shutdown")
        entry("Minutes to wait before shutting down", "idle_minutes")

        section("App")
        self.startup_var = tk.BooleanVar(value=startup_script().exists())
        ttk.Checkbutton(frm, text="Start with Windows", variable=self.startup_var).grid(
            row=row, column=0, columnspan=3, sticky="w")
        row += 1

        btns = ttk.Frame(frm)
        btns.grid(row=row, column=0, columnspan=3, sticky="e", pady=(12, 0))
        ttk.Button(btns, text="Test connection", command=self._test).pack(side="left", padx=4)
        ttk.Button(btns, text="Cancel", command=self.destroy).pack(side="left", padx=4)
        ttk.Button(btns, text="Save", command=self._save).pack(side="left", padx=4)

    def _browse(self, var: tk.StringVar) -> None:
        d = filedialog.askdirectory(initialdir=var.get() or str(Path.home()), parent=self)
        if d:
            var.set(str(Path(d)))

    def _collect(self) -> Settings:
        s = Settings(**vars(self.app.manager.settings))
        for key, var in self.vars.items():
            val = var.get()
            options = getattr(var, "options", None)
            if options:
                val = next((k for k, v in options.items() if v == val), val)
            if key == "idle_minutes":
                val = max(1, int(val))
            setattr(s, key, val)
        if s.provider not in PROVIDERS:
            s.provider = "manual"
        return s

    def _test(self) -> None:
        from .api import WorkerClient
        from .providers import make_provider

        try:
            s = self._collect()
            info = WorkerClient(make_provider(s).server_url(), s.server_token, timeout=10).health()
        except Exception as exc:  # noqa: BLE001 - show any failure to the user
            messagebox.showerror(APP_NAME, f"Couldn't reach the GPU server.\n\n{exc}", parent=self)
            return
        engines = ", ".join(k for k, v in info.get("engines", {}).items() if v)
        messagebox.showinfo(APP_NAME, f"Connected.\nGPU: {info.get('gpu') or 'none'}\n"
                                      f"Engines: {engines}\nFree disk: {info.get('disk_free_gb')} GB",
                            parent=self)

    def _save(self) -> None:
        try:
            s = self._collect()
        except ValueError:
            messagebox.showerror(APP_NAME, "Minutes must be a whole number.", parent=self)
            return
        s.save()
        self.app.manager.apply_settings(s)
        try:
            set_start_with_windows(self.startup_var.get())
        except OSError:
            pass
        self.destroy()


class QueueWindow(tk.Toplevel):
    COLS = ("name", "status", "progress", "output")

    def __init__(self, app: "TrayApp"):
        super().__init__(app.root)
        self.app = app
        self.title(f"{APP_NAME} queue")
        self.geometry("860x420")
        self.protocol("WM_DELETE_WINDOW", self.withdraw)

        bar = ttk.Frame(self, padding=(8, 8, 8, 0))
        bar.pack(fill="x")
        ttk.Button(bar, text="Add videos...", command=self._add).pack(side="left")
        ttk.Button(bar, text="Open Upscale In", command=lambda: open_path(app.manager.settings.in_dir)).pack(side="left", padx=4)
        ttk.Button(bar, text="Open Upscale Out", command=lambda: open_path(app.manager.settings.out_dir)).pack(side="left")
        ttk.Button(bar, text="Settings", command=app.show_settings).pack(side="right")
        self.pause_btn = ttk.Button(bar, text="Pause", command=self._toggle_pause)
        self.pause_btn.pack(side="right", padx=4)

        self.tree = ttk.Treeview(self, columns=self.COLS, show="headings", selectmode="extended")
        for col, text, width in (("name", "Clip", 260), ("status", "Status", 220),
                                 ("progress", "Progress", 90), ("output", "Saved to", 260)):
            self.tree.heading(col, text=text)
            self.tree.column(col, width=width, anchor="w")
        self.tree.pack(fill="both", expand=True, padx=8, pady=8)
        self.tree.bind("<Double-1>", self._open_selected)

        bottom = ttk.Frame(self, padding=(8, 0, 8, 8))
        bottom.pack(fill="x")
        self.gpu_label = ttk.Label(bottom, text="")
        self.gpu_label.pack(side="left")
        ttk.Button(bottom, text="Clear finished", command=app.manager.clear_finished).pack(side="right")
        ttk.Button(bottom, text="Remove", command=self._remove).pack(side="right", padx=4)
        ttk.Button(bottom, text="Retry", command=self._retry).pack(side="right")
        ttk.Button(bottom, text="Stop GPU now", command=app.manager.stop_gpu_now).pack(side="right", padx=4)
        self.refresh()

    def _selected(self) -> list[str]:
        return list(self.tree.selection())

    def _retry(self) -> None:
        for k in self._selected():
            self.app.manager.retry(k)

    def _remove(self) -> None:
        for k in self._selected():
            self.app.manager.remove(k)

    def _toggle_pause(self) -> None:
        self.app.manager.set_paused(not self.app.manager.paused)

    def _add(self) -> None:
        files = filedialog.askopenfilenames(parent=self, title="Choose videos to upscale",
                                            filetypes=[("Videos", "*.mp4 *.mov *.mkv *.avi *.m4v *.webm *.mts *.m2ts *.wmv *.mpg *.mxf"),
                                                       ("All files", "*.*")])
        in_dir = Path(self.app.manager.settings.in_dir)
        for f in files:
            threading.Thread(target=shutil.copy2, args=(f, in_dir / Path(f).name), daemon=True).start()

    def _open_selected(self, _event=None) -> None:
        for k in self._selected():
            item = self.app.manager.items.get(k)
            if item and item.output and Path(item.output).exists():
                open_path(Path(item.output).parent)
            elif item and item.state == "failed" and item.error:
                messagebox.showerror(APP_NAME, f"{item.name}\n\n{item.error}", parent=self)

    def refresh(self) -> None:
        m = self.app.manager
        items = m.snapshot()
        keys = {i.key for i in items}
        for k in set(self.tree.get_children()) - keys:
            self.tree.delete(k)
        for it in items:
            status = STATE_LABELS.get(it.state, it.state)
            if it.state == "processing" and it.stage not in ("", "upscaling"):
                status = f"Upscaling ({it.stage})"
            if it.error and it.state != "done":
                status += f": {it.error[:80]}"
            prog = f"{it.progress * 100:.0f}%" if it.state in ("uploading", "processing", "downloading") else ""
            out = Path(it.output).name if it.output and it.state == "done" else ""
            vals = (it.name, status, prog, out)
            if self.tree.exists(it.key):
                self.tree.item(it.key, values=vals)
            else:
                self.tree.insert("", "end", iid=it.key, values=vals)
        gpu = GPU_LABELS.get(m.gpu_state, m.gpu_state)
        if m.gpu_state == "online" and m.gpu_info.get("gpu"):
            gpu = f"GPU: online ({m.gpu_info['gpu']})"
        self.gpu_label.config(text=("PAUSED. " if m.paused else "") + gpu)
        self.pause_btn.config(text="Resume" if m.paused else "Pause")


class TrayApp:
    def __init__(self) -> None:
        import pystray

        self.pystray = pystray
        self.root = tk.Tk()
        self.root.withdraw()
        self.root.title(APP_NAME)
        self._dirty = threading.Event()
        self.manager = Manager(Settings.load(), notify=self.notify, on_change=self._dirty.set)
        self.queue_win: QueueWindow | None = None
        self.settings_win: SettingsWindow | None = None
        self.icon = pystray.Icon(APP_NAME, make_icon(), APP_NAME, menu=self._menu())

    def _menu(self):
        item, Menu = self.pystray.MenuItem, self.pystray.Menu
        ui = lambda fn: (lambda *_: self.root.after(0, fn))  # noqa: E731 - run on Tk thread
        return Menu(
            item("Show queue", ui(self.show_queue), default=True),
            item("Open Upscale In", lambda *_: open_path(self.manager.settings.in_dir)),
            item("Open Upscale Out", lambda *_: open_path(self.manager.settings.out_dir)),
            Menu.SEPARATOR,
            item("Pause", lambda *_: self.manager.set_paused(not self.manager.paused),
                 checked=lambda _i: self.manager.paused),
            item("Stop GPU now", lambda *_: self.manager.stop_gpu_now()),
            item("Settings...", ui(self.show_settings)),
            Menu.SEPARATOR,
            item("Quit", ui(self.quit)),
        )

    def notify(self, title: str, message: str) -> None:
        try:
            self.icon.notify(message, title)
        except Exception:  # noqa: BLE001 - notifications are best effort
            pass

    def show_queue(self) -> None:
        if self.queue_win is None or not self.queue_win.winfo_exists():
            self.queue_win = QueueWindow(self)
        self.queue_win.deiconify()
        self.queue_win.lift()
        self.queue_win.focus_force()

    def show_settings(self) -> None:
        if self.settings_win is None or not self.settings_win.winfo_exists():
            self.settings_win = SettingsWindow(self)
        self.settings_win.deiconify()
        self.settings_win.lift()

    def _tick(self) -> None:
        if self._dirty.is_set():
            self._dirty.clear()
            if self.queue_win is not None and self.queue_win.winfo_exists():
                self.queue_win.refresh()
            busy = any(i.state in ("uploading", "processing", "downloading") for i in self.manager.items.values())
            self.icon.icon = make_icon(busy=busy)
            active = sum(1 for i in self.manager.items.values() if i.state not in ("done", "failed"))
            self.icon.title = f"{APP_NAME}: {active} clip(s) in queue" if active else APP_NAME
        self.root.after(500, self._tick)

    def quit(self) -> None:
        self.manager.shutdown()
        self.icon.stop()
        self.root.destroy()

    def run(self) -> None:
        self.manager.start()
        self.icon.run_detached()
        first_run = not self.manager.settings.server_token
        if first_run:
            self.root.after(300, self.show_settings)
        self.root.after(500, self._tick)
        self.root.mainloop()


def main() -> None:
    TrayApp().run()
