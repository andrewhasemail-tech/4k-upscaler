"""Windows system-tray app: tray icon, main window and settings.

Built with customtkinter (modern dark/light look that follows Windows) and
tkinterdnd2 for drag and drop. Tk runs on the main thread, the tray icon runs
detached, and the queue manager runs on its own thread. The UI refreshes on a
timer, so worker threads never touch Tk directly.
"""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from tkinter import filedialog

import customtkinter as ctk
from PIL import Image, ImageDraw, ImageFont

from .config import APP_NAME, Settings
from .manager import Item, Manager

try:  # drag and drop is optional; the drop zone still works as a click target
    from tkinterdnd2 import DND_FILES, TkinterDnD
except Exception:  # noqa: BLE001 - missing native tkdnd library
    TkinterDnD = None
    DND_FILES = None

ACCENT = ("#2563eb", "#3b82f6")
ACCENT_HOVER = ("#1d4ed8", "#2563eb")
CARD = ("#ffffff", "#1f2430")
BG = ("#f3f5f9", "#151922")
MUTED = ("#64748b", "#94a3b8")
BORDER = ("#dbe1ea", "#2c3342")
GREEN = ("#16a34a", "#22c55e")
RED = ("#dc2626", "#f87171")
AMBER = ("#d97706", "#fbbf24")

CONTENT = {"live-action": "Live action", "anime": "Anime"}
TARGETS = {"4k": "4K", "1440p": "1440p", "1080p": "1080p"}
FORMATS = {"mp4-hevc": "MP4 (H.265)", "mp4-h264": "MP4 (H.264)", "mov-prores": "ProRes MOV"}
PROVIDERS = {"runpod": "RunPod", "vast": "Vast.ai", "manual": "My own server"}

GPU_TEXT = {
    "unknown": ("Checking GPU...", MUTED),
    "starting": ("GPU starting up", AMBER),
    "online": ("GPU online", GREEN),
    "offline": ("GPU offline", RED),
    "stopping": ("GPU shutting down", AMBER),
    "stopped": ("GPU asleep, wakes when you add clips", MUTED),
    "not set up": ("GPU not connected yet", RED),
}
# RunPod: a fresh GPU is rented for each batch and deleted afterwards.
RENTED_GPU_TEXT = {
    "starting": ("Renting a GPU and setting it up (5 to 15 min)", AMBER),
    "stopping": ("Deleting the rented GPU", AMBER),
    "stopped": ("No GPU rented. One is rented when you add clips", MUTED),
    "not set up": ("Add your RunPod API key in Settings", RED),
}


def open_path(path: str | Path) -> None:
    if os.name == "nt":
        os.startfile(str(path))  # type: ignore[attr-defined]
    elif sys.platform == "darwin":
        subprocess.Popen(["open", str(path)])
    else:
        subprocess.Popen(["xdg-open", str(path)])


def reveal(path: str | Path) -> None:
    """Open the folder and select the file, where the OS supports it."""
    if os.name == "nt":
        subprocess.Popen(["explorer", "/select,", str(path)])
    else:
        open_path(Path(path).parent)


def make_icon(size: int = 64, busy: bool = False) -> Image.Image:
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    color = (234, 138, 20, 255) if busy else (37, 99, 235, 255)
    d.rounded_rectangle((2, 2, size - 2, size - 2), radius=size // 4, fill=color)
    font = None
    for name in ("segoeuib.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf"):
        try:
            font = ImageFont.truetype(name, int(size * 0.42))
            break
        except OSError:
            continue
    if font is None:
        font = ImageFont.load_default(size=int(size * 0.42))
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


def fmt_duration(seconds: float) -> str:
    seconds = int(max(0, seconds))
    if seconds < 60:
        return "under a minute"
    m = seconds // 60
    if m < 60:
        return f"about {m} min"
    return f"about {m // 60} h {m % 60:02d} min"


def fmt_size(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit in ("B", "KB") else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} GB"


def describe(it: Item) -> tuple[str, tuple[str, str]]:
    """Plain-words status line and its colour."""
    left = ""
    if 0.02 < it.progress < 1 and it.state in ("uploading", "processing", "downloading"):
        elapsed = time.time() - it.state_since
        left = f" · {fmt_duration(elapsed * (1 - it.progress) / it.progress)} left"
    pct = f"{it.progress * 100:.0f}%"
    if it.state == "waiting":
        return ("Waiting for the GPU" if not it.error else it.error), MUTED
    if it.state == "uploading":
        return f"Uploading {pct}{left}", ACCENT
    if it.state == "processing":
        if it.stage in ("queued", "queued on GPU", "starting"):
            return "In line on the GPU", MUTED
        if it.stage == "encoding":
            return "Finishing up", ACCENT
        return f"Upscaling {pct}{left}", ACCENT
    if it.state == "downloading":
        return f"Downloading {pct}{left}", ACCENT
    if it.state == "done":
        return f"Done · saved as {Path(it.output).name if it.output else ''}", GREEN
    first = (it.error or "Unknown error").strip().splitlines()[0]
    return f"Failed · {first[:90]}", RED


def bar_value(it: Item) -> float:
    """The bar follows the current step, so it matches the percentage in the text."""
    if it.state in ("uploading", "processing", "downloading"):
        return it.progress
    return 1.0 if it.state == "done" else 0.0


class ClipCard(ctk.CTkFrame):
    def __init__(self, master, app: "TrayApp", key: str):
        super().__init__(master, fg_color=CARD, corner_radius=12, border_width=1, border_color=BORDER)
        self.app, self.key = app, key
        self.grid_columnconfigure(1, weight=1)
        self.badge = ctk.CTkLabel(self, text="", width=44, height=44, corner_radius=10,
                                  fg_color=("#e8eefc", "#243049"), text_color=ACCENT,
                                  font=ctk.CTkFont(size=13, weight="bold"))
        self.badge.grid(row=0, column=0, rowspan=2, padx=(12, 10), pady=12)
        self.name = ctk.CTkLabel(self, text="", anchor="w", font=ctk.CTkFont(size=14, weight="bold"))
        self.name.grid(row=0, column=1, sticky="ew", pady=(10, 0))
        self.status = ctk.CTkLabel(self, text="", anchor="w", font=ctk.CTkFont(size=12))
        self.status.grid(row=1, column=1, sticky="ew", pady=(0, 2))
        self.bar = ctk.CTkProgressBar(self, height=6, corner_radius=3, progress_color=ACCENT)
        self.bar.grid(row=2, column=0, columnspan=3, sticky="ew", padx=12, pady=(0, 12))
        self.actions = ctk.CTkFrame(self, fg_color="transparent", width=1, height=1)
        self.actions.grid(row=0, column=2, rowspan=2, padx=12)
        self._shown: tuple | None = None

    def _button(self, text: str, cmd, primary: bool = False) -> None:
        ctk.CTkButton(self.actions, text=text, width=84, height=30, corner_radius=8, command=cmd,
                      fg_color=ACCENT if primary else "transparent",
                      hover_color=ACCENT_HOVER if primary else ("#e2e8f0", "#2a3140"),
                      text_color=("white", "white") if primary else (("#1e293b", "#e2e8f0")),
                      border_width=0 if primary else 1, border_color=BORDER).pack(side="left", padx=3)

    def update_item(self, it: Item) -> None:
        text, color = describe(it)
        self.name.configure(text=it.name)
        self.status.configure(text=text, text_color=color)
        self.badge.configure(text=Path(it.source).suffix.upper().lstrip(".")[:4] or "VID")
        self.bar.set(bar_value(it))
        self.bar.configure(progress_color=GREEN if it.state == "done" else RED if it.state == "failed" else ACCENT)
        if it.state in ("done", "failed"):
            self.bar.grid_remove()
        else:
            self.bar.grid()
        shown = (it.state,)
        if shown == self._shown:
            return
        self._shown = shown
        for w in self.actions.winfo_children():
            w.destroy()
        m = self.app.manager
        if it.state == "done" and it.output:
            self._button("Play", lambda: open_path(it.output), primary=True)
            self._button("Show", lambda: reveal(it.output))
        elif it.state == "failed":
            self._button("Retry", lambda: m.retry(self.key), primary=True)
            self._button("Details", lambda: self.app.show_error(it))
            self._button("Remove", lambda: m.remove(self.key))
        elif it.state == "waiting":
            self._button("Remove", lambda: m.remove(self.key))


class DropZone(ctk.CTkFrame):
    def __init__(self, master, app: "TrayApp"):
        super().__init__(master, fg_color=("#eef3fe", "#1a2233"), corner_radius=16,
                         border_width=2, border_color=("#bfd0f7", "#2f4166"), height=130)
        self.app = app
        self.grid_propagate(False)
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure((0, 3), weight=1)
        self.icon = ctk.CTkLabel(self, text="⬆", font=ctk.CTkFont(size=28), text_color=ACCENT)
        self.icon.grid(row=1, column=0)
        self.title = ctk.CTkLabel(self, text="Drop videos or folders here",
                                  font=ctk.CTkFont(size=16, weight="bold"))
        self.title.grid(row=2, column=0)
        self.sub = ctk.CTkLabel(self, text="or click to choose files. They'll be upscaled and saved to your output folder.",
                                font=ctk.CTkFont(size=12), text_color=MUTED)
        self.sub.grid(row=3, column=0, sticky="n", pady=(2, 0))
        for w in (self, self.icon, self.title, self.sub):
            w.bind("<Button-1>", lambda _e: app.browse_files())
            w.configure(cursor="hand2")
        if TkinterDnD is not None and getattr(app.root, "dnd_ok", False):
            # Register every inner widget too: a drop lands on whatever is under the cursor.
            stack = [self]
            while stack:
                w = stack.pop()
                stack.extend(w.winfo_children())
                w.drop_target_register(DND_FILES)
                w.dnd_bind("<<Drop>>", self._on_drop)
                w.dnd_bind("<<DropEnter>>", lambda e: self._hover(True))
                w.dnd_bind("<<DropLeave>>", lambda e: self._hover(False))

    def _hover(self, on: bool):
        self.configure(border_color=ACCENT if on else ("#bfd0f7", "#2f4166"))
        return "copy"

    def _on_drop(self, event):
        self._hover(False)
        paths = [Path(p) for p in self.app.root.tk.splitlist(event.data)]
        self.app.add_paths(paths)
        return "copy"


class MainWindow:
    def __init__(self, app: "TrayApp"):
        self.app = app
        root = app.root
        root.title(APP_NAME)
        root.geometry("760x680")
        root.minsize(620, 520)
        root.configure(fg_color=BG)
        root.protocol("WM_DELETE_WINDOW", root.withdraw)  # closing hides to the tray
        root.grid_columnconfigure(0, weight=1)
        m = app.manager

        # Header
        head = ctk.CTkFrame(root, fg_color="transparent")
        head.grid(row=0, column=0, sticky="ew", padx=20, pady=(18, 8))
        head.grid_columnconfigure(1, weight=1)
        logo = ctk.CTkLabel(head, text="", image=ctk.CTkImage(make_icon(96), size=(34, 34)))
        logo.grid(row=0, column=0, rowspan=2, padx=(0, 10))
        ctk.CTkLabel(head, text=APP_NAME, font=ctk.CTkFont(size=20, weight="bold")).grid(row=0, column=1, sticky="w")
        self.gpu = ctk.CTkLabel(head, text="", font=ctk.CTkFont(size=12), anchor="w")
        self.gpu.grid(row=1, column=1, sticky="w")
        ctk.CTkButton(head, text="⚙  Settings", width=110, height=34, corner_radius=10,
                      fg_color="transparent", border_width=1, border_color=BORDER,
                      text_color=("#1e293b", "#e2e8f0"), hover_color=("#e2e8f0", "#2a3140"),
                      command=app.show_settings).grid(row=0, column=2, rowspan=2)

        # Drop zone
        DropZone(root, app).grid(row=1, column=0, sticky="ew", padx=20, pady=(4, 10))

        # Quick options for new clips
        opts = ctk.CTkFrame(root, fg_color="transparent")
        opts.grid(row=2, column=0, sticky="ew", padx=20, pady=(0, 8))
        s = m.settings
        self.content = ctk.CTkSegmentedButton(
            opts, values=list(CONTENT.values()), height=32, corner_radius=10,
            selected_color=ACCENT, selected_hover_color=ACCENT_HOVER,
            command=lambda v: m.update_output_options(content=self._key(CONTENT, v)))
        self.content.set(CONTENT.get(s.content, "Live action"))
        self.content.pack(side="left")
        self.target = ctk.CTkOptionMenu(
            opts, values=list(TARGETS.values()), width=90, height=32, corner_radius=10,
            fg_color=ACCENT, button_color=ACCENT_HOVER, button_hover_color=ACCENT_HOVER,
            command=lambda v: m.update_output_options(target=self._key(TARGETS, v)))
        self.target.set(TARGETS.get(s.target, "4K"))
        self.target.pack(side="left", padx=8)
        self.fmt = ctk.CTkOptionMenu(
            opts, values=list(FORMATS.values()), width=130, height=32, corner_radius=10,
            fg_color=ACCENT, button_color=ACCENT_HOVER, button_hover_color=ACCENT_HOVER,
            command=lambda v: m.update_output_options(fmt=self._key(FORMATS, v)))
        self.fmt.set(FORMATS.get(s.fmt, "MP4 (H.265)"))
        self.fmt.pack(side="left")
        ctk.CTkLabel(opts, text="applies to new clips", font=ctk.CTkFont(size=11),
                     text_color=MUTED).pack(side="left", padx=10)

        # Queue
        qhead = ctk.CTkFrame(root, fg_color="transparent")
        qhead.grid(row=3, column=0, sticky="new", padx=20, pady=(6, 0))
        qhead.grid_columnconfigure(0, weight=1)
        self.summary = ctk.CTkLabel(qhead, text="Queue", font=ctk.CTkFont(size=14, weight="bold"), anchor="w")
        self.summary.grid(row=0, column=0, sticky="w")
        self.clear_btn = ctk.CTkButton(qhead, text="Clear finished", width=110, height=28, corner_radius=8,
                                       fg_color="transparent", text_color=MUTED,
                                       hover_color=("#e2e8f0", "#2a3140"), command=m.clear_finished)
        self.clear_btn.grid(row=0, column=1)
        root.grid_rowconfigure(4, weight=1)
        self.list = ctk.CTkScrollableFrame(root, fg_color="transparent", corner_radius=0)
        self.list.grid(row=4, column=0, sticky="nsew", padx=12, pady=(4, 0))
        self.list.grid_columnconfigure(0, weight=1)
        self.empty = ctk.CTkLabel(self.list, text="No clips yet. Drop some videos above to get started.",
                                  text_color=MUTED, font=ctk.CTkFont(size=13))
        self.cards: dict[str, ClipCard] = {}

        # Footer
        foot = ctk.CTkFrame(root, fg_color=CARD, corner_radius=0, border_width=0, height=56)
        foot.grid(row=5, column=0, sticky="ew")
        foot.grid_columnconfigure(1, weight=1)
        ctk.CTkButton(foot, text="Open output folder", height=34, corner_radius=10, fg_color=ACCENT,
                      hover_color=ACCENT_HOVER, command=lambda: open_path(m.settings.out_dir)
                      ).grid(row=0, column=0, padx=(20, 8), pady=11)
        self.pause_btn = ctk.CTkButton(foot, text="Pause", width=90, height=34, corner_radius=10,
                                       fg_color="transparent", border_width=1, border_color=BORDER,
                                       text_color=("#1e293b", "#e2e8f0"), hover_color=("#e2e8f0", "#2a3140"),
                                       command=lambda: m.set_paused(not m.paused))
        self.pause_btn.grid(row=0, column=2, padx=4)
        self.stop_btn = ctk.CTkButton(foot, text="Turn off GPU", width=110, height=34, corner_radius=10,
                                      fg_color="transparent", border_width=1, border_color=BORDER,
                                      text_color=("#1e293b", "#e2e8f0"), hover_color=("#e2e8f0", "#2a3140"),
                                      command=m.stop_gpu_now)
        self.stop_btn.grid(row=0, column=3, padx=(4, 20))
        self.refresh()

    @staticmethod
    def _key(mapping: dict[str, str], label: str) -> str:
        return next(k for k, v in mapping.items() if v == label)

    def refresh(self) -> None:
        m = self.app.manager
        items = m.snapshot()
        live = {i.key for i in items}
        for k in list(self.cards):
            if k not in live:
                self.cards.pop(k).destroy()
        for row, it in enumerate(items):
            card = self.cards.get(it.key)
            if card is None:
                card = self.cards[it.key] = ClipCard(self.list, self.app, it.key)
            card.grid(row=row, column=0, sticky="ew", padx=8, pady=5)
            card.update_item(it)
        if items:
            self.empty.grid_remove()
        else:
            self.empty.grid(row=0, column=0, pady=40)

        active = sum(1 for i in items if i.state not in ("done", "failed"))
        done = sum(1 for i in items if i.state == "done")
        failed = sum(1 for i in items if i.state == "failed")
        parts = [f"{active} in progress"] if active else []
        parts += [f"{done} done"] if done else []
        parts += [f"{failed} failed"] if failed else []
        self.summary.configure(text="Queue" + (f"  ·  {', '.join(parts)}" if parts else ""))
        self.clear_btn.configure(state="normal" if done else "disabled")

        text, color = GPU_TEXT.get(m.gpu_state, (m.gpu_state, MUTED))
        if m.provider.rents:
            text, color = RENTED_GPU_TEXT.get(m.gpu_state, (text, color))
        if m.gpu_state == "online" and m.gpu_info.get("gpu"):
            text = f"GPU online · {m.gpu_info['gpu']}"
        if m.paused:
            text, color = "Paused. Press Resume to continue", AMBER
        self.gpu.configure(text=f"●  {text}", text_color=color)
        self.pause_btn.configure(text="Resume" if m.paused else "Pause")
        self.stop_btn.configure(state="normal" if m.provider.can_power else "disabled")


class SettingsWindow(ctk.CTkToplevel):
    def __init__(self, app: "TrayApp"):
        super().__init__(app.root)
        self.app = app
        self.title(f"{APP_NAME} settings")
        self.geometry("560x640")
        self.resizable(False, False)
        self.configure(fg_color=BG)
        self.transient(app.root)
        s = app.manager.settings
        self.v: dict[str, ctk.Variable] = {}

        tabs = ctk.CTkTabview(self, fg_color=CARD, corner_radius=14, segmented_button_selected_color=ACCENT,
                              segmented_button_selected_hover_color=ACCENT_HOVER, border_width=1,
                              border_color=BORDER)
        tabs.pack(fill="both", expand=True, padx=16, pady=(8, 0))
        gpu_tab = tabs.add("Cloud GPU")
        gen_tab = tabs.add("General")
        tabs.set("Cloud GPU" if not app.manager.provider.configured() and not s.provider_api_key else "General")

        # --- General
        self._folder(gen_tab, "Videos to upscale (Upscale In)", "in_dir", s.in_dir)
        self._folder(gen_tab, "Finished 4K videos (Upscale Out)", "out_dir", s.out_dir)
        self._switch(gen_tab, "Move originals into a Done folder when finished", "move_done_originals",
                     s.move_done_originals)
        self.startup = ctk.BooleanVar(value=startup_script().exists())
        ctk.CTkSwitch(gen_tab, text="Start Upscale4K when Windows starts", variable=self.startup,
                      progress_color=ACCENT).pack(anchor="w", padx=16, pady=6)

        # --- Cloud GPU
        ctk.CTkLabel(gpu_tab, text="Where is your GPU?", font=ctk.CTkFont(size=13, weight="bold")
                     ).pack(anchor="w", padx=16, pady=(8, 4))
        self.provider = ctk.CTkSegmentedButton(gpu_tab, values=list(PROVIDERS.values()), height=32,
                                               selected_color=ACCENT, selected_hover_color=ACCENT_HOVER,
                                               command=lambda _v: self._show_provider_fields())
        self.provider.set(PROVIDERS.get(s.provider, "My own server"))
        self.provider.pack(anchor="w", padx=16)
        self.fields = ctk.CTkFrame(gpu_tab, fg_color="transparent")
        self.fields.pack(fill="x", padx=8, pady=(8, 0))
        self.rows: dict[str, ctk.CTkFrame] = {}
        self._entry("api_key", "API key", "provider_api_key", s.provider_api_key, secret=True,
                    hint="Lets the app start the GPU and shut it down.")
        self.rent_note = ctk.CTkLabel(
            self.fields, text_color=MUTED, font=ctk.CTkFont(size=11), justify="left", wraplength=480,
            text="Needs a key with read/write access to pods. When clips are waiting, the app rents a "
                 "fresh 48 GB GPU, which sets itself up in 5 to 15 minutes, and deletes it when the queue "
                 "is done. Nothing is kept on RunPod in between, so nothing bills while you aren't upscaling.")
        self.rows["rent_note"] = self.rent_note
        self._entry("instance", "Pod / instance ID", "provider_instance_id", s.provider_instance_id)
        self._entry("url", "Server address", "server_url", s.server_url,
                    hint="Example: http://203.0.113.5:8000")
        self._entry("token", "Server password", "server_token", s.server_token, secret=True,
                    hint="The UPSCALE4K_TOKEN you chose when setting up the GPU.")
        self.power = ctk.CTkFrame(gpu_tab, fg_color="transparent")
        self._switch(self.power, "Start a GPU when clips are waiting", "auto_start", s.auto_start)
        row = ctk.CTkFrame(self.power, fg_color="transparent")
        row.pack(anchor="w", padx=16, pady=6)
        self.v["auto_shutdown"] = ctk.BooleanVar(value=s.auto_shutdown)
        ctk.CTkSwitch(row, text="Shut the GPU down after", variable=self.v["auto_shutdown"],
                      progress_color=ACCENT).pack(side="left")
        self.v["idle_minutes"] = ctk.StringVar(value=str(s.idle_minutes))
        ctk.CTkEntry(row, textvariable=self.v["idle_minutes"], width=46, height=28,
                     justify="center").pack(side="left", padx=6)
        ctk.CTkLabel(row, text="idle minutes").pack(side="left")

        test_row = ctk.CTkFrame(gpu_tab, fg_color="transparent")
        test_row.pack(fill="x", padx=16, pady=(10, 4), side="bottom")
        ctk.CTkButton(test_row, text="Test connection", width=130, height=32, corner_radius=10,
                      fg_color="transparent", border_width=1, border_color=BORDER,
                      text_color=("#1e293b", "#e2e8f0"), hover_color=("#e2e8f0", "#2a3140"),
                      command=self._test).pack(side="left")
        self.test_result = ctk.CTkLabel(test_row, text="", font=ctk.CTkFont(size=12), anchor="w",
                                        wraplength=360, justify="left")
        self.test_result.pack(side="left", padx=10)
        self._show_provider_fields()

        btns = ctk.CTkFrame(self, fg_color="transparent")
        btns.pack(fill="x", padx=16, pady=12)
        ctk.CTkButton(btns, text="Save", width=100, height=34, corner_radius=10, fg_color=ACCENT,
                      hover_color=ACCENT_HOVER, command=self._save).pack(side="right")
        ctk.CTkButton(btns, text="Cancel", width=100, height=34, corner_radius=10, fg_color="transparent",
                      border_width=1, border_color=BORDER, text_color=("#1e293b", "#e2e8f0"),
                      hover_color=("#e2e8f0", "#2a3140"), command=self.destroy).pack(side="right", padx=8)

    # building blocks
    def _folder(self, parent, label: str, key: str, value: str) -> None:
        ctk.CTkLabel(parent, text=label, font=ctk.CTkFont(size=13, weight="bold")).pack(anchor="w", padx=16, pady=(10, 2))
        row = ctk.CTkFrame(parent, fg_color="transparent")
        row.pack(fill="x", padx=16)
        var = self.v[key] = ctk.StringVar(value=value)
        ctk.CTkEntry(row, textvariable=var, height=32).pack(side="left", fill="x", expand=True)
        ctk.CTkButton(row, text="Change...", width=90, height=32, corner_radius=8, fg_color=ACCENT,
                      hover_color=ACCENT_HOVER, command=lambda: self._browse(var)).pack(side="left", padx=(8, 0))

    def _switch(self, parent, label: str, key: str, value: bool) -> None:
        var = self.v[key] = ctk.BooleanVar(value=value)
        ctk.CTkSwitch(parent, text=label, variable=var, progress_color=ACCENT).pack(anchor="w", padx=16, pady=6)

    def _entry(self, name: str, label: str, key: str, value: str, secret: bool = False,
               hint: str = "") -> None:
        row = ctk.CTkFrame(self.fields, fg_color="transparent")
        ctk.CTkLabel(row, text=label, font=ctk.CTkFont(size=13, weight="bold")).pack(anchor="w", padx=8)
        var = self.v[key] = ctk.StringVar(value=value)
        ctk.CTkEntry(row, textvariable=var, height=32, show="•" if secret else "").pack(fill="x", padx=8, pady=(2, 0))
        if hint:
            ctk.CTkLabel(row, text=hint, text_color=MUTED, font=ctk.CTkFont(size=11)).pack(anchor="w", padx=8)
        self.rows[name] = row

    def _provider_key(self) -> str:
        return MainWindow._key(PROVIDERS, self.provider.get())

    def _show_provider_fields(self) -> None:
        p = self._provider_key()
        wanted = {"runpod": ["api_key", "rent_note"],
                  "vast": ["api_key", "instance", "url", "token"],
                  "manual": ["url", "token"]}[p]
        for name, row in self.rows.items():
            row.pack_forget()
        for name in wanted:
            self.rows[name].pack(fill="x", pady=4)
        if p == "manual":
            self.power.pack_forget()
        else:
            self.power.pack(fill="x", pady=(6, 0), after=self.fields)

    def _browse(self, var) -> None:
        d = filedialog.askdirectory(initialdir=var.get() or str(Path.home()), parent=self)
        if d:
            var.set(str(Path(d)))

    def _collect(self) -> Settings:
        s = Settings(**vars(self.app.manager.settings))
        for key, var in self.v.items():
            val = var.get()
            if key == "idle_minutes":
                val = max(1, int(val))
            setattr(s, key, val.strip() if isinstance(val, str) else val)
        s.provider = self._provider_key()
        return s

    def _test(self) -> None:
        from .api import WorkerClient
        from .providers import make_provider

        self.test_result.configure(text="Connecting...", text_color=MUTED)

        def work() -> None:
            try:
                s = self._collect()
                p = make_provider(s)
                if p.rents:
                    p.check_key()
                    msg = "✓ RunPod accepted the key. A GPU is rented when you add clips."
                else:
                    info = WorkerClient(p.server_url(), p.token(), timeout=10).health()
                    msg = f"✓ Connected to {info.get('gpu') or 'the server'} · {info.get('disk_free_gb')} GB free"
                color = GREEN
            except Exception as exc:  # noqa: BLE001 - show any failure to the user
                msg, color = f"✗ Couldn't connect: {str(exc)[:120]}", RED
            self.after(0, lambda: self.test_result.configure(text=msg, text_color=color))

        threading.Thread(target=work, daemon=True).start()

    def _save(self) -> None:
        try:
            s = self._collect()
        except ValueError:
            self.test_result.configure(text="Idle minutes must be a whole number.", text_color=RED)
            return
        s.save()
        self.app.manager.apply_settings(s)
        try:
            set_start_with_windows(self.startup.get())
        except OSError:
            pass
        self.app.dirty.set()
        self.destroy()


class ErrorWindow(ctk.CTkToplevel):
    def __init__(self, app: "TrayApp", it: Item):
        super().__init__(app.root)
        self.title(f"{it.name}: what went wrong")
        self.geometry("620x360")
        self.configure(fg_color=BG)
        box = ctk.CTkTextbox(self, wrap="word", corner_radius=12)
        box.pack(fill="both", expand=True, padx=16, pady=16)
        box.insert("1.0", it.error or "No details.")
        box.configure(state="disabled")


class TrayApp:
    def __init__(self) -> None:
        import pystray

        self.pystray = pystray
        ctk.set_appearance_mode("system")
        if TkinterDnD is not None:
            self.root = _DnDRoot()
        else:
            self.root = ctk.CTk()
            self.root.dnd_ok = False
        self.dirty = threading.Event()
        self.manager = Manager(Settings.load(), notify=self.notify, on_change=self.dirty.set)
        self.main = MainWindow(self)
        self.settings_win: SettingsWindow | None = None
        self.icon = pystray.Icon(APP_NAME, make_icon(), APP_NAME, menu=self._menu())

    def _menu(self):
        item, Menu = self.pystray.MenuItem, self.pystray.Menu
        ui = lambda fn: (lambda *_: self.root.after(0, fn))  # noqa: E731 - run on Tk thread
        return Menu(
            item(f"Open {APP_NAME}", ui(self.show_main), default=True),
            item("Open output folder", lambda *_: open_path(self.manager.settings.out_dir)),
            Menu.SEPARATOR,
            item("Pause", lambda *_: self.manager.set_paused(not self.manager.paused),
                 checked=lambda _i: self.manager.paused),
            item("Turn off GPU now", lambda *_: self.manager.stop_gpu_now()),
            item("Settings", ui(self.show_settings)),
            Menu.SEPARATOR,
            item("Quit", ui(self.quit)),
        )

    # actions used by the windows
    def notify(self, title: str, message: str) -> None:
        try:
            self.icon.notify(message, title)
        except Exception:  # noqa: BLE001 - notifications are best effort
            pass

    def browse_files(self) -> None:
        files = filedialog.askopenfilenames(
            parent=self.root, title="Choose videos to upscale",
            filetypes=[("Videos", "*.mp4 *.mov *.mkv *.avi *.m4v *.webm *.mts *.m2ts *.wmv *.mpg *.mxf"),
                       ("All files", "*.*")])
        self.add_paths([Path(f) for f in files])

    def add_paths(self, paths: list[Path]) -> None:
        n = self.manager.add_files(paths)
        if paths and not n:
            self.notify("Nothing added", "Those files don't look like videos.")

    def show_error(self, it: Item) -> None:
        ErrorWindow(self, it)

    def show_main(self) -> None:
        self.root.deiconify()
        self.root.lift()
        self.root.focus_force()

    def show_settings(self) -> None:
        if self.settings_win is None or not self.settings_win.winfo_exists():
            self.settings_win = SettingsWindow(self)
        self.settings_win.deiconify()
        self.settings_win.lift()
        self.settings_win.focus_force()

    def _tick(self) -> None:
        busy = any(i.state in ("uploading", "processing", "downloading") for i in self.manager.items.values())
        # Refresh on change, and every few seconds while busy so time-left stays current.
        self._ticks = getattr(self, "_ticks", 0) + 1
        if self.dirty.is_set() or (busy and self._ticks % 6 == 0):
            self.dirty.clear()
            self.main.refresh()
            self.icon.icon = make_icon(busy=busy)
            active = sum(1 for i in self.manager.items.values() if i.state not in ("done", "failed"))
            self.icon.title = f"{APP_NAME}: {active} clip(s) in progress" if active else APP_NAME
        self.root.after(500, self._tick)

    def quit(self) -> None:
        self.manager.shutdown()
        self.icon.stop()
        self.root.destroy()

    def run(self) -> None:
        self.manager.start()
        self.icon.run_detached()
        if not self.manager.provider.configured() and not self.manager.settings.provider_api_key:
            self.root.after(400, self.show_settings)
        self.root.after(500, self._tick)
        self.root.mainloop()


if TkinterDnD is not None:
    class _DnDRoot(ctk.CTk, TkinterDnD.DnDWrapper):
        def __init__(self) -> None:
            super().__init__()
            try:
                self.TkdndVersion = TkinterDnD._require(self)
                self.dnd_ok = True
            except Exception:  # noqa: BLE001 - tkdnd binary missing for this platform
                self.dnd_ok = False


def main() -> None:
    TrayApp().run()
