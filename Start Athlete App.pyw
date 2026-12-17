"""
Start Athlete App - double-click this file to start the Athlete Face Recognition app.

What it does, so nobody has to type commands:
  1. The first time: installs Python 3.11 if needed, creates the .venv folder and installs the
     packages from requirements.txt (a few minutes, needs internet).
  2. Starts the app in the background and opens it in the web browser.
  3. Shows a small window. Closing that window stops the app.

Only the Python standard library is used here, so it runs with any Python 3.8+.
Everything it does is written to logs/launcher.log.
"""
import hashlib
import json
import os
import queue
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import traceback
import urllib.request
import webbrowser
from datetime import datetime
from pathlib import Path

import tkinter as tk
from tkinter import messagebox, ttk

APP_NAME = "Athlete Face Recognition"
PROJECT = Path(__file__).resolve().parent
WIN = os.name == "nt"
VENV = PROJECT / ".venv"
VPY = VENV / ("Scripts/python.exe" if WIN else "bin/python")
VPYW = VENV / "Scripts/pythonw.exe" if WIN else VPY
REQ = PROJECT / "requirements.txt"
STAMP = VENV / "installed_requirements.sha256"
LOG_DIR = PROJECT / "logs"
LOG_FILE = LOG_DIR / "launcher.log"
LOCK = LOG_DIR / "app_running.json"
ICON = PROJECT / "assets/app.ico"
GOOD_VERSIONS = ("3.11", "3.12")          # versions the face-recognition packages support
NO_WINDOW = 0x08000000 if WIN else 0      # CREATE_NO_WINDOW: no black console windows

LOG_DIR.mkdir(exist_ok=True)
_events = queue.Queue()                   # worker thread -> window


# ----------------------------------------------------------------------------- logging
def log(text):
    line = f"{datetime.now():%Y-%m-%d %H:%M:%S}  {text.rstrip()}"
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(line + "\n")
    _events.put(("log", text.rstrip()))


def status(text, detail=""):
    log(f"[status] {text} {detail}")
    _events.put(("status", (text, detail)))


# ----------------------------------------------------------------------------- helpers
def run(cmd, timeout=120):
    """Run a command quietly; return (exit code, output)."""
    try:
        r = subprocess.run([str(c) for c in cmd], capture_output=True, text=True, timeout=timeout,
                           creationflags=NO_WINDOW, stdin=subprocess.DEVNULL, cwd=PROJECT)
        return r.returncode, (r.stdout or "") + (r.stderr or "")
    except (OSError, subprocess.SubprocessError) as e:
        return -1, str(e)


def stream(cmd, step):
    """Run a long command, sending every output line to the log and the window's detail line."""
    log("$ " + " ".join(str(c) for c in cmd))
    p = subprocess.Popen([str(c) for c in cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         stdin=subprocess.DEVNULL, text=True, errors="replace", bufsize=1,
                         creationflags=NO_WINDOW, cwd=PROJECT)
    for line in p.stdout:
        if line.strip():
            log(line)
            _events.put(("detail", f"{step}: {line.strip()[:110]}"))
    return p.wait()


def requirements_hash():
    return hashlib.sha256(REQ.read_bytes()).hexdigest()


def venv_ready():
    if not VPY.exists() or not STAMP.exists():
        return False
    if STAMP.read_text().strip() != requirements_hash():
        return False
    code, _ = run([VPY, "-c", "import sys"], timeout=60)
    return code == 0


def version_of(cmd):
    code, out = run(cmd + ["-c", "import sys; print('%d.%d' % sys.version_info[:2])"], timeout=60)
    return out.strip().splitlines()[-1] if code == 0 and out.strip() else None


def find_python():
    """A command that starts Python 3.11 or 3.12, or None."""
    candidates = []
    if WIN:
        candidates += [["py", f"-{v}"] for v in GOOD_VERSIONS]
    candidates += [[f"python{v}"] for v in GOOD_VERSIONS] + [["python3"], ["python"]]
    if "%d.%d" % sys.version_info[:2] in GOOD_VERSIONS and "pythonw" not in Path(sys.executable).name.lower():
        candidates.insert(0, [sys.executable])
    for cmd in candidates:
        if version_of(cmd) in GOOD_VERSIONS:
            return cmd
    return None


def health(port, timeout=2):
    try:
        with urllib.request.urlopen(f"http://localhost:{port}/_stcore/health", timeout=timeout) as r:
            return r.read().decode().strip() == "ok"
    except Exception:
        return False


def free_port(start=8501):
    for port in range(start, start + 100):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    raise RuntimeError("No free network port found between 8501 and 8600.")


def desktop_folder():
    if WIN:
        code, out = run(["powershell", "-NoProfile", "-Command", "[Environment]::GetFolderPath('Desktop')"])
        if code == 0 and out.strip():
            return Path(out.strip().splitlines()[-1])
    return Path.home() / "Desktop"


def shortcut_path():
    return desktop_folder() / f"{APP_NAME}.lnk"


# ----------------------------------------------------------------------------- setup + start (worker thread)
class Setup(Exception):
    """A problem the user can act on; the message is shown in the window."""


def ensure_environment():
    if venv_ready():
        return
    status("First-time setup", "This takes a few minutes and needs internet. Please wait...")

    py = find_python()
    if py is None and WIN and shutil.which("py"):
        status("First-time setup", "Installing Python 3.11 (this happens only once)...")
        code = stream(["py", "install", "-y", "3.11"], "Installing Python")
        py = find_python() if code == 0 else None
    if py is None:
        raise Setup("Python 3.11 is needed but was not found.\n\n"
                    "Install it from python.org (Downloads), then double-click this file again.")

    if VENV.exists() and version_of([VPY]) is None:
        log("The existing .venv does not work on this computer (probably copied from another one). Recreating it.")
        shutil.rmtree(VENV, ignore_errors=True)
    if not VPY.exists():
        status("First-time setup", "Creating the program environment...")
        code, out = run(py + ["-m", "venv", VENV], timeout=600)
        log(out)
        if code != 0 or not VPY.exists():
            raise Setup("Could not create the program environment (.venv).\nSee logs/launcher.log for details.")

    status("First-time setup", "Downloading and installing the face-recognition software (several minutes)...")
    stream([VPY, "-m", "pip", "install", "--upgrade", "pip", "--disable-pip-version-check"], "Updating installer")
    code = stream([VPY, "-m", "pip", "install", "-r", REQ, "--disable-pip-version-check"], "Installing")
    if code != 0:
        raise Setup("Installing the software failed.\n\n"
                    "Check the internet connection and double-click this file again.\n"
                    "Details are in logs/launcher.log.")
    STAMP.write_text(requirements_hash())
    log("Setup finished.")


def start_server():
    port = free_port()
    cmd = [VPY, "-m", "streamlit", "run", "src/app.py", "--server.port", str(port),
           "--server.address", "localhost", "--server.headless", "true",
           "--browser.gatherUsageStats", "false"]
    log("$ " + " ".join(str(c) for c in cmd))
    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONWARNINGS="ignore")
    kw = dict(creationflags=NO_WINDOW) if WIN else dict(start_new_session=True)
    proc = subprocess.Popen([str(c) for c in cmd], cwd=PROJECT, env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, text=True,
                            errors="replace", bufsize=1, **kw)

    def pump():
        for line in proc.stdout:
            if line.strip():
                log("[app] " + line)
    threading.Thread(target=pump, daemon=True).start()

    deadline = time.time() + 180
    while time.time() < deadline:
        if proc.poll() is not None:
            raise Setup("The app could not start.\nSee logs/launcher.log for details.")
        if health(port):
            LOCK.write_text(json.dumps({"port": port, "pid": proc.pid, "launcher_pid": os.getpid()}))
            return proc, port
        time.sleep(0.5)
    stop_process(proc)
    raise Setup("The app took too long to start.\nSee logs/launcher.log for details.")


def stop_process(proc):
    if proc is None or proc.poll() is not None:
        return
    log(f"Stopping the app (pid {proc.pid})")
    if WIN:
        run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], timeout=30)
    else:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except OSError:
            proc.terminate()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()


def worker():
    try:
        status("Getting ready...", "")
        ensure_environment()
        status("Starting the app...", "The first start can take up to a minute.")
        proc, port = start_server()
        _events.put(("started", (proc, port)))
    except Setup as e:
        _events.put(("error", str(e)))
    except Exception:
        log(traceback.format_exc())
        _events.put(("error", "Something went wrong while starting.\nSee logs/launcher.log for details."))


# ----------------------------------------------------------------------------- window
class Launcher:
    def __init__(self, root):
        self.root, self.proc, self.port = root, None, None
        root.title(APP_NAME)
        root.geometry("560x330")
        root.minsize(480, 300)
        if WIN and ICON.exists():
            try:
                root.iconbitmap(str(ICON))
            except tk.TclError:
                pass
        root.protocol("WM_DELETE_WINDOW", self.on_close)

        pad = dict(padx=18)
        tk.Label(root, text=APP_NAME, font=("Segoe UI", 16, "bold")).pack(anchor="w", pady=(16, 4), **pad)
        self.status = tk.Label(root, text="Getting ready...", font=("Segoe UI", 11), justify="left",
                               wraplength=520, anchor="w")
        self.status.pack(fill="x", **pad)
        self.detail = tk.Label(root, text="", font=("Segoe UI", 9), fg="#555", justify="left",
                               wraplength=520, anchor="w")
        self.detail.pack(fill="x", pady=(2, 8), **pad)
        self.bar = ttk.Progressbar(root, mode="indeterminate")
        self.bar.pack(fill="x", **pad)
        self.bar.start(12)

        buttons = tk.Frame(root)
        buttons.pack(fill="x", pady=12, **pad)
        self.open_btn = ttk.Button(buttons, text="Open the app in the browser", command=self.open_browser,
                                   state="disabled")
        self.open_btn.pack(side="left")
        self.close_btn = ttk.Button(buttons, text="Stop the app and close", command=self.on_close)
        self.close_btn.pack(side="right")

        extra = tk.Frame(root)
        extra.pack(fill="x", **pad)
        self.shortcut_btn = ttk.Button(extra, text="Put a shortcut on my Desktop", command=self.make_shortcut)
        if WIN:
            self.shortcut_btn.pack(side="left")
        self.show_log = tk.BooleanVar(value=False)
        ttk.Checkbutton(extra, text="Show details", variable=self.show_log,
                        command=self.toggle_log).pack(side="right")

        self.footer = tk.Label(root, text="Keep this window open while you use the app. Closing it stops the app.",
                               font=("Segoe UI", 9), fg="#555")
        self.footer.pack(side="bottom", anchor="w", pady=(0, 10), **pad)
        self.logbox = tk.Text(root, height=10, font=("Consolas", 8), wrap="none")

        threading.Thread(target=worker, daemon=True).start()
        root.after(100, self.poll)

    # -------------------------------------------------------------- events from the worker
    def poll(self):
        try:
            while True:
                kind, value = _events.get_nowait()
                if kind == "log":
                    self.logbox.insert("end", value + "\n")
                    self.logbox.see("end")
                elif kind == "status":
                    self.status.config(text=value[0], fg="black")
                    self.detail.config(text=value[1])
                elif kind == "detail":
                    self.detail.config(text=value)
                elif kind == "started":
                    self.on_started(*value)
                elif kind == "error":
                    self.on_error(value)
        except queue.Empty:
            pass
        if self.proc is not None and self.proc.poll() is not None:
            self.proc = None
            LOCK.unlink(missing_ok=True)
            self.on_error("The app stopped unexpectedly.\nClose this window and double-click the start file again. "
                          "Details are in logs/launcher.log.")
        self.root.after(200, self.poll)

    def on_started(self, proc, port):
        self.proc, self.port = proc, port
        self.bar.stop()
        self.bar.config(mode="determinate", value=100)
        self.status.config(text="The app is running and opened in your web browser.", fg="#1a7f37")
        self.detail.config(text=f"If the browser did not open, click the button below "
                                f"(address: http://localhost:{port}).")
        self.open_btn.config(state="normal")
        if WIN and shortcut_path().exists():
            self.shortcut_btn.config(text="Desktop shortcut is ready", state="disabled")
        self.open_browser()

    def on_error(self, message):
        self.bar.stop()
        self.bar.config(mode="determinate", value=0)
        self.status.config(text=message, fg="#b42318")
        self.detail.config(text="")
        self.open_btn.config(state="disabled")
        self.close_btn.config(text="Close")
        if "python.org" in message:
            ttk.Button(self.root, text="Open python.org downloads",
                       command=lambda: webbrowser.open("https://www.python.org/downloads/")).pack(pady=4)

    # -------------------------------------------------------------- buttons
    def open_browser(self):
        if self.port:
            webbrowser.open(f"http://localhost:{self.port}")

    def toggle_log(self):
        if self.show_log.get():
            self.root.geometry("760x560")
            self.logbox.pack(fill="both", expand=True, padx=18, pady=(8, 0), before=self.footer)
        else:
            self.logbox.pack_forget()
            self.root.geometry("560x330")

    def make_shortcut(self):
        target = VPYW if VPYW.exists() else Path(shutil.which("pythonw") or shutil.which("pyw") or "pythonw")
        env = dict(os.environ, LNK=str(shortcut_path()), LNK_TARGET=str(target),
                   LNK_ARGS=f'"{Path(__file__).resolve()}"', LNK_DIR=str(PROJECT), LNK_ICON=str(ICON))
        script = ("$s=(New-Object -ComObject WScript.Shell).CreateShortcut($env:LNK);"
                  "$s.TargetPath=$env:LNK_TARGET; $s.Arguments=$env:LNK_ARGS;"
                  "$s.WorkingDirectory=$env:LNK_DIR; $s.IconLocation=$env:LNK_ICON;"
                  "$s.Description='Start the Athlete Face Recognition app'; $s.Save()")
        r = subprocess.run(["powershell", "-NoProfile", "-Command", script], env=env, capture_output=True,
                           text=True, creationflags=NO_WINDOW)
        log(f"Create shortcut -> exit {r.returncode} {r.stdout}{r.stderr}")
        if r.returncode == 0 and shortcut_path().exists():
            self.shortcut_btn.config(text="Desktop shortcut is ready", state="disabled")
            messagebox.showinfo(APP_NAME, f'A shortcut called "{APP_NAME}" is now on your Desktop.\n'
                                          "Next time, just double-click it.")
        else:
            messagebox.showerror(APP_NAME, "Could not create the shortcut. Details are in logs/launcher.log.")

    def on_close(self):
        if self.proc is not None and self.proc.poll() is None:
            if not messagebox.askokcancel(APP_NAME, "Stop the app?\n\nThe app in your browser will stop working."):
                return
            stop_process(self.proc)
        try:
            LOCK.unlink()
        except OSError:
            pass
        self.root.destroy()


def pid_alive(pid):
    if WIN:
        code, out = run(["tasklist", "/FI", f"PID eq {int(pid)}", "/NH", "/FO", "CSV"], timeout=30)
        return code == 0 and f'"{int(pid)}"' in out
    try:
        os.kill(int(pid), 0)
        return True
    except OSError:
        return False


def already_running():
    """If the app is already running with its window open, return its port. If the app was left
    running without a window (the window was killed), stop it so it can be started cleanly."""
    try:
        info = json.loads(LOCK.read_text())
    except (OSError, ValueError):
        return None
    port, pid, launcher_pid = info.get("port"), info.get("pid"), info.get("launcher_pid")
    if not port or not health(port):
        LOCK.unlink(missing_ok=True)
        return None
    if launcher_pid and pid_alive(launcher_pid):
        return port
    log(f"Found the app running without its window (pid {pid}); stopping it and starting again.")
    if pid:
        if WIN:
            run(["taskkill", "/PID", str(pid), "/T", "/F"], timeout=30)
        else:
            try:
                os.killpg(int(pid), signal.SIGTERM)
            except OSError:
                pass
    LOCK.unlink(missing_ok=True)
    return None


def main():
    log(f"--- Launcher started (Python {sys.version.split()[0]}, {sys.executable})")
    port = already_running()
    if port:
        log(f"Already running on port {port}; opening the browser.")
        webbrowser.open(f"http://localhost:{port}")
        root = tk.Tk()
        root.withdraw()
        messagebox.showinfo(APP_NAME, "The app is already running. It was opened in your browser.\n\n"
                                      "To stop it, close the other Athlete Face Recognition window.")
        return
    root = tk.Tk()
    Launcher(root)
    root.mainloop()


if __name__ == "__main__":
    main()
