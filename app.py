"""Windows desktop entry point. The UI is bundled locally and communicates through Qt."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import traceback
from pathlib import Path

# The VS Code Run command may still point to another Python installation.
if __name__ == "__main__":
    local = Path(__file__).parent.resolve()/".venv"/"Scripts"/"python.exe"
    if local.exists() and Path(sys.executable).parent.resolve() != local.parent:
        raise SystemExit(subprocess.call([str(local), "-B", str(Path(__file__).resolve())]))

from PySide6.QtCore import QObject, QUrl, Signal, Slot, Qt
from PySide6.QtGui import QIcon, QDesktopServices
from PySide6.QtWidgets import QApplication, QFileDialog, QMainWindow, QMessageBox
from PySide6.QtWebEngineCore import QWebEnginePage, QWebEngineSettings, QWebEngineProfile
from PySide6.QtWebEngineWidgets import QWebEngineView
from PySide6.QtWebChannel import QWebChannel

import training
from engine import job_path, run_job, recent
from projects import (ROOT, DATA, JOBS, PRESETS, Project, new_project, payload, read_project,
                      set_mask, shelf, encoded)
from runtime import blender_path, load

INDEX = ROOT / "ui" / "index.html"


class StudioPage(QWebEnginePage):
    def acceptNavigationRequest(self, url, nav_type, main_frame):
        return url.isLocalFile() and Path(url.toLocalFile()).resolve() == INDEX.resolve()

    def javaScriptConsoleMessage(self, level, message, line, source):
        if level != QWebEnginePage.JavaScriptConsoleMessageLevel.InfoMessageLevel:
            with (DATA/"interface.log").open("a",encoding="utf-8") as out:
                out.write(f"{Path(source).name}:{line} {message}\n")


def reveal(path):
    if not path.exists() or not QDesktopServices.openUrl(QUrl.fromLocalFile(str(path))):
        raise OSError(f"No application could open {path.name}.")


def open_result(p, target, job):
    local = {"dataset":training.EXAMPLES, "training":training.ADAPTERS, "study":ROOT/"evaluation"}
    if target in local:
        local[target].mkdir(exist_ok=True,parents=True)
        reveal(local[target])
        return
    if target=="tokens":
        from usage import write_report
        if not JOBS.exists():
            raise ValueError("Run an edit or export first.")
        reveal(write_report(JOBS))
        return
    selected=ROOT/"demo" if target=="sample" else job_path(p.id, job)
    if target in ("scene","sample"):
        scene=selected/("material.blend" if target=="sample" else "export/material.blend")
        if not scene.is_file():
            raise ValueError("This run has no Blender export.")
        subprocess.Popen([str(blender_path()),"--factory-startup","--disable-autoexec",str(scene),
                          "--python",str(ROOT/"live.py")],cwd=scene.parent)
    elif target=="metrics":
        reveal(selected/"metrics.json")
    elif target=="result":
        reveal(selected/"export" if (selected/"export").is_dir() else selected)


def last_study():
    files = sorted((ROOT/"evaluation").glob("*/summary.json"),key=lambda p:p.stat().st_mtime)
    return load(files[-1]) if files else {}


def response(p, full=True):
    info = payload(p) if full else {}
    info.update(jobs=recent(p.id),training=training.status(),study=last_study())
    if full:
        info.update(projects=shelf(), presets=PRESETS)
    return info


class Bridge(QObject):
    result = Signal(str)
    progress = Signal(str)
    failed = Signal(str)

    def __init__(self, window):
        super().__init__(window)
        self.window = window
        self.busy = False
        self.current = None

    def issue(self, e):
        with (DATA / "errors.log").open("a",encoding="utf-8") as log:
            traceback.print_exc(file=log)
        self.failed.emit(str(e)[:1650] or type(e).__name__)

    @Slot(str)
    def request(self, raw):
        try:
            if self.busy:
                return
            req=json.loads(raw)
            action=req["action"]
            if action=="init":
                try:
                    project=read_project(load(DATA/"last.json")["id"])
                except (OSError,ValueError,KeyError):
                    project=read_project("marble")
                self.current=project.id
            else:
                project=Project.model_validate(req["project"])
                if self.current!=project.id:
                    raise ValueError("Reopen this project to refresh the session.")
                project.save()
            if action=="save":
                return
            if action=="open":
                open_result(project,req["target"],req.get("job",""))
                return
            if action in ("upload","mask"):
                label = "Import a texture" if action=="upload" else "Select metalness mask (white edits, black keeps original)"
                file,_=QFileDialog.getOpenFileName(self.window,label,"",
                    "Textures (*.png *.jpg *.jpeg *.bmp *.webp *.tif *.tiff)")
                if not file:
                    self.result.emit('{"cancelled":true}')
                    return
                req["input"]=Path(file)
            self.busy=True
            threading.Thread(target=self.work,args=(req,project),daemon=False).start()
        except Exception as e:
            self.busy=False
            self.issue(e)

    def work(self, req, p):
        action=req["action"]
        try:
            info={}
            job=None
            if action=="upload":
                p=new_project(req["input"])
            elif action=="mask":
                set_mask(p,req["input"])
            elif action=="project":
                p=read_project(req["key"])
                p.save()
            elif action in ("extract","suggest","export"):
                job=run_job(action,p,req.get("options",{}),self.progress.emit)
            elif action=="approve":
                training.approve(p,req["caption"])
            elif action=="train":
                training.train(self.progress.emit)
            elif action=="adapter":
                training.activate(req["name"])
            elif action=="benchmark":
                import benchmark
                benchmark.execute(self.progress.emit)
            elif action not in ("init","refresh"):
                raise ValueError("Unsupported action.")
            self.current=p.id
            info=response(p)
            if job:
                report=load(job/"metrics.json")
                info["job"]=job.name
                if report.get("preview"):
                    info["comparison"]=encoded(job/report["preview"],1400)
            info["action"]=action
            serialized=json.dumps(info,ensure_ascii=False)
        except Exception as e:
            self.busy=False
            self.issue(e)
            if action in ("suggest","export","extract"):
                self.result.emit(json.dumps({"action":"refresh","jobs":recent(p.id)}))
        else:
            self.busy=False
            self.result.emit(serialized)


class Studio(QMainWindow):
    def __init__(self):
        super().__init__()
        DATA.mkdir(parents=True,exist_ok=True)
        self.setWindowTitle("Material Studio")
        self.setWindowIcon(QIcon(str(ROOT/"ui/logo.svg")))
        self.setMinimumSize(920,640)
        bounds=QApplication.primaryScreen().availableGeometry()
        self.resize(min(bounds.width()-40,1440), min(bounds.height()-60,955))
        self.view=QWebEngineView(self)
        self.view.setAcceptDrops(False)
        self.setCentralWidget(self.view)
        self.profile=QWebEngineProfile(self.view)
        self.page=StudioPage(self.profile,self.view)
        self.page.setBackgroundColor(Qt.GlobalColor.black)
        self.view.setPage(self.page)
        self.bridge=Bridge(self)
        self.channel=QWebChannel(self.page)
        self.channel.registerObject("desktop",self.bridge)
        self.page.setWebChannel(self.channel)
        self.view.setContextMenuPolicy(Qt.ContextMenuPolicy.NoContextMenu)
        flags=self.page.settings()
        flags.setAttribute(QWebEngineSettings.WebAttribute.LocalContentCanAccessRemoteUrls,False)
        flags.setAttribute(QWebEngineSettings.WebAttribute.JavascriptCanOpenWindows,False)
        self.view.load(QUrl.fromLocalFile(str(INDEX)))

    def closeEvent(self,event):
        if self.bridge.busy:
            QMessageBox.information(self,"Material Studio","Let the active local job finish before closing.")
            event.ignore()
            return
        super().closeEvent(event)


def main():
    app=QApplication(sys.argv)
    app.setApplicationName("Material Studio")
    window=Studio()
    window.showMaximized()
    sys.exit(app.exec())


if __name__=="__main__":
    main()
