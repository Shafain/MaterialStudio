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

from PySide6.QtCore import QObject, QStandardPaths, QUrl, Signal, Slot, Qt
from PySide6.QtGui import QIcon, QDesktopServices
from PySide6.QtWidgets import QApplication, QFileDialog, QMainWindow, QMessageBox
from PySide6.QtWebEngineCore import QWebEnginePage, QWebEngineSettings, QWebEngineProfile
from PySide6.QtWebEngineWidgets import QWebEngineView
from PySide6.QtWebChannel import QWebChannel

import guidance
import references
import workflows
from cycles_preview import Preview
from engine import approve, job_path, run_job, recent, render_saved_preview
from projects import (ROOT, DATA, JOBS, PRESETS, Project, new_project, payload, read_project,
                      set_mask, shelf, encoded)
from runtime import blender_path, load
from usage import save_all_runs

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


def token_destination(window):
    directory = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.DownloadLocation)
    dialog = QFileDialog(window, "Save token usage for all editor runs", directory, "CSV files (*.csv)")
    dialog.setAcceptMode(QFileDialog.AcceptMode.AcceptSave)
    dialog.setDefaultSuffix("csv")
    dialog.selectFile("material-studio-token-runs.csv")
    if not dialog.exec():
        return None
    path = Path(dialog.selectedFiles()[0])
    if path.suffix.lower() != ".csv":
        raise ValueError("Choose a filename ending in .csv.")
    return path


def open_result(p, target, job):
    local = {"examples":references.EXAMPLES, "study":ROOT/"evaluation", "recorded":ROOT/"results"}
    if target in local:
        local[target].mkdir(exist_ok=True,parents=True)
        reveal(local[target])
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


def last_study(key=""):
    import benchmark
    files=sorted((ROOT/"evaluation").glob("*/state.json"),key=lambda p:p.stat().st_mtime,reverse=True)
    states=[load(f) for f in files]
    for state in states:
        if state["status"]!="running":
            continue
        # The OS releases the lock after an unclean close. Check all listed studies.
        import msvcrt
        try:
            with (benchmark.study_folder(state["key"])/".study.lock").open("a+b") as gate:
                gate.seek(0)
                msvcrt.locking(gate.fileno(),msvcrt.LK_NBLCK,1)
                state["status"]="interrupted"
        except OSError:
            pass
    snapshot=ROOT/"results"/"snapshot.json"
    if snapshot.is_file():
        data=load(snapshot)
        # When the original study is here, use its live ratings instead of duplicating it.
        if not any(s["key"]==data.get("origin") for s in states):
            states.append(dict(key="recorded",profile=data["profile"],status="recorded",
                               planned=data["planned"],preparation=data["preparation"]))
    if not states:
        return {"list":[]}
    current=next((s for s in states if s["key"]==key),states[0])
    if current["key"]=="recorded":
        return {"list":states,"current":current,"results":data["summary"],"ratings":data["ratings"]}
    folder=benchmark.study_folder(current["key"])
    summary=folder/"summary.json"
    return {"list":states,"current":current,"results":load(summary) if summary.is_file() else {},
            "ratings":benchmark.human_summary(folder)}


def gpu_status():
    import pynvml as nv
    try:
        nv.nvmlInit()
        try:
            mem=nv.nvmlDeviceGetMemoryInfo(nv.nvmlDeviceGetHandleByIndex(0))
            return {"free":round(mem.free/2**20),"total":round(mem.total/2**20)}
        finally:
            nv.nvmlShutdown()
    except nv.NVMLError:
        return {}


def response(p, full=True):
    info = payload(p) if full else {}
    preset = p.stack[p.at].p
    hint = (PRESETS[preset][0] if preset >= 0 else "") + " " + p.name
    info.update(jobs=recent(p.id),references=references.library(),study=last_study(),gpu=gpu_status(),
                category=guidance.category(p.stack[p.at].prompt or p.prompt,hint),workflows=workflows.CHOICES)
    if full:
        info.update(projects=shelf(), presets=PRESETS)
    return info


class Bridge(QObject):
    result = Signal(str)
    progress = Signal(str)
    failed = Signal(str)
    proposal = Signal(str)
    frame = Signal(str)

    def __init__(self, window):
        super().__init__(window)
        self.window = window
        self.busy = False
        self.current = None
        self.action=""
        self.preview=Preview(self.frame.emit)
        self.answered=threading.Event()
        self.paused=threading.Event()
        self.answer=None

    @Slot(result=str)
    def getGPU(self):
        return json.dumps(gpu_status())

    @Slot(str,result=str)
    def detectCategory(self,raw):
        data=json.loads(raw)
        return guidance.category(data["caption"],data["fallback"])

    @Slot(str,result=str)
    def getStudy(self,key):
        return json.dumps(last_study(key))

    @Slot(str,result=str)
    def rate(self,raw):
        import benchmark
        try:
            args=json.loads(raw)
            folder=benchmark.study_folder(args["study"])
            return json.dumps(benchmark.next_rating(folder,args["reviewer"],args.get("answer")))
        except Exception as exc:
            return json.dumps({"error":str(exc)})

    @Slot(str)
    def pauseStudy(self,key):
        import benchmark
        if self.busy and self.action=="benchmark":
            self.paused.set()
        elif key:
            folder=benchmark.study_folder(key)
            if load(folder/"state.json").get("status")=="running":
                (folder/"pause.request").touch()

    @Slot(str)
    def trace(self,raw):
        if not raw:
            self.preview.stop()
            return
        data=json.loads(raw)
        try:
            p=Project.model_validate(data["project"])
            if self.busy or p.id!=self.current or not p.available():
                raise ValueError("Generate the PBR maps before starting Cycles.")
            self.preview.submit(p,data["key"])
        except Exception as exc:
            self.frame.emit(json.dumps({"error":str(exc),"key":data["key"]}))

    def confirm_plan(self,plan):
        self.answer=None
        self.answered.clear()
        self.proposal.emit(json.dumps(plan))
        self.answered.wait()
        return self.answer

    @Slot(str)
    def decide(self,raw):
        if self.busy and self.action=="suggest":
            self.answer=json.loads(raw)
            self.answered.set()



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
                if action not in ("renderSaved","saveTokens"):
                    project.save()
            if action=="save":
                return
            if action=="open":
                open_result(project,req["target"],req.get("job",""))
                return
            self.action=action
            self.paused.clear()
            if action=="saveTokens":
                req["destination"]=token_destination(self.window)
                if not req["destination"]:
                    self.result.emit('{"cancelled":true}')
                    return
                self.progress.emit("Saving token usage for all runs")
            if action in ("upload","mask"):
                label = "Import a texture" if action=="upload" else "Select metalness mask (white edits, black keeps original)"
                file,_=QFileDialog.getOpenFileName(self.window,label,"",
                    "Textures (*.png *.jpg *.jpeg *.bmp *.webp *.tif *.tiff)")
                if not file:
                    self.result.emit('{"cancelled":true}')
                    return
                req["input"]=Path(file)
                self.progress.emit("Preparing texture" if action=="upload" else "Loading mask")
            self.preview.stop()
            self.busy=True
            threading.Thread(target=self.work,args=(req,project),daemon=False).start()
        except Exception as e:
            self.busy=False
            self.issue(e)

    def work(self, req, p):
        action=req["action"]
        try:
            if action=="saveTokens":
                path=req["destination"]
                count=save_all_runs(path,JOBS)
                self.busy=False
                self.result.emit(json.dumps({"action":action,"count":count,"filename":path.name}))
                return
            self.preview.stop(wait=True)
            saved=None
            job=None
            warning=None
            if action=="upload":
                p=new_project(req["input"])
                try:
                    job=run_job("extract",p,{},self.progress.emit)
                except Exception as exc:
                    # Keep the imported draft available for a retry.
                    warning=str(exc)[:800]
            elif action=="mask":
                set_mask(p,req["input"])
            elif action=="project":
                p=read_project(req["key"])
                p.save()
            elif action in ("extract","suggest","export"):
                job=run_job(action,p,req.get("options",{}),self.progress.emit,
                            self.confirm_plan if action=="suggest" else None)
            elif action=="renderSaved":
                render_saved_preview(p,req["job"],self.progress.emit)
                serialized=json.dumps({"action":action,"job":req["job"],"jobs":recent(p.id)})
                self.busy=False
                self.result.emit(serialized)
                return
            elif action=="approve":
                saved=approve(p,req["caption"],req["category"],req["rating"],self.progress.emit)
            elif action=="reference":
                references.set_enabled(req["key"],req["enabled"])
                saved=req["key"]
            elif action=="benchmark":
                import benchmark
                def update(text):
                    self.progress.emit("Preparing study" if text.startswith("Study folder ") else text)
                benchmark.execute(update,req.get("profile","full"),
                                  resume=req.get("resume"),stop=self.paused.is_set)
            elif action not in ("init","refresh"):
                raise ValueError("Unsupported action.")
            self.current=p.id
            info=response(p)
            if warning:
                info["warning"]=warning
            if saved:
                info["reference"]=saved
            if job:
                report=load(job/"metrics.json")
                info["job"]=job.name
                if report["status"]=="cancelled":
                    action="dismissPlan"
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
        self.setMinimumSize(920,640)
        bounds=QApplication.primaryScreen().availableGeometry()
        self.resize(min(bounds.width()-40,1440), min(bounds.height()-60,955))
        self.view=QWebEngineView(self)
        self.view.setAcceptDrops(False)
        self.setCentralWidget(self.view)
        self.profile=QWebEngineProfile(self.view)
        self.page=StudioPage(self.profile,self.view)
        from PySide6.QtGui import QColor
        self.page.setBackgroundColor(QColor("#14171c"))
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
        self.bridge.preview.stop(wait=True)
        super().closeEvent(event)


def main():
    if sys.platform == "win32":
        # Give this process its own taskbar group, independent of the Python launcher.
        from ctypes import windll
        windll.shell32.SetCurrentProcessExplicitAppUserModelID("MaterialStudio.Desktop")
    app=QApplication(sys.argv)
    app.setApplicationName("Material Studio")
    app.setWindowIcon(QIcon(str(ROOT/"ui/logo.ico")))
    window=Studio()
    window.showMaximized()
    sys.exit(app.exec())


if __name__=="__main__":
    main()
