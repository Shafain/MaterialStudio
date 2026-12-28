"""One background Cycles session, with the most recent slider edit taking precedence."""
import json
import subprocess
import threading
import time
from tempfile import TemporaryDirectory
from pathlib import Path

from projects import DATA, SHAPES, bake, encoded
from runtime import ROOT, blender_path, dump, load, exclusive_gpu


class Preview:
    def __init__(self, emit):
        self.emit=emit
        self.cv=threading.Condition()
        self.pending=None
        self.thread=None
        self.stopping=False

    def submit(self,project,key):
        with self.cv:
            self.pending=(project,key)
            if self.thread is None:
                self.start_locked()
            self.cv.notify_all()

    def start_locked(self):
        self.stopping=False
        self.thread=threading.Thread(target=self.loop,daemon=True)
        self.thread.start()

    def stop(self,wait=False):
        with self.cv:
            self.pending=None
            self.stopping=True
            self.cv.notify_all()
            thread=self.thread
        if wait and thread:
            thread.join(timeout=12)
            if thread.is_alive():
                raise RuntimeError("Cycles is still releasing the GPU. Try again in a moment.")

    def loop(self):
        key=None
        try:
            with self.cv:
                if not self.pending or self.stopping:
                    return
                key=self.pending[1]
            with exclusive_gpu(),TemporaryDirectory(prefix="preview-",dir=DATA) as tmp:
                folder=Path(tmp)
                args=[blender_path(),"--background","--factory-startup","--disable-autoexec",
                      "--python-exit-code","1","--python",ROOT/"cycles_worker.py","--",folder]
                with (folder/"cycles.log").open("w",encoding="utf-8") as log:
                    proc=subprocess.Popen(list(map(str,args)),stdin=subprocess.PIPE,stdout=log,stderr=subprocess.STDOUT,
                                          creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
                    try:
                        while True:
                            with self.cv:
                                self.cv.wait_for(lambda:self.stopping or self.pending is not None,timeout=40)
                                if self.stopping or self.pending is None:
                                    return
                                p,key=self.pending
                                self.pending=None
                            start=time.monotonic()
                            bake(p,p.surface,folder/"maps",512)
                            if self.stopping:
                                return
                            if self.pending:
                                continue
                            dump(folder/"frame.json",dict(source=str(p.source),shape=SHAPES[p.shape],
                                                         angle=p.angle,material=p.surface.model_dump()))
                            result=folder/"done.json"
                            result.unlink(missing_ok=True)
                            proc.stdin.write(b"frame\n")
                            proc.stdin.flush()
                            while not result.is_file():
                                if self.stopping:
                                    return
                                if proc.poll() is not None:
                                    raise RuntimeError("The Blender preview stopped. Check OptiX and available GPU memory.")
                                if time.monotonic()-start>90:
                                    raise RuntimeError("Blender did not return a frame within 90 seconds.")
                                time.sleep(.04)
                            error=load(result).get("error")
                            if error:
                                raise RuntimeError(error)
                            if self.pending is None and not self.stopping:
                                self.emit(json.dumps(dict(key=key,before=encoded(folder/"before.png",512),
                                    after=encoded(folder/"after.png",512),seconds=round(time.monotonic()-start,2))))
                    finally:
                        try:
                            proc.stdin.close()
                            proc.wait(timeout=4)
                        except (OSError,subprocess.TimeoutExpired):
                            if proc.poll() is None:
                                proc.kill()
                                proc.wait()
        except Exception as exc:
            with self.cv:
                if self.pending:
                    key=self.pending[1]
                    self.pending=None
                if not self.stopping:
                    self.emit(json.dumps({"key":key,"error":str(exc)[:350]}))
        finally:
            with self.cv:
                self.thread=None
                if self.pending:
                    self.start_locked()
