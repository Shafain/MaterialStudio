"""Exercise Material Studio popups in a hidden Qt window using the bundled sample."""
import json
from pathlib import Path
import shutil
import sys
import tempfile
import time

from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import QApplication

from pack import PUBLIC, ROOT


def prepare(folder):
    # Load the actual app with an empty project store and no private run history.
    for name in PUBLIC:
        if name.startswith(("ui/", "assets/")) or name.endswith((".py", ".json")):
            dest = folder / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, dest)
    job = folder / "data/runs/sample"
    (job / "pass-0").mkdir(parents=True)
    shutil.copyfile(folder / "assets/marble.png", job / "pass-0/preview.png")
    material = json.loads((folder / "demo/settings.json").read_text(encoding="utf8"))["material"]
    item = {"pass": 1, "material": material, "points": 16,
            "scores": {"adherence": 4, "detail": 4, "plausibility": 4},
            "observation": "Sample details. " * 50}
    record = dict(project_id="marble", action="suggest", method="B4", status="complete",
                  elapsed_s=1, revisions=0, selected_pass=1, passes=[item], material=material)
    (job / "metrics.json").write_text(json.dumps(record), encoding="utf8")


def check(window):
    def spin(seconds):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            QApplication.processEvents()
            time.sleep(.005)

    def js(script):
        result = []
        window.page.runJavaScript(script, result.append)
        end = time.monotonic() + 8
        while not result:
            spin(.01)
            if time.monotonic() > end:
                raise TimeoutError(script)
        return result[0]

    def wait_for(condition, timeout=4):
        end = time.monotonic() + timeout
        while not js(condition):
            if time.monotonic() > end:
                raise TimeoutError(condition)
            spin(.05)

    wait_for("!!document.querySelector('#sx-runtime')?.textContent && !document.querySelector('dialog[open]')", 15)
    js("""window.el = id=>document.getElementById('sx-'+id);
          document.querySelector('nav [data-to=lab]').click();
          window.openPass = ()=>el('passes').querySelector('.candidate').click();
          window.bodyPane=el('passbody');window.moves=0;window.hovers=0;
          document.addEventListener('pointermove',()=>{
            moves++;if(el('usepass').matches(':hover'))hovers++
          })""")
    wait_for("el('passes').querySelector('.candidate')!==null")
    for width, height in [(920, 640), (1504, 830)]:
        window.resize(width, height)
        spin(.15)
        js("openPass()")
        wait_for("el('inspect').matches(':modal') && el('passimage').naturalWidth>0")
        js("bodyPane.querySelector('summary').click();bodyPane.scrollTop=bodyPane.scrollHeight;moves=hovers=0")
        spin(.1)
        assert js("""bodyPane.scrollTop>0 && el('closepass').getBoundingClientRect().top>=0 &&
            el('usepass').getBoundingClientRect().bottom<=innerHeight""")
        x, y = json.loads(js("""JSON.stringify((()=>{const r=el('usepass').getBoundingClientRect();
            return [r.left+r.width/2,r.top]})())"""))
        target = window.view.focusProxy()
        button = Qt.MouseButton.NoButton
        for i in range(40):
            # Send events only to this view. Do not move the desktop cursor.
            pos = QPoint(round(x+i), round(y+(10 if i%4<2 else -10)))
            event = QMouseEvent(QEvent.Type.MouseMove, QPointF(pos), QPointF(target.mapToGlobal(pos)),
                                button, button, Qt.KeyboardModifier.NoModifier)
            QApplication.sendEvent(target, event)
            spin(.02)
            assert js(f"el('inspect').matches(':modal') && Math.abs(el('usepass').getBoundingClientRect().top-{y})<1")
        assert js("moves>0 && hovers>0 && hovers<moves")
        js("el('closepass').click();openPass()")
        spin(.1)
        assert js("el('inspect').open && !bodyPane.scrollTop && !el('inspect').scrollTop")
        js("el('closepass').click()")
        print(f"Pass viewer hover, controls and reopen OK at {width} x {height}")
    for name in ["inspect", "plan", "alert", "result", "blind", "wait"]:
        js(f"el('{name}').showModal()")
        assert js("""(()=>{let dialog=document.querySelector('dialog:modal');
            return dialog && getComputedStyle(dialog,'::backdrop').backdropFilter==='none'})()""")
        js("document.querySelector('dialog:modal').close()")
    print("Checked all six dialog backdrops")


def main():
    with tempfile.TemporaryDirectory() as temp:
        folder = Path(temp)
        prepare(folder)
        sys.path.insert(0, temp)
        import app
        assert app.ROOT == folder.resolve()
        qt = QApplication([])
        window = app.Studio()
        window.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
        window.show()
        try:
            check(window)
        finally:
            window.close()
            qt.processEvents()
            logs = [log.read_text(encoding="utf8")[-800:] for log in (folder / "data").glob("*.log")]
            if logs:
                raise RuntimeError("\n".join(logs))


if __name__ == "__main__":
    main()
