"""Exercise Material Studio popups, run selection and CSV export in a hidden Qt window."""
import csv
import json
from pathlib import Path
import shutil
import sys
import tempfile
import time
from unittest.mock import patch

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
    earlier=job.parent/"extraction"
    earlier.mkdir(parents=True)
    profile=json.loads((folder/"assets/marble/chord.json").read_text(encoding="utf8"))
    extract=dict(project_id="marble",method="extract",action="extract",status="complete",
                 stages=[dict(name="chord",status="ok")],cached=False,chord=profile,turns=[])
    (earlier/"metrics.json").write_text(json.dumps(extract),encoding="utf8")
    other=job.parent/"other-project"
    other.mkdir()
    (other/"metrics.json").write_text(json.dumps(dict(extract,project_id="nickel")),encoding="utf8")
    (job / "pass-0").mkdir(parents=True)
    shutil.copyfile(folder / "assets/marble.png", job / "pass-0/preview.png")
    material = json.loads((folder / "demo/settings.json").read_text(encoding="utf8"))["material"]
    item = {"pass": 1, "material": material, "points": 16,
            "scores": {"adherence": 4, "detail": 4, "plausibility": 4},
            "observation": "Sample details. " * 50}
    candidates = [{**item, "pass":i, "material":dict(material,roughness=value), "midpoint":i==3}
                  for i,value in enumerate([.47,.15,.31],1)]
    record = dict(project_id="marble", action="suggest", method="B4", status="complete",
                  cached=True, chord=profile, rag=True, embedding_input_tokens=18,
                  turns=[dict(phase="plan",input_tokens=150,output_tokens=6)],
                  workflow_version=9, elapsed_s=1, revisions=2, selected_pass=1, passes=candidates,
                  roughness_trial=dict(status="scored",roughness=.31,endpoints=[.15,.47],points=11.5),
                  selection_reason="Test selection.",material=candidates[0]["material"])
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
    js("""window.chooseRun=id=>{el('runs').value=id;el('runs').dispatchEvent(new Event('change'))};
          chooseRun('sample')""")
    wait_for("el('passes').querySelector('.candidate')!==null")
    assert js("""el('runtime').textContent.includes('Qwen 156 · Nomic 18 · CHORD 0') &&
              el('total').textContent.includes('Qwen 156 · Nomic 18 · CHORD 0') &&
              !el('metrics').querySelector('.clip-chart')""")
    js("chooseRun('extraction')")
    assert js("""el('runtime').textContent.includes('Qwen 0 · Nomic 0 · CHORD ≈13') &&
              el('total').textContent.includes('CHORD ≈13') && !!el('metrics').querySelector('.clip-chart')""")
    import app
    target=app.ROOT/"all runs.csv"
    with patch.object(app,"token_destination",side_effect=[None,target]):
        js("el('tokens').click()")
        wait_for("!el('tokens').closest('[inert]') && !document.querySelector('dialog[open]')")
        spin(.15)
        assert not target.exists()
        js("el('tokens').click()")
        wait_for("el('status').textContent.includes('Saved 3 runs')",10)
    with target.open(encoding="utf-8-sig",newline="") as stream:
        rows={row["run_id"]:row for row in csv.DictReader(stream)}
    assert set(rows)=={"sample","extraction","other-project"}
    assert rows["sample"]["qwen_total_tokens"]=="156" and rows["extraction"]["chord_clip_input_tokens"]=="13"
    assert js("el('runs').value==='extraction' && el('runtime').textContent.includes('CHORD ≈13')")
    js("chooseRun('sample')")
    print("Verified single-run counters, cached CHORD, cancellation and CSV across projects")
    assert js("""el('passes').querySelectorAll('.candidate').length===3 &&
              el('passes').textContent.includes('Why Pass 1 was selected') &&
              el('passes').textContent.includes('first tied at 11.5/20') &&
              el('passes').textContent.includes('Pass 3 tested roughness 0.31')""")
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
    # Drive the real workflow selector, bridge and saved run labels in the temporary project.
    import engine
    def sample_render(run, project, material):
        (run.path/"pass-0").mkdir()
        shutil.copyfile(project.source,run.path/"pass-0/comparison.png")

    with patch.object(engine.advisor, "ensure_models", return_value={}), \
         patch.object(engine, "raw_means", return_value=(.47,.0015)), \
         patch.object(engine.references, "retrieve",
                      side_effect=lambda p,r,data:r.update(guidance=engine.guidance.requirements(p,r["preset"]))), \
         patch.object(engine, "decision", side_effect=lambda run,p,current:(
             current.model_copy(update={"roughness":.25}),"Test edit","apply_material")), \
         patch.object(engine, "render_once", side_effect=sample_render):
        for mode in ["B2","ALL"]:
            js(f"""document.querySelector('nav [data-to=edit]').click();
                el('method').value='{mode}';el('method').dispatchEvent(new Event('change'));
                el('suggest').click()""")
            wait_for("el('plan').open", 10)
            correct = js("el('planworkflow').textContent").startswith(mode+" · ")
            baseline = js("""el('targets').rows[0].cells[1].textContent==='0.47' &&
                el('targets').rows[1].cells[1].textContent==='0.0015'""")
            js("el('proceed').click()")
            wait_for("el('result').open", 10)
            assert js("el('runtime').textContent.includes('Qwen 0') && el('choice').textContent.includes('Run tokens · Qwen 0')")
            assert correct and js("el('resulttitle').textContent").startswith(mode+" · ")
            js("el('lablink').click()")
            wait_for(f"el('runheading').textContent.startsWith('{mode} · ')")
            assert baseline and js("""(()=>{const rows=el('changetable').querySelector('table').rows;
                return rows[0].cells[1].textContent==='CHORD start' &&
                    rows[1].cells[1].textContent==='0.47' && rows[1].cells[3].textContent==='0.25' &&
                    rows[2].cells[1].textContent==='0.0015'})()""")
    print("Verified B2 and ALL labels and independent CHORD starts in plan and Lab")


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
