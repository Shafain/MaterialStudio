"""Persistent Blender process for the editor. Reads local frame descriptions only."""
import json
from pathlib import Path
import sys
import traceback
import bpy

sys.path.insert(0,str(Path(__file__).resolve().parent))
from geometry import subject
from render import build_surface, lighting


def start_scene(job):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene=bpy.context.scene
    scene.render.engine="CYCLES"
    prefs=bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type="OPTIX"
    prefs.refresh_devices()
    for dev in prefs.devices:
        dev.use=dev.type=="OPTIX"
    if not any(dev.use for dev in prefs.devices):
        raise RuntimeError("Blender could not find an OptiX device.")
    scene.cycles.device="GPU"
    scene.cycles.samples=4
    scene.cycles.max_bounces=4
    scene.cycles.use_denoising=True
    scene.cycles.seed=42
    scene.render.use_persistent_data=False
    scene.render.resolution_x=416
    scene.render.resolution_y=468
    scene.render.resolution_percentage=100
    scene.render.image_settings.file_format="PNG"
    scene.render.image_settings.color_mode="RGB"
    scene.view_settings.view_transform="AgX"
    scene.world=bpy.data.worlds.new("Studio fill")
    scene.world.color=(.095,.116,.15)
    old=build_surface("Original RGB", Path(job["source"]))
    targets=subject(job["shape"],old)
    lighting(scene,job["angle"])
    return scene,targets


def picture(scene, path):
    scene.render.filepath=str(path)
    if 'FINISHED' not in bpy.ops.render.render(write_still=True):
        raise RuntimeError("Cycles preview was cancelled.")


def run(folder):
    signature=None
    for line in sys.stdin:
        if line.strip()!="frame":
            break
        try:
            job=json.loads((folder/"frame.json").read_text(encoding="utf-8"))
            key=job["source"],job["shape"],job["angle"]
            if signature!=key:
                scene,targets=start_scene(job)
                picture(scene,folder/"before.png")
                edited=build_surface("Edited",Path(job["source"]),folder/"maps",job["material"])
                for obj,index in targets:
                    obj.data.materials[index]=edited
                signature=key
            else:
                for node in edited.node_tree.nodes:
                    if node.type=="TEX_IMAGE":
                        # Cycles can keep the previous GPU texture after image.reload()
                        # in a persistent session. A new data block invalidates that cache.
                        old=node.image
                        image=bpy.data.images.load(old.filepath,check_existing=False)
                        image.colorspace_settings.name=old.colorspace_settings.name
                        node.image=image
                        if old.users==0:
                            bpy.data.images.remove(old)
                edited.node_tree.update_tag()
                edited.update_tag()
            settings=job["material"]
            nodes=edited.node_tree.nodes
            shader=nodes["Principled BSDF"]
            shader.inputs["Coat Weight"].default_value=settings["coat_weight"]
            shader.inputs["Coat Roughness"].default_value=settings["coat_roughness"]
            next(n for n in nodes if n.type=="BUMP").inputs["Strength"].default_value=settings["height"]
            picture(scene,folder/"after.png")
            outcome={"ok":True}
        except Exception as exc:
            traceback.print_exc()
            outcome={"error":str(exc) or "Cycles preview failed."}
        temp=folder/"done.tmp"
        temp.write_text(json.dumps(outcome),encoding="utf-8")
        temp.replace(folder/"done.json")
        if "error" in outcome:
            break


if __name__=="__main__":
    run(Path(sys.argv[sys.argv.index("--")+1]))
