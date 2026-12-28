"""Blender background check for the study's locally generated comparison scenes."""
import json
from pathlib import Path
import sys

import bpy


def verify(path):
    opened=bpy.ops.wm.open_mainfile(filepath=str(path),load_ui=False,use_scripts=False)
    if "FINISHED" not in opened:
        raise ValueError("Scene did not open")
    scene=bpy.context.scene
    if scene.render.engine!="CYCLES" or scene.camera is None or scene.cycles.samples!=32:
        raise ValueError("Unexpected renderer, camera or sampling")
    for prefix,material,count in [("Before | ","Original RGB",1),("After | ","Remastered surface",5)]:
        targets=[obj for obj in scene.objects if obj.type=="MESH" and obj.name.startswith(prefix)]
        if not any(slot.material and slot.material.name==material for obj in targets for slot in obj.material_slots):
            raise ValueError("Missing target with "+material)
        tree=bpy.data.materials[material].node_tree
        textures=[node.image for node in tree.nodes if node.type=="TEX_IMAGE"]
        if len(textures)!=count or not all(im and im.packed_file and im.packed_file.size for im in textures):
            raise ValueError("Missing packed images in "+material)
        shader=tree.nodes.get("Principled BSDF")
        required=["Base Color"] if count==1 else ["Base Color","Normal","Roughness","Metallic"]
        if not shader or any(not shader.inputs[socket].is_linked for socket in required):
            raise ValueError("Missing shader connections in "+material)


if __name__=="__main__":
    manifest=Path(sys.argv[sys.argv.index("--")+1])
    results={}
    for key,scene in json.loads(manifest.read_text(encoding="utf-8")).items():
        try:
            verify(Path(scene))
            results[key]=True
        except Exception as error:
            print(f"Failed {key}: {error}",flush=True)
            results[key]=False
    manifest.with_suffix(".checked").write_text(json.dumps(results),encoding="utf-8")
