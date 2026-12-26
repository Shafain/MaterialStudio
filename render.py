"""Build a self-contained Cycles look-development scene in a fresh Blender process."""
import json
from math import radians, cos, sin, pi
from pathlib import Path
import sys
from time import perf_counter

import bpy
from mathutils import Vector


def shader(name, color, roughness, metallic=0, emission=0):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (*color, 1)
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    if emission:
        bsdf.inputs["Emission Color"].default_value = (*color, 1)
        bsdf.inputs["Emission Strength"].default_value = emission
    return mat


def build_surface(name, source, folder=None, params=None):
    mat = shader(name, (0.5, 0.5, 0.5), 0.65)
    tree = mat.node_tree
    bsdf = tree.nodes.get("Principled BSDF")
    bsdf.location = (320, 230)
    tree.nodes.get("Material Output").location = (700, 230)

    def node(kind, label, x, y):
        obj = tree.nodes.new(kind)
        obj.label = label
        obj.location = (x, y)
        return obj

    def texture(path, label, y, data=True):
        tex = node("ShaderNodeTexImage", label, -700, y)
        tex.image = bpy.data.images.load(str(path), check_existing=True)
        tex.image.colorspace_settings.name = "Non-Color" if data else "sRGB"
        return tex.outputs["Color"]

    base = texture(source if folder is None else folder / "basecolor.png", "Base color", 700, False)
    tree.links.new(base, bsdf.inputs["Base Color"])
    if folder is None:
        return mat
    for key, socket, y in [("roughness", "Roughness", 390), ("metalness", "Metallic", 80)]:
        tree.links.new(texture(folder / (key + ".png"), socket, y), bsdf.inputs[socket])
    nm = node("ShaderNodeNormalMap", "Tangent normal", -310, -210)
    tree.links.new(texture(folder / "normal.png", "Normal", -230), nm.inputs["Color"])
    bump = node("ShaderNodeBump", "Subtle relief from estimated height", -30, -280)
    bump.inputs["Distance"].default_value = 0.002
    bump.inputs["Strength"].default_value = params.get("height", 0.12)
    tree.links.new(nm.outputs["Normal"], bump.inputs["Normal"])
    tree.links.new(texture(folder / "height.png", "Relative height from normals", -550), bump.inputs["Height"])
    tree.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    # The protective film follows the broad geometry over the finer surface detail.
    # Leave Coat Normal at its geometric default.
    bsdf.inputs["Coat Weight"].default_value = params["coat_weight"]
    bsdf.inputs["Coat Roughness"].default_value = params["coat_roughness"]
    bsdf.inputs["Coat IOR"].default_value = 1.333
    mat.use_fake_user = True
    return mat


def aim(obj, target):
    obj.rotation_euler = (Vector(target) - obj.location).to_track_quat("-Z", "Y").to_euler()


def area(name, pos, target, color, energy, width, height):
    data = bpy.data.lights.new(name, type="AREA")
    data.shape = "RECTANGLE"
    data.energy, data.color = energy, color
    data.size, data.size_y = width, height
    obj = bpy.data.objects.new(name, data)
    bpy.context.collection.objects.link(obj)
    obj.location = pos
    aim(obj, target)


def lighting(scene, angle=-31):
    # A continuous studio sweep, with a key, a rim and reflected light.
    mat = shader("Seamless studio", (0.125,0.143,0.163),0.74)
    curve=[(-12,0), (1.0,0)]
    for i in range(1,51):
        a=pi*i/100
        curve.append((1+1.65*sin(a),1.65*(1-cos(a))))
    curve.append((2.65,12))
    verts=[(x,y,z) for y,z in curve for x in (-20,20)]
    faces=[(i,i+1,i+3,i+2) for i in range(0,len(verts)-2,2)]
    mesh=bpy.data.meshes.new("Sweep")
    mesh.from_pydata(verts,[],faces)
    for f in mesh.polygons:
        f.use_smooth=True
    mesh.materials.append(mat)
    bpy.context.collection.objects.link(bpy.data.objects.new("Studio sweep",mesh))
    bpy.ops.object.camera_add(location=(0,-7.5,1.98))
    cam=bpy.context.object
    cam.name="Comparison camera"
    scene.camera=cam
    cam.data.type="ORTHO"
    cam.data.ortho_scale=2.34
    aim(cam,(0,0,1.055))
    azimuth = radians(angle)
    area("Key",(4.48*sin(azimuth),-4.48*cos(azimuth),4.4),(0,0,1.2),(1.0,0.90,0.81),310,2.1,3.8)
    area("Silk strip",(2.5,-1.45,2.65),(0,0,1.1),(0.66,0.78,1.0),124,0.57,2.65)
    area("Backlight",(-2.0,1.5,3.5),(0,0,1.6),(0.75,0.85,1.0),280,1.0,2.6)
    area("Soft fill",(0,-4.6,1.12),(0,0,0.92),(0.86,0.93,1.0),54,2.5,1.7)
    area("Backdrop",(0,1.38,1.02),(0,2.6,1.7),(0.88,0.87,0.84),80,4.8,1.35)


def arrange_pair(scene, group, targets, previous):
    original=bpy.data.collections.new("01  Original")
    updated=bpy.data.collections.new("02  Remastered")
    scene.collection.children.link(original)
    scene.collection.children.link(updated)
    paired={}
    for obj in group:
        other=obj.copy()
        if obj in [o for o,i in targets]:
            other.data=obj.data.copy()
        paired[obj]=other
        original.objects.link(other)
        other.name="Before | "+obj.name
        obj.name="After | "+obj.name
        updated.objects.link(obj)
        for coll in list(obj.users_collection):
            if coll!=updated:
                coll.objects.unlink(obj)
        obj.location.x+=1.04
        other.location.x-=1.04
    for (obj,i),mat in zip(targets,previous):
        paired[obj].data.materials[i]=mat
    scene.camera.data.ortho_scale=4.16
    scene.render.resolution_x*=2
    bpy.ops.object.select_all(action="DESELECT")
    first=targets[0][0]
    bpy.context.view_layer.objects.active=first
    first.select_set(True)
    for screen in bpy.data.screens:
        for editor in screen.areas:
            if editor.type=="VIEW_3D":
                space=editor.spaces.active
                space.region_3d.view_perspective="CAMERA"
                space.region_3d.view_camera_zoom=6
                space.shading.color_type="TEXTURE"
                space.overlay.show_overlays=False
    scene.render.filepath="//pair.png"


def render_scene():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from geometry import subject
    job=json.loads(Path(sys.argv[sys.argv.index("--")+1]).read_text(encoding="utf-8"))
    out, src=Path(job["out"]), Path(job["source"])
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene=bpy.context.scene
    scene.name="Material comparison"
    scene.render.engine="CYCLES"
    prefs=bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type="OPTIX"
    prefs.refresh_devices()
    devices=[]
    for dev in prefs.devices:
        dev.use=dev.type=="OPTIX"
        if dev.use:
            devices.append(dev.name)
    if not devices:
        raise RuntimeError("No OptiX device found. Check your NVIDIA driver and Blender installation.")
    scene.cycles.device="GPU"
    scene.cycles.samples=job["samples"]
    scene.cycles.preview_samples=24
    scene.cycles.use_preview_denoising=True
    scene.cycles.use_denoising=True
    scene.cycles.max_bounces=6
    scene.cycles.seed=42
    scene.render.resolution_x=job["width"]//2
    scene.render.resolution_y=job["width"]*9//16
    view_height=scene.render.resolution_y
    scene.render.resolution_percentage=100
    scene.render.image_settings.file_format="PNG"
    scene.render.image_settings.color_mode="RGB"
    scene.view_settings.view_transform="AgX"
    scene.world=bpy.data.worlds.new("Studio fill")
    scene.world.color=(0.095,0.116,0.15)
    old=build_surface("Original RGB",src)
    targets=subject(job["subject"],old)
    previous=[ob.data.materials[index] for ob,index in targets]
    group=list(scene.objects)
    lighting(scene, job.get("angle",-31))
    new=build_surface("Remastered surface",src,out/"maps",job["material"])
    timings={}
    def render(label):
        scene.render.filepath=str(out/(label+".png"))
        start=perf_counter()
        bpy.ops.render.render(write_still=True)
        timings[label]=round(perf_counter()-start,3)
    if job["include_before"]:
        render("before")
    for obj,index in targets:
        obj.data.materials[index]=new
    render("preview")
    if not job.get("save_scene", True):
        return
    arrange_pair(scene,group,targets,previous)
    scene["Usage"] = "Original at left. Remaster at right. Press Z and choose Rendered for live Cycles."
    scene["Material settings"] = json.dumps(job["material"])
    if job.get("desktop"):
        bpy.context.window.workspace.name = "Live comparison"
        scene.camera.data.ortho_scale = 4.4
        scene.render.resolution_y = round(scene.render.resolution_x * .56)
        for space_area in bpy.context.screen.areas:
            if space_area.type == 'VIEW_3D':
                space_area.spaces.active.region_3d.view_camera_zoom = 10
    bpy.ops.file.pack_all()
    for im in bpy.data.images:
        if im.packed_file:
            im.filepath_raw="//textures/"+Path(im.filepath).name
    bpy.context.preferences.filepaths.save_version=0
    bpy.ops.wm.save_as_mainfile(filepath=str(out/"material.blend"),compress=True)
    meta={"blender":bpy.app.version_string,"devices":devices,"backend":"Cycles OptiX",
          "render_seconds":timings,"samples":job["samples"],"width":job["width"]//2,
          "height":view_height,"packed":True,"target_slots":len(targets),
          "previous_materials":[m.name for m in previous]}
    (out/"render.json").write_text(json.dumps(meta,indent=2),encoding="utf-8")


if __name__=="__main__":
    render_scene()


