"""Session-only controls for exported scenes, launched by Open in Blender."""
import bpy
from bpy.props import EnumProperty


def show_scene(scene,mode):
    """Align either material to the same position for an A/B lighting comparison."""
    for obj in scene.objects:
        before=obj.name.startswith("Before | ")
        if not before and not obj.name.startswith("After | "):
            continue
        if "paired_x" not in obj:
            obj["paired_x"]=obj.location.x
        if mode=="PAIR":
            obj.location.x=obj["paired_x"]
        else:
            obj.location.x=obj["paired_x"]+(1.04 if before else -1.04)
        hidden=(mode=="BEFORE" and not before) or (mode=="AFTER" and before)
        obj.hide_render=hidden
        obj.hide_set(hidden)
    scene["studio_view"]=mode
    scene.camera.data.ortho_scale=4.4 if mode=="PAIR" else 4.05


class STUDIO_OT_compare(bpy.types.Operator):
    bl_idname="studio.compare"
    bl_label="Compare materials"
    bl_description="Put the selected material in the center of the same lighting setup"
    mode: EnumProperty(items=[("PAIR","Both",""),("BEFORE","Original",""),("AFTER","Edited","")])

    def execute(self,context):
        show_scene(context.scene,self.mode)
        return {'FINISHED'}


def controls(self,context):
    if not (context.scene and "Material settings" in context.scene):
        return
    row=self.layout.row(align=True)
    for choice,title in [("BEFORE","Original"),("PAIR","Both"),("AFTER","Edited")]:
        row.operator("studio.compare",text=title,
                     depress=context.scene.get("studio_view","PAIR")==choice).mode=choice


def start():
    scene=bpy.context.scene
    if "Material settings" not in scene:
        return
    prefs=bpy.context.preferences
    prefs.use_preferences_save=False
    addons=prefs.addons["cycles"].preferences
    try:
        addons.compute_device_type="OPTIX"
        addons.refresh_devices()
        for device in addons.devices:
            device.use=device.type=="OPTIX"
        available=any(d.use for d in addons.devices)
    except (RuntimeError,TypeError):
        available=False
    scene.render.engine="CYCLES"
    scene.cycles.device="GPU" if available else "CPU"
    scene.cycles.preview_samples=16
    scene.cycles.use_preview_denoising=True
    bpy.utils.register_class(STUDIO_OT_compare)
    bpy.types.VIEW3D_HT_header.prepend(controls)
    for win in bpy.context.window_manager.windows:
        for area in win.screen.areas:
            if area.type!='VIEW_3D':
                continue
            space=area.spaces.active
            space.region_3d.view_perspective='CAMERA'
            space.region_3d.view_camera_zoom=12
            space.overlay.show_overlays=False
            space.shading.type='RENDERED'
            space.shading.use_scene_lights_render=True
            space.shading.use_scene_world_render=True
            area.tag_redraw()
    return None


if __name__=="__main__":
    if bpy.app.background:
        start()
    else:
        bpy.app.timers.register(start, first_interval=.35)
