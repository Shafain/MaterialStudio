"""UV-mapped Blender subjects for the live material comparison."""
from math import radians

import bpy


def swatch(mat):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=128,ring_count=96,radius=0.83,location=(0,0,1.05))
    obj=bpy.context.object
    obj.name="Material sphere"
    bpy.ops.object.shade_smooth()
    for loop in obj.data.uv_layers.active.data:
        loop.uv.x *= 2
    obj.data.materials.append(mat)
    return [(obj,0)]


def subject(shape, old):
    if shape in {"plane", "cube"}:
        if shape == "plane":
            bpy.ops.mesh.primitive_plane_add(size=1.72, location=(0,0,1.05),
                                              rotation=(radians(82.96),0,0))
            ob = bpy.context.object
            ob.name = "Material plane"
        else:
            bpy.ops.mesh.primitive_cube_add(size=1.24, location=(0,0,1.05),
                                             rotation=(radians(14),0,radians(39.5)))
            ob = bpy.context.object
            ob.name = "Material cube"
            # Use the whole image on each face rather than a sparse cube net.
            layer = ob.data.uv_layers.active.data
            for face in ob.data.polygons:
                for idx, uv in zip(face.loop_indices, [(0,0),(1,0),(1,1),(0,1)]):
                    layer[idx].uv = uv
            bevel = ob.modifiers.new("Soft edges", "BEVEL")
            bevel.width, bevel.segments = 0.035, 5
            ob.modifiers.new("Weighted normals", "WEIGHTED_NORMAL")
        ob.data.materials.append(old)
        return [(ob, 0)]
    if shape=="sphere":
        return swatch(old)
    raise ValueError("Unsupported preview shape.")
