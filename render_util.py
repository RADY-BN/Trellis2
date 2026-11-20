"""Small Cycles render helpers for comparing meshes (clay + wireframe, or textured). Used by remesh_compare.py."""
import math

import bpy
import numpy as np
from mathutils import Vector


def _clay_material(wire=True):
    m = bpy.data.materials.get("_clay_wire" if wire else "_clay")
    if m:
        return m
    m = bpy.data.materials.new("_clay_wire" if wire else "_clay")
    m.use_nodes = True
    nt = m.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    clay = nt.nodes.new("ShaderNodeBsdfDiffuse")
    clay.inputs["Color"].default_value = (0.78, 0.76, 0.72, 1)
    if not wire:
        nt.links.new(clay.outputs[0], out.inputs["Surface"])
        return m
    dark = nt.nodes.new("ShaderNodeEmission")
    dark.inputs["Color"].default_value = (0.05, 0.12, 0.35, 1)
    dark.inputs["Strength"].default_value = 1.0
    wf = nt.nodes.new("ShaderNodeWireframe")
    wf.use_pixel_size = True
    wf.inputs["Size"].default_value = 0.6
    mix = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(wf.outputs[0], mix.inputs["Fac"])
    nt.links.new(clay.outputs[0], mix.inputs[1])
    nt.links.new(dark.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs["Surface"])
    return m


def _setup_world():
    sc = bpy.context.scene
    if sc.world is None:
        sc.world = bpy.data.worlds.new("w")
    w = sc.world
    w.use_nodes = True
    bg = w.node_tree.nodes.get("Background")
    bg.inputs["Color"].default_value = (0.9, 0.92, 0.95, 1)
    bg.inputs["Strength"].default_value = 0.55
    if "_sun" not in bpy.data.objects:
        sd = bpy.data.lights.new("_sun", 'SUN')
        sd.energy = 3.2
        sd.angle = math.radians(8)
        so = bpy.data.objects.new("_sun", sd)
        sc.collection.objects.link(so)
        so.rotation_euler = (math.radians(50), 0, math.radians(30))


def render_views(obj, path_prefix, views=((45, 22), (225, 22)), res=640, samples=24, mode="clay",
                 bbox=None):
    """Render obj from each (azimuth, elevation) in degrees; saves <prefix>_<az>.png. mode: clay | wire | tex.
    Hides every other mesh. bbox = (lo, hi) to frame several models the same way."""
    sc = bpy.context.scene
    sc.render.engine = 'CYCLES'
    sc.cycles.device = 'CPU'
    sc.cycles.samples = samples
    try:
        sc.cycles.use_denoising = False
    except AttributeError:
        pass
    sc.render.resolution_x = sc.render.resolution_y = res
    sc.render.film_transparent = False
    sc.view_settings.view_transform = 'Standard'
    _setup_world()
    hidden = []
    for o in sc.objects:
        if o.type == 'MESH' and o is not obj and not o.hide_render:
            o.hide_render = True
            hidden.append(o)
    saved_mats = None
    if mode in ("clay", "wire"):
        saved_mats = [s.material for s in obj.material_slots]
        mat = _clay_material(wire=(mode == "wire"))
        if not obj.material_slots:
            obj.data.materials.append(mat)
        for s in obj.material_slots:
            s.material = mat
    if bbox is None:
        V = np.array([obj.matrix_world @ v.co for v in obj.data.vertices])
        lo, hi = V.min(0), V.max(0)
    else:
        lo, hi = bbox
    c = Vector(((lo + hi) / 2).tolist())
    rad = float(np.linalg.norm(hi - lo)) / 2
    cam_d = bpy.data.cameras.get("_cam") or bpy.data.cameras.new("_cam")
    cam_d.type = 'ORTHO'
    cam_d.ortho_scale = 2.05 * rad
    cam_d.clip_end = 100 * rad
    cam = bpy.data.objects.get("_cam") or bpy.data.objects.new("_cam", cam_d)
    if cam.name not in sc.collection.objects:
        sc.collection.objects.link(cam)
    sc.camera = cam
    out = []
    for az, el in views:
        a, e = math.radians(az), math.radians(el)
        d = Vector((math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)))
        cam.location = c + d * (4 * rad)
        cam.rotation_euler = (-d).to_track_quat('-Z', 'Y').to_euler()
        p = f"{path_prefix}_{az:03d}.png"
        sc.render.filepath = p
        bpy.ops.render.render(write_still=True)
        out.append(p)
    if saved_mats is not None:
        for s, m in zip(obj.material_slots, saved_mats):
            s.material = m
    for o in hidden:
        o.hide_render = False
    return out
