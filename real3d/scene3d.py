"""Blender objects from track3d.py data; shared by sim3d.py and render3d.py so both build exactly
the same geometry."""
import math

import bmesh
import bpy
from mathutils import Matrix, Vector


def clear():
    for ob in list(bpy.data.objects):
        bpy.data.objects.remove(ob, do_unlink=True)


def _mesh(name, bm, smooth=False):
    if smooth:
        for f in bm.faces:
            f.smooth = True
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    return me


def box_mesh(name, size):
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Diagonal(Vector((*size, 1.0))))
    return _mesh(name, bm)


def cylinder_mesh(name, r, h, segments=24):
    """Upright (axis z), capped; round sides shaded smooth, flat caps."""
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, segments=segments, radius1=r, radius2=r, depth=h)
    for f in bm.faces:
        f.smooth = abs(f.normal.z) < 0.5
    return _mesh(name, bm)


def tube_mesh(name, r_bot, r_top, h, segments=48):
    """Open cone or cylinder (no caps): the funnel's rim."""
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=False, segments=segments, radius1=r_bot, radius2=r_top, depth=h)
    return _mesh(name, bm, smooth=True)


def vortex_mesh(name, r_top, r_bot, k, rings=16, segments=48):
    """Vortex funnel surface z = -k (1/r - 1/r_top): flat-ish at the rim, nearly vertical at the
    hole. Rings are spaced geometrically, closer together where the wall bends fastest."""
    bm = bmesh.new()
    loops = []
    for i in range(rings + 1):
        r = r_top * (r_bot / r_top) ** (i / rings)
        z = -k * (1 / r - 1 / r_top)
        loops.append([bm.verts.new((r * math.cos(2 * math.pi * j / segments),
                                    r * math.sin(2 * math.pi * j / segments), z)) for j in range(segments)])
    for a, b in zip(loops, loops[1:]):
        for j in range(segments):
            bm.faces.new((a[j], a[(j + 1) % segments], b[(j + 1) % segments], b[j]))
    return _mesh(name, bm, smooth=True)


def plate_mesh(name, outline, t):
    """A flat board: a convex outline [(x, y), ...] in the plane z = 0, t thick, its top at z = 0."""
    bm = bmesh.new()
    top = [bm.verts.new((x, y, 0.0)) for x, y in outline]
    low = [bm.verts.new((x, y, -t)) for x, y in outline]
    bm.faces.new(top)
    bm.faces.new(low[::-1])
    for i in range(len(outline)):
        j = (i + 1) % len(outline)
        bm.faces.new((top[i], low[i], low[j], top[j]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return _mesh(name, bm)


def sweep_mesh(name, profile, closed, rho, dz, th0, th1, segs, second=None):
    """A profile [(u, w), ...] swept around the z axis: u metres outside radius rho and w above a
    centre line that sinks dz per radian, clockwise seen from above, from angle th0 to th1. A closed
    profile is a solid with end caps; the strips listed in second, each from an angle on, and the caps get
    material slot 1, the rest slot 0. An open profile is a bare strip: an invisible wall."""
    second = {int(j): a for j, a in (second or {}).items()}         # JSON has strings for keys
    bm = bmesh.new()
    rings = []
    for i in range(segs + 1):
        a = th0 + (th1 - th0) * i / segs
        rings.append([bm.verts.new(((rho + u) * math.cos(a), -(rho + u) * math.sin(a), w - dz * a)) for u, w in profile])
    n = len(profile)
    for i, (a, b) in enumerate(zip(rings, rings[1:])):
        for j in range(n if closed else n - 1):
            f = bm.faces.new((a[j], b[j], b[(j + 1) % n], a[(j + 1) % n]))
            f.material_index = int(j in second and th0 + (th1 - th0) * (i + 0.5) / segs >= second[j])
    if closed:
        for cap in (rings[0], rings[-1]):
            bm.faces.new(cap).material_index = 1 if second else 0
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = _mesh(name, bm, smooth=True)
    me.set_sharp_from_angle(angle=math.radians(35))
    return me


def sphere_mesh(name, r):
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=48, v_segments=24, radius=r)
    return _mesh(name, bm, smooth=True)


def lift_driver(ob, anim, sub):
    """The start gate: slides anim['dist'] along anim['dir'] over anim['frames'] frames from frame
    anim['frame'] (counted from 1, sub Blender frames each), at constant speed. Drivers, because keyframes
    inserted from Python ease in and out."""
    for axis in range(3):
        base = ob.location[axis]
        drv = ob.driver_add("location", axis).driver
        drv.type = "SCRIPTED"
        drv.expression = (f"{base!r} + {anim['dist'] * anim['dir'][axis]!r} * "
                          f"min(1.0, max(0.0, ((frame - 1) / {sub} + 1 - {anim['frame']}) / {anim['frames']}))")


def build_parts(parts, mats=None, sub=1):
    """One object per part, in list order. mats maps material names to materials (the simulation
    passes None: it never renders). sub: how many frames of the scene make one of the race."""
    scene = bpy.context.scene
    objs = []
    for i, p in enumerate(parts):
        kind = p["kind"]
        if kind == "box":
            me = box_mesh(f"box{i}", p["size"])
        elif kind == "cyl":
            me = cylinder_mesh(f"cyl{i}", p["r"], p["h"])
        elif kind == "ring":
            me = tube_mesh(f"ring{i}", p["r"], p["r"], p["h"])
        elif kind == "vortex":
            me = vortex_mesh(f"vortex{i}", p["r_top"], p["r_bot"], p["k"])
        elif kind == "plate":
            me = plate_mesh(f"plate{i}", p["outline"], p["t"])
        elif kind == "sweep":
            me = sweep_mesh(f"sweep{i}", p["profile"], p["closed"], p["rho"], p["dz"], p["th0"], p["th1"], p["segs"],
                            p.get("second"))
        else:
            raise ValueError(f"unknown part kind {kind}")
        if mats is not None:
            me.materials.append(mats[p["mat"]])
            if "mat2" in p:
                me.materials.append(mats[p["mat2"]])
        ob = bpy.data.objects.new(f"{kind}{i}", me)
        ob.rotation_mode = "QUATERNION"
        ob.location = p["loc"]
        ob.rotation_quaternion = p["rot"]
        ob.hide_render = not p["render"]
        scene.collection.objects.link(ob)
        if "anim" in p:
            lift_driver(ob, p["anim"], sub)
        objs.append(ob)
    return objs


def marbles(names, radius, starts, mats=None):
    scene = bpy.context.scene
    obs = []
    for name, loc in zip(names, starts):
        me = sphere_mesh("marble_" + name, radius)
        if mats is not None:
            me.materials.append(mats["marble_" + name])
        ob = bpy.data.objects.new("marble_" + name, me)
        ob.rotation_mode = "QUATERNION"
        ob.location = loc
        scene.collection.objects.link(ob)
        obs.append(ob)
    return obs
