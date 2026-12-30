"""Materials of the 3D marble race, by the names track3d.py gives its parts, plus one per marble.

make(marbles) returns {name: material}; name_for(part, name) picks the variant that suits a part's
shape: grain along the longest side of a board, layers by height on bent meshes. Everything is
procedural and needs no image files.
"""
import math

import bpy

# Glass colors (body, deep shade, ribbon) for the palette of track3d.MARBLES: deeper and further apart
# in hue, because gloss and warm light wash the originals out. The deep shade of yellow is amber and
# that of orange a burnt orange, never brown, and orange has a cream ribbon where red has white.
GLASS = {"RED": ((232, 0, 24), (120, 0, 18), (255, 226, 228)),
         "BLUE": ((10, 84, 255), (4, 30, 140), (220, 236, 255)),
         "GREEN": ((0, 186, 62), (0, 88, 40), (222, 255, 226)),
         "YELLOW": ((255, 220, 0), (255, 164, 0), (255, 252, 226)),
         "PURPLE": ((150, 26, 226), (74, 6, 122), (240, 222, 255)),
         "ORANGE": ((255, 128, 0), (226, 70, 0), (255, 238, 184))}

# Unit vector towards the key light (stage3d.py aims its sun with it): from the left, a little in
# front (front is -y), 50 degrees up, so that shadows fall beside the marbles and not behind them.
KEY_DIR = tuple(round(c, 6) for c in (-math.sin(math.radians(68)) * math.cos(math.radians(50)),
                                      -math.cos(math.radians(68)) * math.cos(math.radians(50)),
                                      math.sin(math.radians(50))))


def lin(srgb):
    """sRGB 0-255 -> linear RGBA, which is what Blender's color inputs expect."""
    out = []
    for v in srgb:
        v /= 255
        out.append(v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4)
    return (*out, 1.0)


class Nodes:
    """Short-hand for building a shader: every method adds a node and returns its output socket.
    Arguments may be sockets or plain values."""

    def __init__(self, tree):
        self.nodes, self.links = tree.nodes, tree.links

    def add(self, kind, inputs=None, out=0, **attrs):
        node = self.nodes.new("ShaderNode" + kind)
        for key, value in attrs.items():
            setattr(node, key, value)
        for key, value in (inputs or {}).items():
            self.set(node.inputs[key], value)
        return node.outputs[out]

    def set(self, socket, value):
        if isinstance(value, bpy.types.NodeSocket):
            self.links.new(value, socket)
        else:
            socket.default_value = value

    def math(self, op, a, b=0.0, c=0.0):
        return self.add("Math", {0: a, 1: b, 2: c}, operation=op)

    def vec(self, op, a, b=(0.0, 0.0, 0.0)):
        return self.add("VectorMath", {0: a, 1: b}, operation=op)

    def dot(self, a, b):
        return self.add("VectorMath", {0: a, 1: b}, out="Value", operation="DOT_PRODUCT")

    def scale(self, a, factor):
        return self.add("VectorMath", {0: a, "Scale": factor}, operation="SCALE")

    def smooth(self, x, lo, hi, to_lo=0.0, to_hi=1.0):
        return self.add("MapRange", {"Value": x, "From Min": lo, "From Max": hi, "To Min": to_lo, "To Max": to_hi},
                        interpolation_type="SMOOTHSTEP")

    def mix(self, factor, a, b):
        node = self.nodes.new("ShaderNodeMix")
        node.data_type = "RGBA"
        for name, value in (("Factor_Float", factor), ("A_Color", a), ("B_Color", b)):
            self.set(next(s for s in node.inputs if s.identifier == name), value)
        return next(s for s in node.outputs if s.identifier == "Result_Color")

    def noise(self, vector, scale, detail=2.0, roughness=0.5):
        return self.add("TexNoise", {"Vector": vector, "Scale": scale, "Detail": detail, "Roughness": roughness})

    def bump(self, height, strength, distance):
        return self.add("Bump", {"Height": height, "Strength": strength, "Distance": distance})


def material(name, **inputs):
    """New Principled material, returned with its Nodes and the shader node. Input names are written
    with underscores: Base_Color, Coat_Weight."""
    mat = bpy.data.materials.new(name)
    n = Nodes(mat.node_tree)
    shader = next(x for x in n.nodes if x.bl_idname == "ShaderNodeBsdfPrincipled")
    for key, value in inputs.items():
        n.set(shader.inputs[key.replace("_", " ")], value)
    return mat, n, shader


def plain(name, srgb, rough=0.4, metal=0.0, coat=0.0):
    return material(name, Base_Color=lin(srgb), Roughness=rough, Metallic=metal, Coat_Weight=coat,
                    Coat_Roughness=0.1)[0]


def wood(name, dark, light, rough=0.45, coat=0.25, along="x"):
    """Lacquered wood: broad figure and fine pores running along one object axis, and a small tone
    difference from part to part. along="layers" colors it by height instead, like a bowl turned
    from glued boards: that suits a mesh in any coordinates."""
    mat, n, shader = material(name, Roughness=rough, Coat_Weight=coat, Coat_Roughness=0.18)
    pos = n.add("TexCoord", out="Object")
    tone = n.add("ObjectInfo", out="Random")
    if along == "layers":
        height = n.math("MULTIPLY_ADD", n.noise(pos, 2.2), 0.10, n.add("SeparateXYZ", {0: pos}, out="Z"))
        figure = n.noise(n.add("CombineXYZ", {2: n.math("MULTIPLY", height, 16.0)}), 1.0)
        pores = n.noise(pos, 45.0)
    else:
        shift = n.add("CombineXYZ", {0: n.math("MULTIPLY", tone, 37.0), 1: n.math("MULTIPLY", tone, 11.0)})
        long_way = [axis == along for axis in "xyz"]
        place = n.vec("ADD", pos, shift)
        figure = n.noise(n.vec("MULTIPLY", place, [0.35 if a else 7.0 for a in long_way]), 1.6, 5.0, 0.55)
        pores = n.noise(n.vec("MULTIPLY", place, [0.9 if a else 63.0 for a in long_way]), 1.6)
    value = n.math("ADD", n.smooth(figure, 0.32, 0.68, 0.0, 0.8), n.smooth(pores, 0.35, 0.75, 0.0, 0.2))
    color = n.mix(value, lin(dark), lin(light))
    n.set(shader.inputs["Base Color"], n.scale(color, n.math("MULTIPLY_ADD", tone, 0.28, 0.86)))
    n.set(shader.inputs["Normal"], n.bump(value, 0.12, 0.004))
    return mat


def clear(name, tint):
    """Clear acrylic: it only tints what is behind it and adds faint reflections, strongest towards its
    outline, so marbles keep their color through several layers of it."""
    mat = bpy.data.materials.new(name)
    mat.surface_render_method = "BLENDED"
    n = Nodes(mat.node_tree)
    edge = n.math("POWER", n.add("LayerWeight", {"Blend": 0.5}, out="Facing"), 3.0)
    gloss = n.add("BsdfAnisotropic", {"Color": n.scale(lin(tint)[:3], n.math("MULTIPLY_ADD", edge, 0.15, 0.012)),
                                      "Roughness": 0.2})
    through = n.add("BsdfTransparent", {"Color": n.mix(edge, (0.95, 0.97, 0.97, 1.0), (0.62, 0.74, 0.76, 1.0))})
    out = next(x for x in n.nodes if x.bl_idname == "ShaderNodeOutputMaterial")
    n.links.new(n.add("AddShader", {0: gloss, 1: through}), out.inputs["Surface"])
    return mat


def marble(name, body, deep, pale):
    """A glass marble: saturated body, three pale ribbons twisted from pole to pole with a deep shade
    beside each, and light gathered on the side away from the lamp. The ribbons are looked up a
    little below the surface along the line of sight, so they sit inside the glass and slide as the
    marble turns."""
    mat, n, shader = material(name, Roughness=0.22, Coat_Weight=1.0, Coat_Roughness=0.015, Coat_IOR=1.6)
    body, deep, pale = lin(body), lin(deep), lin(pale)
    normal = n.add("NewGeometry", out="Normal")
    view = n.add("NewGeometry", out="Incoming")
    surface = n.vec("NORMALIZE", n.add("TexCoord", out="Object"))
    view_obj = n.add("VectorTransform", {0: view}, vector_type="VECTOR", convert_from="WORLD", convert_to="OBJECT")
    inside = n.vec("SUBTRACT", surface, n.scale(view_obj, 0.28))
    x, y, z = (n.add("SeparateXYZ", {0: inside}, out=axis) for axis in "XYZ")
    wobble = n.math("MULTIPLY", n.noise(inside, 1.7, 1.0), 2.6)
    twist = n.math("MULTIPLY_ADD", z, 2.6, wobble)
    phase = n.math("MULTIPLY_ADD", n.math("ARCTAN2", y, x), 3.0, twist)
    ribbon = n.smooth(n.math("COSINE", phase), 0.60, 0.74)
    shadow = n.smooth(n.math("COSINE", n.math("ADD", phase, 1.5)), 0.15, 0.95, 0.0, 0.8)
    color = n.mix(ribbon, n.mix(shadow, body, deep), pale)
    color = n.scale(color, n.smooth(n.math("ABSOLUTE", n.dot(normal, view)), 0.0, 0.7, 0.55, 1.0))
    away = n.vec("NORMALIZE", n.vec("SUBTRACT", n.scale(view, 0.9), KEY_DIR))
    glow = n.math("POWER", n.math("MAXIMUM", n.dot(normal, away), 0.0), 3.0)
    n.set(shader.inputs["Base Color"], n.scale(color, 0.62))
    n.set(shader.inputs["Emission Color"], color)
    n.set(shader.inputs["Emission Strength"], n.math("MULTIPLY_ADD", glow, 0.65, 0.34))
    return mat


def name_for(part, name):
    """The variant of a wood for one part of the track; other materials keep their name."""
    if name not in ("floor", "maple", "channel"):
        return name
    if part["kind"] == "box":
        size = part["size"]
    elif part["kind"] == "plate":
        size = [max(c) - min(c) for c in zip(*part["outline"])]
    elif part["kind"] == "cyl":
        size = [0.0, 0.0, 1.0]
    else:
        return "maple_bent" if name == "maple" else "channel"
    return ("floor" if name == "channel" else name) + ("", "_y", "_z")[size.index(max(size))]


def make(marbles):
    """Large surfaces are dark, quiet walnut so the marbles carry the color; light maple only
    outlines walls and rails."""
    mats = {
        "channel": wood("channel", (25, 14, 7), (74, 46, 25), rough=0.45, coat=0.15, along="layers"),
        "maple_bent": wood("maple_bent", (160, 112, 68), (190, 144, 96), rough=0.45, coat=0.2, along="layers"),
        "pole": wood("pole", (112, 66, 36), (156, 100, 58), rough=0.45, along="z"),
        "clear": clear("clear", (214, 236, 240)),
        "brass": plain("brass", (222, 158, 74), rough=0.28, metal=0.8, coat=0.5),
        "gate": plain("gate", (10, 58, 68), rough=0.35, coat=0.6),
        "accent": plain("accent", (204, 138, 62), rough=0.28, metal=0.8, coat=0.5),
        "white": plain("white", (236, 230, 220), 0.35, coat=0.4),
        "black": plain("black", (18, 17, 18), 0.35, coat=0.4),
    }
    for axis, end in zip("xyz", ("", "_y", "_z")):
        mats["floor" + end] = wood("floor" + end, (23, 13, 7), (62, 38, 20), rough=0.5, coat=0.08, along=axis)
        mats["maple" + end] = wood("maple" + end, (150, 102, 60), (196, 150, 102), rough=0.45, coat=0.2, along=axis)
    for name, col in marbles:
        dark, light = tuple(c // 2 for c in col), tuple((c + 3 * 255) // 4 for c in col)
        mats["marble_" + name] = marble("marble_" + name, *GLASS.get(name, (col, dark, light)))
    return mats
