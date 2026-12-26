#!/usr/bin/env python3
"""Make an RGB Mitsuba scene spectral (31 bands, cuda_spectral31).

    spectralize.py <original scene dir> <output scene dir> [--scale F]

Writes <output>/scene.xml. Meshes and textures are links to the original scene,
which is never changed. What happens to the scene:

  lights      Every light gets one of the 10 spectra that the lights of the
              SHMICS scenes use. Its RGB value or image only sets the
              brightness. Choices are listed in <output>/lights.csv; edit the
              "spectrum" column and run again to change them.
  materials   Plain colours: nearest measured material if the eye cannot tell
              them apart, otherwise the blend of its measured neighbours with
              exactly that colour. Metals: measured metal data. Listed in
              <output>/materials.csv. Texture pixels are converted while
              rendering (src/render/srgb.cpp) with the same blends.
  camera      512 x 512, the centre square of the original picture; a scene
              with several cameras gives cam0, cam1, ...
  integrator  shmics (radiance, illumination, reflectance)

--scale multiplies all lights, to set the absolute light level.
"""
import argparse
import csv
import glob
import math
import os
import shutil
import sys
import xml.etree.ElementTree as ET

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from pbrt2mitsuba import CIE_Y_INTEGRAL                                  # noqa: E402
from spectral_library import (CIE, JND, SHMICS_SCENES, WAVE, XYZ_TO_RGB,    # noqa: E402
                              Materials, lab, luminance, shmics_lights)

IOR = os.path.join(HERE, "..", "..", "build", "data", "ior")
METALS = ["Ag", "Al", "Au", "Be", "Cr", "Cu", "Hg", "Ir", "K", "Li", "Mo", "Nb",
          "Rh", "Ta", "TiC", "TiN", "TiO2", "VC", "VN", "V", "W"]

# Lights whose RGB value is neutral say nothing about the lamp. Skies are then
# d65, large upright panels are windows (d65), images are views to the outside
# (d65), and other lamps are led_b3 unless listed here
WINDOW = "d65"
NEUTRAL = {
    "glass-of-water": "d50", "living-room-3": "a", "staircase": "incandescent",
}
# Sky images whose mean colour misleads (the sun outweighs the visible blue sky)
SKY = {"house": "d65"}
MAX_DEPTH = 17


def fmt(values):
    return ", ".join(f"{w}:{v:.6g}" for w, v in zip(WAVE, values))


def rgb_of(text):
    v = [float(x) for x in text.replace(",", " ").split()]
    return np.array(v * 3 if len(v) == 1 else v)


def uv(xyz):
    """CIE 1976 u'v' chromaticity."""
    d = xyz[0] + 15 * xyz[1] + 3 * xyz[2]
    return np.array([4 * xyz[0] / d, 9 * xyz[1] / d])


class Lights:
    def __init__(self):
        # Scaled to luminance 1, like an RGB value of 1
        self.spd = {n: v / (v @ CIE[1] * 10 / CIE_Y_INTEGRAL)
                    for n, v in shmics_lights(SHMICS_SCENES).items()}
        self.uv = {n: uv(CIE @ v) for n, v in self.spd.items()}
        self.white = uv(np.linalg.inv(XYZ_TO_RGB) @ np.ones(3))

    def choose(self, scene, kind, rgb, window=False):
        """(name, reason) for a light with the given RGB value."""
        sky = kind in ("constant", "envmap")
        if sky and scene in SKY:
            return SKY[scene], "visible sky"
        if rgb is None or rgb.max() <= 0:
            return ("d65", "sky") if sky else (WINDOW, "image: view to the outside or screen")
        c = uv(np.linalg.inv(XYZ_TO_RGB) @ rgb)
        if np.linalg.norm(c - self.white) < 0.01:
            if sky:
                return "d65", "neutral sky"
            if kind == "directional":
                return "d50", "neutral sun"
            if window:
                return WINDOW, "neutral window"
            return NEUTRAL.get(scene, "led_b3"), "neutral lamp, chosen by scene"
        names = ["d65", "d50"] if sky else \
            ["d65", "d50", "a", "incandescent"] if kind == "directional" else list(self.uv)
        name = min(names, key=lambda n: np.linalg.norm(self.uv[n] - c))
        return name, f"nearest colour (du'v' {np.linalg.norm(self.uv[name] - c):.3f})"


class Metals:
    """Measured metals of Mitsuba, matched by RGB eta and k or by colour."""

    def __init__(self, to_rgb):
        def load(name, q):
            t = np.loadtxt(f"{IOR}/{name}.{q}.spd", comments="#")
            return np.interp(WAVE, t[:, 0], t[:, 1])
        self.names = [m for m in METALS if os.path.exists(f"{IOR}/{m}.eta.spd")]
        eta = np.array([load(m, "eta") for m in self.names])
        k = np.array([load(m, "k") for m in self.names])
        self.spectra = ((eta - 1) ** 2 + k ** 2) / ((eta + 1) ** 2 + k ** 2)
        self.rgb = self.spectra @ to_rgb.T

    def by_ior(self, eta, k):
        r = ((eta - 1) ** 2 + k ** 2) / ((eta + 1) ** 2 + k ** 2)
        d = np.linalg.norm(lab(self.rgb) - lab(np.clip(r, 0, 1)), axis=1)
        return self.names[d.argmin()], d.min()

    def by_colour(self, rgb):
        """(spectrum with the luminance of rgb, name, distance) of the common
        metal with the closest hue."""
        best = []
        for m in ("Ag", "Al", "Au", "Cr", "Cu"):
            i = self.names.index(m)
            s = self.spectra[i] * luminance(rgb) / luminance(self.rgb[i])
            if s.max() <= 1:
                best.append((np.linalg.norm(lab(s @ self.to_rgb.T) - lab(rgb)), m, s))
        return min(best, key=lambda x: x[0]) if best else (np.inf, None, None)


def named(e, name):
    return next((c for c in e if c.get("name") == name), None)


def placement(shape):
    """4 x 4 to_world matrix of a shape element."""
    out = np.eye(4)
    for c in shape.find("transform") if shape.find("transform") is not None else ():
        m, v = np.eye(4), c.get("value")
        v = np.array(v.replace(",", " ").split(), dtype=float) if v else None
        one = 1.0 if c.tag == "scale" else 0.0
        xyz = np.array([float(c.get(k, one)) for k in "xyz"])
        if c.tag == "matrix":
            m = v.reshape(4, 4)
        elif c.tag == "translate":
            m[:3, 3] = xyz if v is None else v
        elif c.tag == "scale":
            m[:3, :3] = np.diag(xyz if v is None else np.broadcast_to(v, 3))
        elif c.tag == "rotate":
            x, y, z = xyz / np.linalg.norm(xyz)
            a = math.radians(float(c.get("angle")))
            k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
            m[:3, :3] = np.eye(3) + math.sin(a) * k + (1 - math.cos(a)) * k @ k
        else:
            raise ValueError(f"transform {c.tag} is not handled")
        out = m @ out
    return out


def is_window(shape):
    """A rectangle light of more than 0.25 square units that stands upright."""
    if shape is None or shape.get("type") != "rectangle":
        return False
    m = placement(shape)[:3, :3]
    normal = np.cross(m[:, 0], m[:, 1])
    area = np.linalg.norm(normal)
    return 4 * area > 0.25 and abs(normal[1]) < 0.5 * area


def number(e, name, default):
    c = named(e, name)
    return float(c.get("value")) if c is not None and c.tag in ("float", "integer") else default


def sky_colour(source, filename):
    """Mean colour of an environment image, weighted by solid angle."""
    import mitsuba as mi
    path = os.path.join(source, filename)
    if not os.path.exists(path):
        return None
    b = np.array(mi.Bitmap(path).convert(mi.Bitmap.PixelFormat.RGB, mi.Struct.Type.Float32, False))
    w = np.sin((np.arange(b.shape[0]) + 0.5) / b.shape[0] * math.pi)
    return (b.mean(1) * w[:, None]).sum(0) / w.sum()


def convert(source, target, scale):
    scene = os.path.basename(os.path.normpath(source))
    xml = [f for f in glob.glob(f"{source}/*.xml")]
    if len(xml) != 1:
        raise ValueError(f"expected one .xml in {source}")
    text = open(xml[0], encoding="utf-8").read()
    if "<!ENTITY" in text or "<!DOCTYPE" in text:
        raise ValueError("unexpected XML declarations")
    root = ET.fromstring(text)
    os.makedirs(target, exist_ok=True)

    library, lights = Materials(), Lights()
    metals = Metals(library.to_rgb)
    metals.to_rgb = library.to_rgb
    defaults = {e.get("name"): e.get("value") for e in root.iter("default")}
    value = lambda e: defaults.get(e.get("value")[1:], e.get("value")) \
        if e.get("value", "").startswith("$") else e.get("value")
    notes = []

    # ---- integrator, camera, film
    for e in list(root):
        # render_scene.py loads the plugins that a spectral scene still needs
        if e.tag in ("default", "integrator", "import"):
            root.remove(e)
    integrator = ET.Element("integrator", type="shmics")
    ET.SubElement(integrator, "integer", name="max_depth", value=str(MAX_DEPTH))
    ET.SubElement(integrator, "boolean", name="emitters_only_emit", value="false")
    ET.SubElement(integrator, "integer", name="samples_per_pass", value="$spp_per_pass")
    root.insert(0, integrator)
    cameras = 0
    for s in root.iter("sensor"):
        film = next(c for c in s if c.tag == "film")
        w, h = (float(value(named(film, n))) for n in ("width", "height"))
        side = min(w, h)
        axis = named(s, "fov_axis")
        axis_name = axis.get("value") if axis is not None else "x"
        length = {"x": w, "y": h, "smaller": side, "larger": max(w, h)}[axis_name]
        fov = named(s, "fov")
        half = math.tan(math.radians(float(value(fov))) / 2) * side / length
        fov.set("value", repr(2 * math.degrees(math.atan(half))))
        if axis is not None:
            axis.set("value", "x")
        for n, size in (("principal_point_offset_x", w), ("principal_point_offset_y", h)):
            o = named(s, n)
            if o is not None:
                o.set("value", repr(float(o.get("value")) * size / side))
        for c in [c for c in s if c.tag in ("film", "sampler")]:
            s.remove(c)
        film = ET.SubElement(s, "film", type="shmicsfilm")
        ET.SubElement(film, "integer", name="width", value="$size")
        ET.SubElement(film, "integer", name="height", value="$size")
        ET.SubElement(film, "rfilter", type="box")
        cameras += 1
    root.insert(0, ET.Element("default", name="size", value="512"))
    root.insert(0, ET.Element("default", name="spp_per_pass", value="16"))
    packed = [t for t in root.iter("texture") if t.get("type") == "bitmap" and
              (named(t, "filename").get("value") if named(t, "filename") is not None
               else "").endswith(".packed")]
    for t in packed:
        ET.SubElement(t, "integer", name="max_resolution", value="$max_texture")
    if packed:
        root.insert(0, ET.Element("default", name="max_texture", value="16384"))

    # ---- things the export integrator does not have
    media = 0
    for p in list(root.iter()):
        for c in list(p):
            if c.tag == "medium" or (c.tag == "ref" and c.get("name") in ("interior", "exterior")):
                p.remove(c)
                media += c.tag == "medium"
    if media:
        notes.append(f"{media} absorbing media removed (coloured liquid or glass becomes clear)")
    shadowless, alias = 0, {}
    for p in list(root.iter()):
        for c in list(p):
            if c.tag == "bsdf" and c.get("type") == "shadowless":
                shadowless += 1
                inner = next(x for x in c if x.tag in ("bsdf", "ref"))
                if inner.tag == "ref" and c.get("id"):
                    alias[c.get("id")] = inner.get("id")
                    if p is root:                    # a shared material
                        p.remove(c)
                        continue
                elif c.get("id"):
                    if inner.get("id"):
                        alias[c.get("id")] = inner.get("id")
                    else:
                        inner.set("id", c.get("id"))
                if c.get("name"):
                    inner.set("name", c.get("name"))
                p[list(p).index(c)] = inner
    for e in root.iter("ref"):
        e.set("id", alias.get(e.get("id"), e.get("id")))
    if shadowless:
        notes.append(f"{shadowless} surfaces that ignored shadow rays now cast shadows")

    # ---- lights
    table = f"{target}/lights.csv"
    edited = {r["light"]: r["spectrum"] for r in csv.DictReader(open(table))
              if r["spectrum"] != r["suggested"]} \
        if os.path.exists(table) else {}
    rows = []

    parents = {c: p for p in root.iter() for c in p}

    def illuminate(kind, rgb, source_text, window=False):
        key = f"{len(rows)}"
        name, why = lights.choose(scene, kind, rgb, window)
        suggested = name
        if key in edited:
            name, why = edited[key], "set by hand"
        if name not in lights.spd:
            raise ValueError(f"{table}: {name} is not a light of the SHMICS scenes: "
                             f"{', '.join(lights.spd)}")
        rows.append([key, kind, source_text, name, suggested, why])
        return ET.Element("spectrum", name="illuminant", value=fmt(lights.spd[name]))

    for e in root.iter():
        if e.tag == "emitter" and e.get("type") == "envmap":
            f = named(e, "filename").get("value")
            e.append(illuminate("envmap", sky_colour(source, f), f))
            old = number(e, "scale", 1.0)
            if named(e, "scale") is not None:
                e.remove(named(e, "scale"))
            ET.SubElement(e, "float", name="scale", value=repr(old * scale))
        elif e.tag == "emitter" and e.get("type") in ("area", "constant", "directional", "point", "spot"):
            prop = {"directional": "irradiance", "point": "intensity",
                    "spot": "intensity"}.get(e.get("type"), "radiance")
            old = named(e, prop)
            if old is None:
                old = ET.Element("rgb", name=prop, value="1 1 1")
            else:
                e.remove(old)
            rgb = rgb_of(value(old)) if old.tag in ("rgb", "float") else None
            light = ET.SubElement(e, "texture", type="d65", name=prop)
            if rgb is not None:
                ET.SubElement(light, "rgb", name="color", value=" ".join(map(repr, map(float, rgb))))
            else:
                old.set("name", "nested")
                light.append(old)
            light.append(illuminate(e.get("type"), rgb,
                                    old.get("value") or f"{old.get('type') or 'ref'} texture",
                                    is_window(parents.get(e))))
            ET.SubElement(light, "float", name="scale", value=repr(scale))
        elif e.tag == "shape" and e.get("type") == "billboard_light":
            old = named(e, "intensity")
            rgb = rgb_of(value(old))
            kind = "lamp" if number(e, "cutoff_angle", 180) >= 180 else "spot lamp"
            e.append(illuminate(kind, rgb, old.get("value")))
            old.tag = "float"
            old.set("value", repr(float(luminance(rgb)) * scale))
        elif e.tag == "emitter" and e.get("type") != "portal":
            raise ValueError(f"emitter {e.get('type')} is not handled")
    with open(table, "w", newline="") as f:
        csv.writer(f).writerows([["light", "kind", "original", "spectrum", "suggested", "why"], *rows])

    # ---- materials
    rows_m = []
    for b in root.iter("bsdf"):
        label, kind = b.get("id") or "", b.get("type")
        if kind in ("conductor", "roughconductor"):
            eta, k = named(b, "eta"), named(b, "k")
            if eta is not None and eta.tag == "rgb":
                metal, d = metals.by_ior(rgb_of(eta.get("value")), rgb_of(k.get("value")))
                b.remove(eta)
                b.remove(k)
                ET.SubElement(b, "string", name="material", value=metal)
                rows_m.append([label, kind, "eta, k", f"measured metal {metal}", f"{d:.1f}"])
        for c in list(b):
            if c.tag != "rgb":
                continue
            rgb = rgb_of(value(c))
            if c.get("name", "").startswith("specular") and np.ptp(rgb) < 1e-3:
                c.tag = "float"
                c.set("value", repr(float(rgb.mean())))
                continue
            if c.get("name") not in ("reflectance", "diffuse_reflectance", "base_color"):
                continue
            if kind.startswith("principled") and number(b, "metallic", 0) > 0.5:
                d, metal, s = metals.by_colour(rgb)
                if d < 5 and rgb.max() > 0:
                    c.tag = "spectrum"
                    c.set("value", fmt(s))
                    rows_m.append([label, kind, " ".join(f"{x:.4f}" for x in rgb),
                                   f"measured metal {metal}, scaled", f"{d:.1f}"])
                    continue
            s, what = library.match(rgb)
            d = float(np.linalg.norm(lab(s @ library.to_rgb.T) - lab(np.clip(rgb, 0, 1))))
            c.tag, v = ("spectrum", fmt(s)) if np.ptp(s) > 0 else ("float", repr(float(s[0])))
            c.set("value", v)
            rows_m.append([label, kind, " ".join(f"{x:.4f}" for x in rgb), what, f"{d:.1f}"])
    # Colour images marked raw hold linear RGB, but a raw image has no spectrum. A math
    # texture takes its RGB as it is and looks up the measured reflectance.
    for b in root.iter("bsdf"):
        for i, c in enumerate(b):
            if c.tag == "texture" and c.get("type") == "bitmap" and c.get("name") in (
                    "reflectance", "diffuse_reflectance", "base_color") \
                    and named(c, "raw") is not None and value(named(c, "raw")) == "true":
                b[i] = ET.Element("texture", type="math", name=c.get("name"))
                ET.SubElement(b[i], "string", name="expr", value="in[0]")
                c.set("name", "in0")
                b[i].append(c)
    with open(f"{target}/materials.csv", "w", newline="") as f:
        csv.writer(f).writerows([["material", "bsdf", "original rgb", "measured data", "dE"], *rows_m])

    # ---- files
    for f in sorted(os.listdir(source)):
        if os.path.join(source, f) == xml[0] or f in ("plugins", "renderings") \
                or f.startswith("TungstenRender"):
            continue
        link = f"{target}/{f}"
        if os.path.lexists(link):
            os.remove(link)
        if f.lower().endswith(".txt"):
            shutil.copyfile(f"{source}/{f}", link)
        else:
            os.symlink(os.path.relpath(f"{source}/{f}", target), link)
    ET.indent(root)
    header = (f"<!-- Modified from {os.path.basename(xml[0])}: spectral lights and materials, "
              f"camera, integrator (tools/shmics/spectralize.py).\n     "
              f"License and credit: see LICENSE.txt"
              f"{' and README.txt' if os.path.exists(source + '/README.txt') else ''} -->\n")
    open(f"{target}/scene.xml", "w").write(header + ET.tostring(root, encoding="unicode") + "\n")
    open(f"{target}/notes.txt", "w").write("".join(n + "\n" for n in notes))
    moved = sum("moved" in r[3] for r in rows_m)
    used = sorted({r[3] for r in rows})
    print(f"{scene}: {cameras} camera(s), {len(rows)} lights ({', '.join(used)}), "
          f"{len(rows_m)} plain materials, {moved} moved into the measured range"
          + "".join(f"; {n}" for n in notes))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("source")
    p.add_argument("target")
    p.add_argument("--scale", type=float, default=1.0)
    a = p.parse_args()
    sys.path.insert(0, os.path.join(HERE, "..", "..", "build", "python"))
    import mitsuba
    mitsuba.set_variant("scalar_rgb")
    convert(a.source, a.target, a.scale)
