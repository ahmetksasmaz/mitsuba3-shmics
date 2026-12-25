#!/usr/bin/env python3
"""Load a SHMICS pbrt-v4 scene as a Mitsuba 3 scene dictionary.

Follows raytracer_ai/extern/pbrt_scene.cpp, the reader that produced
dataset/renders: same emitter units, black one-sided emitters, two-sided
surfaces, box filter, pbrt maxdepth N = Mitsuba max_depth N + 1. Anything that
reader rejects is rejected here as well, instead of being approximated.

Used by render_shmics.py; can also be run to print a summary:
    pbrt2mitsuba.py scene_000_cam0.pbrt
"""
import math
import os
import re
import sys

import numpy as np

BANDS = np.arange(400, 701, 10, dtype=np.float64)
CIE_Y_INTEGRAL = 106.856895            # pbrt's CIE_Y_integral
CIE_Y_FILE = os.path.join(
    os.path.expanduser(os.environ.get("RAYTRACER_AI", "~/claude_workspace/raytracer_ai")),
    "tools", "pbrt_compare", "cie_y_1nm.txt")

TOKEN = re.compile(r'"[^"]*"|\[|\]|[^\s\[\]"]+')


def cie_y():
    """pbrt's CIE y-bar at 395, 396, .., 705 nm."""
    table = np.loadtxt(CIE_Y_FILE)
    if table.ndim == 2:
        lam, y = table[:, 0], table[:, 1]
        return np.array([y[np.flatnonzero(lam == l)[0]] for l in range(395, 706)])
    raise ValueError(f"unexpected layout in {CIE_Y_FILE}")


def tokenize(path):
    out = []
    folder = os.path.dirname(os.path.abspath(path))
    with open(path) as f:
        words = [w for line in f for w in TOKEN.findall(line.split("#", 1)[0])]
    i = 0
    while i < len(words):
        if words[i] == "Include":
            out += tokenize(os.path.join(folder, words[i + 1].strip('"')))
            i += 2
        else:
            out.append(words[i])
            i += 1
    return out


class Spectrum:
    """Constant or piecewise linear, constant beyond its end points."""

    def __init__(self, param):
        kind, values = param
        if kind == "float":
            self.lam, self.val = None, float(values[0])
        elif kind == "spectrum":
            if any(v.startswith('"') for v in values):
                raise ValueError("named or file spectra are not supported")
            v = np.array(values, dtype=np.float64)
            if v.size < 2 or v.size % 2:
                raise ValueError("a spectrum needs (lambda value) pairs")
            self.lam, self.val = v[0::2], v[1::2]
            if np.any(np.diff(self.lam) <= 0):
                raise ValueError("wavelengths must increase")
        else:
            raise ValueError(f'parameter type "{kind}" is not supported')

    def __call__(self, lam):
        if self.lam is None:
            return np.full(np.shape(lam), self.val)
        return np.interp(lam, self.lam, self.val)

    def constant(self, name):
        v = self(BANDS)
        if np.ptp(v) > 1e-9 * max(1.0, abs(v).max()):
            raise ValueError(f'"{name}" varies with wavelength')
        return float(v[0])


def bands(values):
    """The 31 band values as a Mitsuba spectrum, exact at the band centres.

    An evenly spaced table: "irregular" would search the table for every band.
    """
    if np.ptp(values) == 0:         # "regular" rejects an all-zero spectrum
        return {"type": "uniform", "value": float(values[0])}
    return {"type": "regular", "wavelength_min": 400.0, "wavelength_max": 700.0,
            "values": ", ".join(f"{v:.9g}" for v in values)}


def rotate(deg, x, y, z):
    a = math.radians(deg)
    n = np.array([x, y, z], dtype=np.float64)
    n /= np.linalg.norm(n)
    k = np.array([[0, -n[2], n[1]], [n[2], 0, -n[0]], [-n[1], n[0], 0]])
    m = np.eye(4)
    m[:3, :3] = np.eye(3) + math.sin(a) * k + (1 - math.cos(a)) * (k @ k)
    return m


def look_at(v):
    pos, look, up = np.array(v[:3]), np.array(v[3:6]), np.array(v[6:9])
    d = look - pos
    d = d / np.linalg.norm(d)
    right = np.cross(up / np.linalg.norm(up), d)
    right = right / np.linalg.norm(right)
    m = np.eye(4)
    m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = right, np.cross(d, right), d, pos
    return np.linalg.inv(m)


class Reader:
    def __init__(self, path):
        self.t = tokenize(path)
        self.k = 0
        self.ctm = np.eye(4)
        self.material = ("diffuse", {})
        self.light = None
        self.stack = []
        self.named = {}
        self.settings = {}
        self.camera_from_world = None
        self.shapes = []       # (kind, geometry, material or None, radiance or None)
        self.run()

    def numbers(self, n):
        bracket = self.t[self.k] == "["
        self.k += bracket
        v = [float(x) for x in self.t[self.k:self.k + n]]
        self.k += n
        if bracket:
            if self.t[self.k] != "]":
                raise ValueError("expected ]")
            self.k += 1
        return v

    def name(self):
        self.k += 1
        return self.t[self.k - 1].strip('"')

    def params(self):
        out = {}
        while self.k < len(self.t) and self.t[self.k].startswith('"'):
            kind, name = self.t[self.k].strip('"').split()
            self.k += 1
            if self.t[self.k] == "[":
                end = self.t.index("]", self.k)
                values = self.t[self.k + 1:end]
                self.k = end + 1
            else:
                values = [self.t[self.k]]
                self.k += 1
            out[name] = (kind, values)
        return out

    @staticmethod
    def allow(params, names, what):
        extra = set(params) - set(names)
        if extra:
            raise ValueError(f"{what}: unsupported parameters {sorted(extra)}")

    def radiance(self):
        p = self.light
        self.allow(p, ["L", "scale", "twosided"], "AreaLightSource")
        if p.get("twosided", (0, ["false"]))[1][0].strip('"') == "true":
            raise ValueError("two-sided emitters are not supported")
        L = Spectrum(p["L"])
        photometric = float(np.dot(cie_y(), L(np.arange(395, 706))))
        scale = float(p["scale"][1][0]) if "scale" in p else 1.0
        return L(BANDS) * scale / photometric * CIE_Y_INTEGRAL

    def shape(self, kind, p):
        radiance = self.radiance() if self.light is not None else None
        material = None if self.light is not None else self.material
        if kind == "trianglemesh":
            self.allow(p, ["indices", "P"], kind)
            P = np.array(p["P"][1], dtype=np.float64).reshape(-1, 3)
            idx = (np.array(p["indices"][1], dtype=np.uint32) if "indices" in p
                   else np.arange(3, dtype=np.uint32)).reshape(-1, 3)
            P = P @ self.ctm[:3, :3].T + self.ctm[:3, 3]
            geometry = (P, idx)
        elif kind == "sphere":
            self.allow(p, ["radius"], kind)
            scale = np.linalg.norm(self.ctm[:3, :3], axis=0)
            if np.ptp(scale) > 1e-9:
                raise ValueError("ellipsoids are not supported")
            r = float(p["radius"][1][0]) if "radius" in p else 1.0
            geometry = (self.ctm[:3, 3].copy(), r * scale[0])
        else:
            raise ValueError(f'shape "{kind}" is not supported')
        self.shapes.append((kind, geometry, material, radiance))

    def run(self):
        while self.k < len(self.t):
            w = self.t[self.k]
            self.k += 1
            if w == "WorldBegin" or w == "Identity":
                self.ctm = np.eye(4)
            elif w in ("AttributeBegin", "TransformBegin"):
                self.stack.append((self.ctm, self.material, self.light))
            elif w in ("AttributeEnd", "TransformEnd"):
                ctm, material, light = self.stack.pop()
                self.ctm = ctm
                if w == "AttributeEnd":
                    self.material, self.light = material, light
            elif w == "Translate":
                m = np.eye(4)
                m[:3, 3] = self.numbers(3)
                self.ctm = self.ctm @ m
            elif w == "Scale":
                self.ctm = self.ctm @ np.diag(self.numbers(3) + [1.0])
            elif w == "Rotate":
                self.ctm = self.ctm @ rotate(*self.numbers(4))
            elif w == "LookAt":
                self.ctm = self.ctm @ look_at(self.numbers(9))
            elif w in ("Transform", "ConcatTransform"):
                m = np.array(self.numbers(16)).reshape(4, 4).T
                self.ctm = m if w == "Transform" else self.ctm @ m
            elif w in ("Camera", "Film", "PixelFilter", "Integrator", "Sampler"):
                self.settings[w] = (self.name(), self.params())
                if w == "Camera":
                    self.camera_from_world = self.ctm
            elif w == "MakeNamedMaterial":
                name = self.name()
                p = self.params()
                self.named[name] = (p.pop("type")[1][0].strip('"'), p)
            elif w == "NamedMaterial":
                self.material = self.named[self.name()]
            elif w == "Material":
                self.material = (self.name(), self.params())
            elif w == "AreaLightSource":
                if self.name() != "diffuse":
                    raise ValueError("only diffuse area lights are supported")
                self.light = self.params()
            elif w == "Shape":
                self.shape(self.name(), self.params())
            else:
                raise ValueError(f'directive "{w}" is not supported')


def bsdf(material):
    kind, p = material
    if kind == "diffuse":
        Reader.allow(p, ["reflectance"], kind)
        r = Spectrum(p["reflectance"]) if "reflectance" in p else Spectrum(("float", ["0.5"]))
        return {"type": "twosided",
                "nested": {"type": "diffuse", "reflectance": bands(r(BANDS))}}
    rough = [n for n in ("roughness", "uroughness", "vroughness")
             if n in p and float(p[n][1][0]) != 0.0]
    if rough:
        raise ValueError(f"{kind}: {rough} != 0 is not supported")
    p = {n: v for n, v in p.items() if n in ("eta", "k")}
    if kind == "conductor":
        flat = lambda v: bands(np.full(BANDS.size, v))
        return {"type": "twosided",
                "nested": {"type": "conductor",
                           "eta": flat(Spectrum(p["eta"]).constant("eta")),
                           "k": flat(Spectrum(p["k"]).constant("k"))}}
    if kind == "dielectric":
        eta = Spectrum(p["eta"]).constant("eta") if "eta" in p else 1.5
        # Mitsuba's default exterior is air (1.000277), pbrt's is vacuum
        return {"type": "dielectric", "int_ior": eta, "ext_ior": 1.0}
    raise ValueError(f'material "{kind}" is not supported')


def write_ply(path, vertices, faces):
    """Binary PLY with float32 positions and triangles."""
    face = np.empty(len(faces), dtype=[("n", "u1"), ("v", "<i4", 3)])
    face["n"], face["v"] = 3, faces
    with open(path, "wb") as f:
        f.write(("ply\nformat binary_little_endian 1.0\n"
                 f"element vertex {len(vertices)}\n"
                 "property float x\nproperty float y\nproperty float z\n"
                 f"element face {len(faces)}\n"
                 "property list uchar int vertex_indices\nend_header\n").encode())
        f.write(np.asarray(vertices, dtype="<f4").tobytes())
        f.write(face.tobytes())


def scene_dict(path, mi, work, spp=None, resolution=None, surface_offset=0.001):
    """Return (scene dictionary, samples per pixel) for a SHMICS camera file.

    'work' is a folder for temporary mesh files, needed until the scene is loaded.
    'surface_offset' is raytracer_ai's ShadowRayEpsilon (0 for the exact surface).
    """
    r = Reader(path)

    kind, cam = r.settings["Camera"]
    Reader.allow(cam, ["fov"], "Camera")
    kind, film = r.settings["Film"]
    width, height = (int(film[n][1][0]) for n in ("xresolution", "yresolution"))
    filter_kind, filter_params = r.settings.get("PixelFilter", ("box", {}))
    if filter_kind != "box" or filter_params:
        raise ValueError("only the default box filter is supported")
    maxdepth = int(r.settings["Integrator"][1].get("maxdepth", (0, ["5"]))[1][0])
    if spp is None:
        spp = int(r.settings["Sampler"][1]["pixelsamples"][1][0])
    if resolution is not None:
        width, height = resolution

    # pbrt's camera looks along +z with x to the right; Mitsuba's looks along
    # +z with x to the left. Flipping x keeps the image as it is.
    to_world = np.linalg.inv(r.camera_from_world) @ np.diag([-1.0, 1.0, 1.0, 1.0])

    scene = {
        "type": "scene",
        "integrator": {"type": "shmics", "max_depth": maxdepth + 1, "rr_depth": 3,
                       "surface_offset": surface_offset},
        "sensor": {
            "type": "perspective",
            "fov": float(cam["fov"][1][0]), "fov_axis": "smaller",
            "near_clip": 1e-4, "far_clip": 1e5,
            "to_world": mi.ScalarTransform4f(to_world),
            "film": {"type": "shmicsfilm", "width": width, "height": height},
            "sampler": {"type": "independent", "sample_count": spp},
        },
    }

    black = {"type": "diffuse", "reflectance": bands(np.zeros(BANDS.size))}
    materials = {}
    for i, (kind, geometry, material, radiance) in enumerate(r.shapes):
        if radiance is None:
            key = repr(material)
            if key not in materials:
                materials[key] = mi.load_dict(bsdf(material))
            surface = materials[key]
        else:
            surface = materials.setdefault("black", mi.load_dict(black))

        if kind == "sphere":
            shape = {"type": "sphere", "center": [float(c) for c in geometry[0]],
                     "radius": float(geometry[1]), "bsdf": surface}
            if radiance is not None:
                shape["emitter"] = {"type": "area", "radiance": bands(radiance)}
        else:
            # Through a PLY file: the way to attach a material to raw vertices
            # that does not depend on Mitsuba's Mesh constructor
            P, idx = geometry
            ply = os.path.join(work, f"mesh{i}.ply")
            write_ply(ply, P, idx)
            shape = {"type": "ply", "filename": ply, "face_normals": True,
                     "bsdf": surface}
            if radiance is not None:
                shape["emitter"] = {"type": "area", "radiance": bands(radiance)}
        scene[f"shape{i}"] = shape
    return scene, spp


if __name__ == "__main__":
    reader = Reader(sys.argv[1])
    kinds = {}
    for kind, _, material, radiance in reader.shapes:
        key = (kind, "emitter" if radiance is not None else material[0])
        kinds[key] = kinds.get(key, 0) + 1
    print(sys.argv[1], kinds, {k: v[0] for k, v in reader.settings.items()})
