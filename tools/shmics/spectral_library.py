#!/usr/bin/env python3
"""Measured spectra: colour matching of materials, and the lights of SHMICS.

Materials: raytracer_ai/spectra/materials (~2000 measured reflectances). A
colour is turned into a spectrum by
  1. the nearest measured material, if the two cannot be told apart by eye
     (CIE Lab distance below 2.3), otherwise
  2. the blend of its measured neighbours that has exactly this colour
     (barycentric weights in a Delaunay triangulation of linear sRGB). Black
     and a flat white complete the set. Colours more saturated than every
     measured material move to the nearest colour that is covered.
Textures use a table with rule 2 (see 'write_table'):
  spectral_library.py <mitsuba>/build/data/shmics_reflectance.bin

Lights: only the spectra that the emitters of dataset/scenes use.
"""
import glob
import os
import re
import sys

import numpy as np
from scipy.spatial import ConvexHull, Delaunay, cKDTree

# Where the measured spectra and the SHMICS scenes are
RT = os.path.expanduser(os.environ.get("RAYTRACER_AI", "~/claude_workspace/raytracer_ai"))
SHMICS_SCENES = os.path.expanduser(os.environ.get("SHMICS_SCENES", "scenes"))
WAVE = np.arange(400, 701, 10)
JND = 2.3

# CIE 1931 2 degree observer at the 31 bands (raytracer_ai, include/Spectrum.hpp)
CIE = np.array([
    [0.01431, 0.04351, 0.13438, 0.2839, 0.34828, 0.3362, 0.2908, 0.19536, 0.09564,
     0.03201, 0.0049, 0.0093, 0.06327, 0.1655, 0.2904, 0.43345, 0.5945, 0.7621, 0.9163,
     1.0263, 1.0622, 1.0026, 0.85445, 0.6424, 0.4479, 0.2835, 0.1649, 0.0874, 0.04677,
     0.0227, 0.011359],
    [0.000396, 0.00121, 0.004, 0.0116, 0.023, 0.038, 0.06, 0.09098, 0.13902, 0.20802,
     0.323, 0.503, 0.71, 0.862, 0.954, 0.99495, 0.995, 0.952, 0.87, 0.757, 0.631, 0.503,
     0.381, 0.265, 0.175, 0.107, 0.061, 0.032, 0.017, 0.00821, 0.004102],
    [0.06785, 0.2074, 0.6456, 1.3856, 1.74706, 1.77211, 1.6692, 1.28764, 0.81295,
     0.46518, 0.272, 0.1582, 0.07825, 0.04216, 0.0203, 0.00875, 0.0039, 0.0021, 0.00165,
     0.0011, 0.0008, 0.00034, 0.00019, 5e-05, 2e-05, 0, 0, 0, 0, 0, 0]])
XYZ_TO_RGB = np.array([[3.2404542, -1.5371385, -0.4985314],
                       [-0.9692660, 1.8760108, 0.0415560],
                       [0.0556434, -0.2040259, 1.0572252]])


def read_spd(path):
    """{name: 31 band values} of a raytracer_ai .spd file."""
    out = {}
    for block in re.split(r"\n\s*\n", open(path).read()):
        name = re.search(r"^name: (\S+)", block, re.M)
        if not name:
            continue
        rows = []
        for line in block[block.index("data:") + 5:].split("\n"):
            line = line.split("#")[0].replace(",", " ").split()
            if len(line) >= 2:
                rows.append((float(line[0]), float(line[1])))
        lam, val = np.array(rows).T
        out[name.group(1)] = np.interp(WAVE, lam, val)
    return out


def light_spectra():
    """{name: 31 band values} of the lights in raytracer_ai's library."""
    out = {}
    for f in ("cie_illuminants.spd", "measured_lamps.spd"):
        for name, v in read_spd(f"{RT}/spectra/lights/{f}").items():
            out.setdefault(name, v)
    return out


def shmics_lights(scenes):
    """{name: 31 band values} of the spectra that the emitters of the SHMICS
    scenes use, read from the scene files themselves, normalized to max 1."""
    out = {}
    pattern = re.compile(r'# emitter \S+ \S+: light:(\S+)\n.*?"spectrum L" \[([^\]]*)\]', re.S)
    for path in sorted(glob.glob(f"{scenes}/scene_*/scene_*_world.pbrt")):
        for name, values in pattern.findall(open(path).read()):
            v = np.array([float(x) for x in values.split()])
            s = np.interp(WAVE, v[0::2], v[1::2])
            if name not in out:
                out[name] = s / s.max()
            elif not np.allclose(out[name], s / s.max(), rtol=1e-4):
                raise ValueError(f"{name} has different spectra in different scenes")
    return out


def luminance(rgb):
    return np.asarray(rgb, dtype=np.float64) @ [0.2126729, 0.7151522, 0.0721750]


def lab(rgb):
    """CIE Lab (D65) of linear sRGB."""
    xyz = np.asarray(rgb) @ np.linalg.inv(XYZ_TO_RGB).T / [0.95047, 1.0, 1.08883]
    f = np.where(xyz > 216 / 24389, np.cbrt(np.maximum(xyz, 0)), (24389 / 27 * xyz + 16) / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]),
                     200 * (f[..., 1] - f[..., 2])], -1)


class Materials:
    def __init__(self, groups=("artist_paints", "colorchecker", "forest", "munsell_matt", "natural")):
        d65 = light_spectra()["d65"]
        w = CIE * d65
        w = w / w[1].sum()
        white = np.linalg.inv(XYZ_TO_RGB) @ np.ones(3)
        m = XYZ_TO_RGB @ (w * (white / w.sum(1))[:, None])    # flat 1 is exactly (1, 1, 1)
        self.to_rgb = m
        names, spectra = ["black", "white"], [np.zeros(31), np.ones(31)]
        for g in groups:
            for n, s in read_spd(f"{RT}/spectra/materials/{g}.spd").items():
                if s.min() >= 0 and s.max() <= 1:
                    names.append(f"{g}/{n}")
                    spectra.append(s)
        self.names, self.spectra = names, np.array(spectra)
        self.rgb = self.spectra @ m.T
        self.lab = lab(self.rgb)
        self.tree = cKDTree(self.lab[2:])
        self.mesh = Delaunay(self.rgb)
        self.hull = ConvexHull(self.rgb)

    def _inside(self, rgb):
        """Move colours outside the measured gamut towards their own grey."""
        rgb = np.clip(np.asarray(rgb, dtype=np.float64), 0, 1)
        grey = np.repeat(np.clip(luminance(rgb), 1e-4, 1 - 1e-4)[:, None], 3, 1)
        n, d = self.hull.equations[:, :3], self.hull.equations[:, 3] + 1e-7
        num, den = -(grey @ n.T + d), (rgb - grey) @ n.T
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.where(den > 1e-12, num / den, np.inf).min(1)
        t = np.clip(t, 0, 1)[:, None]
        return grey + t * (rgb - grey), t[:, 0] < 1

    def blend(self, rgb):
        """(N, 31) spectra with the given colours (rule 2), (N,) moved flags."""
        x, moved = self._inside(np.atleast_2d(rgb))
        k = self.mesh.find_simplex(x, tol=1e-9)
        k = np.where(k < 0, self.mesh.find_simplex(x * 0.999 + 0.0005), k)
        T = self.mesh.transform[k]
        b = np.einsum("nij,nj->ni", T[:, :3], x - T[:, 3])
        w = np.concatenate([b, 1 - b.sum(1, keepdims=True)], 1).clip(0)
        w /= w.sum(1, keepdims=True)
        return np.einsum("ni,nij->nj", w, self.spectra[self.mesh.simplices[k]]), moved

    def match(self, rgb):
        """(spectrum, description) of a single colour (rules 1 and 2)."""
        rgb = np.asarray(rgb, dtype=np.float64)
        dist, i = self.tree.query(lab(np.clip(rgb, 0, 1)))
        if dist < JND:
            return self.spectra[i + 2], f"{self.names[i + 2]} (dE {dist:.1f})"
        s, moved = self.blend(rgb)
        return s[0], "blend of measured neighbours" + (", colour moved into the measured range"
                                                       if moved[0] else "")


def write_table(materials, path, size=65):
    """Table that Mitsuba's cuda_spectral31 uses for colours and textures
    (src/render/srgb.cpp): size^3 x 32 float32, red fastest, the axes are the
    square root of linear sRGB. Returns the fraction of moved entries."""
    lin = np.linspace(0, 1, size) ** 2
    b, g, r = np.meshgrid(lin, lin, lin, indexing="ij")
    s, moved = materials.blend(np.stack([r, g, b], -1).reshape(-1, 3))
    with open(path, "wb") as f:
        f.write(b"SHMICSR1" + np.uint32(size).tobytes())
        f.write(np.pad(s, ((0, 0), (0, 1))).astype("<f4").tobytes())
    return moved.mean()


if __name__ == "__main__":
    m = Materials()
    print(len(m.names), "materials")
    rng = np.random.default_rng(1)
    enc = rng.random((20000, 3))
    lin = np.where(enc <= 0.04045, enc / 12.92, ((enc + 0.055) / 1.055) ** 2.4)
    s, moved = m.blend(lin)
    e = np.linalg.norm(lab(s @ m.to_rgb.T) - lab(lin), axis=1)
    print(f"random sRGB colours: {100 * moved.mean():.1f}% outside the measured range; "
          f"dE inside: max {e[~moved].max():.3f}; outside: median {np.median(e[moved]):.1f}")
    for path in sys.argv[1:]:
        moved = write_table(m, path)
        print(f"wrote {path}")
    L = shmics_lights(SHMICS_SCENES)
    for n, v in L.items():
        xyz = CIE @ v
        x, y = xyz[:2] / xyz.sum()
        k = (x - .3320) / (.1858 - y)
        print(f"{n:15s} xy {x:.4f} {y:.4f}  CCT about {449 * k**3 + 3525 * k**2 + 6823.3 * k + 5520.33:.0f} K")
