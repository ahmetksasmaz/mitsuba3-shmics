#!/usr/bin/env python3
"""Unit checks of the shmics integrator and film (GPU, well under a minute).

    test_shmics.py [--work DIR]

Every expected value below is known analytically.
"""
import argparse
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "build", "python"))
sys.path.insert(0, HERE)

import mitsuba as mi                                          # noqa: E402

mi.set_variant("cuda_spectral31")
import pbrt2mitsuba as p2m                                    # noqa: E402
from compare_shmics import BANDS, cube                        # noqa: E402

T = mi.ScalarTransform4f
LAM = p2m.BANDS
SLOPE = 0.2 + 0.6 * (LAM - 400) / 300          # a reflectance that varies by band
LIGHT = 1.0 + (LAM - 400) / 100                # an emission that varies by band
results = []


def check(name, value, expected, tol):
    error = float(np.max(np.abs(np.asarray(value, dtype=np.float64) - expected)))
    ok = bool(np.isfinite(error) and error <= tol)
    results.append(ok)
    print(f"{'PASS' if ok else 'FAIL'}  {name}: max error {error:.2e} (allowed {tol:.0e})",
          flush=True)


def spectrum(v):
    return p2m.bands(np.broadcast_to(v, LAM.shape))


def diffuse(v):
    return {"type": "twosided", "b": {"type": "diffuse", "reflectance": spectrum(v)}}


def render(objects, spp=64, size=32, seed=0, **integrator):
    """Radiance, illumination, reflectance as (H, W, 31) arrays."""
    scene = {"type": "scene",
             "integrator": {"type": "shmics", **integrator},
             "sensor": {"type": "perspective", "fov": 30,
                        "to_world": T().look_at([0, 0, 5], [0, 0, 0], [0, 1, 0]),
                        "film": {"type": "shmicsfilm", "width": size, "height": size},
                        "sampler": {"type": "independent", "sample_count": spp}},
             **objects}
    scene = mi.load_dict(scene)
    out = np.array(mi.render(scene, spp=spp, seed=seed), dtype=np.float64)
    assert out.shape == (size, size, 93), out.shape
    return out[..., :31], out[..., 31:62], out[..., 62:], scene


def env(v=1.0):
    return {"type": "constant", "radiance": spectrum(v)}


# Objects shared by several groups
PANEL = {"type": "rectangle", "to_world": T().scale([5, 5, 1]),
         "bsdf": diffuse(0.0),
         "emitter": {"type": "area", "radiance": spectrum(LIGHT)}}
BALL = {"type": "sphere", "radius": 2.0}
LAMP = {"type": "sphere", "center": [3, 3, 4], "radius": 0.5,
        "bsdf": diffuse(0.0), "emitter": {"type": "area", "radiance": spectrum(LIGHT)}}
TINT = 0.5
MIRROR = {"type": "rectangle",
          "to_world": T().rotate([0, 1, 0], 45).scale([4, 4, 1]),
          "bsdf": {"type": "twosided",
                   "b": {"type": "conductor", "material": "none",
                         "specular_reflectance": spectrum(TINT)}}}
WALL = {"type": "rectangle", "bsdf": diffuse(SLOPE),
        "to_world": T().translate([30, 0, 0]).rotate([0, 1, 0], -90).scale([200, 200, 1])}
FLOOR = {"type": "rectangle", "to_world": T().translate([0, 0, -2]).scale([5, 5, 1]),
                  "bsdf": diffuse(SLOPE)}


def group_1(work):
    # 1. A light that fills the frame: its own radiance, reflectance 1
    L, E, R, scene = render({"light": PANEL})
    check("frame-filling light, radiance", L, LIGHT, 2e-6)
    check("frame-filling light, illumination", E, LIGHT, 2e-6)
    check("frame-filling light, reflectance", R, 1.0, 0)

    # 2. The four files: names, types, layout, and the RGB of the radiance
    path = os.path.join(work, "cam0.exr")
    scene.sensors()[0].film().write(path)
    import OpenEXR
    for c, want in (("radiance", L), ("illumination", E), ("reflectance", R)):
        got = cube(path[:-4] + f"_{c}.exr")        # also checks the 31 channel names
        check(f"file {c}", got, want, 0)
    ch = OpenEXR.File(path, separate_channels=True).channels()
    assert sorted(ch) == ["B", "G", "R"] and ch["R"].pixels.dtype == np.float32
    assert OpenEXR.File(path[:-4] + "_radiance.exr", separate_channels=True) \
        .channels()[BANDS[0]].pixels.dtype == np.float32


def group_3(work):
    # 3. The back of a light is black and captures nothing (one-sided)
    back = dict(PANEL, to_world=T().rotate([0, 1, 0], 180).scale([5, 5, 1]))
    L, E, R, _ = render({"light": back})
    check("back of a light is black", np.concatenate([L, E, R], -1), 0.0, 0)


def group_4(work):
    # 4. Convex diffuse sphere in a uniform environment: E = 1, L = rho
    L, E, R, _ = render({"s": dict(BALL, bsdf=diffuse(SLOPE)), "e": env()}, spp=256)
    check("sphere in uniform light, radiance", L.mean((0, 1)), SLOPE, 2e-3)
    check("sphere in uniform light, illumination", E.mean((0, 1)), 1.0, 3e-3)
    check("sphere in uniform light, reflectance", R, SLOPE, 1e-5)
    check("radiance = reflectance x illumination, per pixel", L, R * E, 2e-5)


def group_5(work):
    # 5. White furnace: white surfaces in uniform light show exactly that light,
    #    whatever the number of bounces between them
    box = {f"w{i}": {"type": "rectangle", "to_world": m, "bsdf": diffuse(1.0)}
           for i, m in enumerate([
               T().translate([0, 0, -1]).scale([2, 2, 1]),
               T().translate([-1.2, 0, 0]).rotate([0, 1, 0], 90),
               T().translate([0, -1.2, 0]).rotate([1, 0, 0], -90)])}
    L, E, R, _ = render({**box, "e": env()}, spp=256, max_depth=64)
    check("white furnace, radiance", L.mean((0, 1)), 1.0, 3e-3)
    check("white furnace, illumination", E.mean((0, 1)), 1.0, 3e-3)


def group_6(work):
    # 6. A mirror passes the capture on: reflectance and illumination of the
    #    surface it shows, untinted; the tint is in the radiance only.
    #    The camera sees a tilted mirror that shows a wall lit uniformly.
    L, E, R, _ = render({"m": MIRROR, "w": WALL, "e": env()}, spp=256)
    check("mirror, reflectance of the shown wall", R, SLOPE, 1e-5)
    check("mirror, radiance = tint x reflectance x illumination", L, TINT * R * E, 2e-5)


def group_7(work):
    # 7. Rough metal has no diffuse lobe and counts as specular too
    rough = dict(MIRROR, bsdf={"type": "twosided",
                               "b": {"type": "roughconductor", "material": "none", "alpha": 0.05,
                                     "specular_reflectance": spectrum(TINT)}})
    L, E, R, _ = render({"m": rough, "w": WALL, "e": env()}, spp=64)
    seen = R.mean((0, 1))
    check("rough metal shows the wall's reflectance",
          seen / seen.max() if seen.max() > 1 else seen, SLOPE, 2e-2)


def group_8(work):
    # 8. Plastic: illumination is that of a white Lambertian surface, so it
    #    must not depend on the coating or on the base colour
    _, E0, _, _ = render({"s": dict(BALL, bsdf=diffuse(SLOPE)), "l": LAMP}, spp=1024)
    for kind, b in (("plastic", {"type": "plastic", "diffuse_reflectance": spectrum(0.1)}),
                    ("rough plastic", {"type": "roughplastic", "alpha": 0.1,
                                       "diffuse_reflectance": spectrum(0.1)}),
                    ("principled", {"type": "principled", "base_color": spectrum(0.3),
                                    "roughness": 0.3, "specular": 0.5})):
        b = {"type": "twosided", "b": b}
        _, E1, _, _ = render({"s": dict(BALL, bsdf=b), "l": LAMP}, spp=1024, seed=1)
        check(f"{kind}, illumination equals the diffuse one",
              E1.mean((0, 1)) / E0.mean((0, 1)), 1.0, 1e-2)


def group_9(work):
    # 9. The radiance must equal Mitsuba's own path tracer, also with an
    #    opacity mask, plastic and glass in the scene
    mixed = {
        "floor": FLOOR,
        "masked": {"type": "rectangle", "to_world": T().translate([-0.8, 0, 0]).scale([.5, 1, 1]),
                   "bsdf": {"type": "mask", "opacity": 0.4, "b": diffuse(0.7)}},
        "glass": {"type": "sphere", "center": [0.7, 0.5, 0], "radius": 0.5,
                  "bsdf": {"type": "dielectric"}},
        "coat": {"type": "sphere", "center": [0.7, -0.6, 0], "radius": 0.4,
                 "bsdf": {"type": "roughplastic", "alpha": 0.2,
                          "diffuse_reflectance": spectrum(SLOPE)}},
        "metal": {"type": "sphere", "center": [0, 0.8, 0], "radius": 0.3,
                  "bsdf": {"type": "roughconductor", "alpha": 0.2, "material": "none"}},
        "l": LAMP, "e": env(0.2)}
    a31, _, _, scene = render(mixed, spp=4096, max_depth=12)
    path_int = mi.load_dict({"type": "path", "max_depth": 12})
    ref = np.array(mi.render(scene, integrator=path_int, spp=4096, seed=7), dtype=np.float64)
    check("mixed materials, radiance equals 'path'",
          a31.mean((0, 1)) / ref.mean((0, 1)), 1.0, 1e-2)


def group_10(work):
    # 10. The opacity mask alone, where the noise is low enough to see a bias
    #     (stock mask.cpp picks the wrong lobe if only one of them is enabled)
    masked = {"floor": FLOOR, "e": env(0.2),
              "m": {"type": "rectangle",
                    "bsdf": {"type": "mask", "opacity": 0.4, "b": diffuse(0.7)}}}
    a31, _, _, scene = render(masked, spp=2048, max_depth=12)
    path_int = mi.load_dict({"type": "path", "max_depth": 12})
    ref = np.array(mi.render(scene, integrator=path_int, spp=2048, seed=7), dtype=np.float64)
    check("opacity mask, radiance equals 'path'",
          a31.mean((0, 1)) / ref.mean((0, 1)), 1.0, 5e-3)


def group_11(work):
    """Colours become measured reflectances; lights keep the lamp's spectrum."""
    from spectral_library import CIE, Materials, luminance, shmics_lights
    from spectralize import SHMICS_SCENES
    m = Materials()
    rgb = np.array([[0.5, 0.5, 0.5], [0.3, 0.2, 0.1], [0.1, 0.25, 0.3], [0.8, 0.75, 0.6],
                    [0.02, 0.02, 0.02], [0.35, 0.08, 0.06]])
    exact, moved = m.blend(rgb)
    assert not moved.any()
    lamp = shmics_lights(SHMICS_SCENES)["led_b3"]
    got, tex = [], []
    for c in rgb:
        for store, colour in ((got, {"type": "rgb", "value": c.tolist()}),
                              (tex, {"type": "bitmap", "raw": False, "format": "variant",
                                     "data": mi.TensorXf(np.tile(c, (4, 4, 1)))})):
            L, E, R, _ = render({"panel": {**{k: v for k, v in PANEL.items() if k != "emitter"},
                                           "bsdf": {"type": "diffuse", "reflectance": colour}},
                                 "sky": env()}, spp=4, size=4)
            store.append(R.mean((0, 1)))
    got, tex = np.array(got), np.array(tex)
    check("plain colour becomes a spectrum of this colour", got @ m.to_rgb.T, rgb, 2e-3)
    check("texture and plain colour give the same spectrum", tex, got, 1e-6)
    check("table interpolation against the exact blend", got, exact, 3e-2)
    colour = [3.0, 1.0, 0.5]
    light = {"type": "d65", "color": {"type": "rgb", "value": colour}, "scale": 2.0,
             "illuminant": spectrum(lamp)}
    L = render({"panel": {**PANEL, "emitter": {"type": "area", "radiance": light}}}, spp=4)[0]
    check("light = lamp spectrum x luminance x scale", L.mean((0, 1)),
          2.0 * luminance(colour) * lamp, 1e-5)
    sky = np.zeros((8, 16, 3), np.float32) + np.array(colour, np.float32)
    L = render({"sky": {"type": "envmap", "bitmap": mi.Bitmap(sky), "scale": 2.0,
                        "illuminant": spectrum(lamp)}}, spp=4)[0]
    check("sky image = lamp spectrum x luminance x scale", L.mean((0, 1)),
          2.0 * luminance(colour) * lamp, 1e-5)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--work", default=None)
    p.add_argument("--group", help="run a single group in this process")
    a = p.parse_args()
    work = a.work or tempfile.mkdtemp()
    os.makedirs(work, exist_ok=True)

    if a.group:
        globals()[a.group](work)
        return 0 if all(results) else 1

    # One process per group: Dr.Jit aborts if scenes with different kinds of
    # shapes share a process
    groups = [n for n in globals() if n.startswith("group_")]
    failed = [g for g in groups if subprocess.run(
        [sys.executable, os.path.abspath(__file__), "--work", work, "--group", g]).returncode]
    print(f"{len(groups) - len(failed)} of {len(groups)} groups passed"
          + (f", failed: {failed}" if failed else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
