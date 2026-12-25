#!/usr/bin/env python3
"""Render a scene made by spectralize.py on the GPU.

    render_scene.py <scene dir> --out DIR [--size 512] [--spp 512] [--seed 1]

Writes DIR/camK{,_radiance,_illumination,_reflectance}.exr for every camera
(float32, 0400nm .. 0700nm). Prints the mean illuminance in lux of the visible
surfaces, pi * 683 * sum(illumination * ybar * 10 nm).
"""
import argparse
import hashlib
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "build", "python"))
sys.path.insert(0, HERE)
os.environ.setdefault("DRJIT_NO_MEMORY_POOL", "1")     # big scenes on small GPUs

# Plugins that came with the Evermotion scenes. Only these exact files, which
# were read before use, are ever run.
PLUGINS = {
    "textures/blender_bumpmap.py": "8baab0d1f0f2bf0b55e9253c78a700ca",
    "shapes/billboard_light.py": "b12eb837d3c43519636d1bfff6d6665c",
}
# billboard_light supports RGB only: give it a spectrum ("illuminant")
SPECTRAL_LIGHT = [
    ("""            if mi.is_spectral:
                raise RuntimeError('billboard_light: only RGB variants are '
                                   'supported')
""", """            self.illuminant = props.get_texture('illuminant').eval(
                dr.zeros(mi.SurfaceInteraction3f))
"""),
    ("""            self.radiance = dr.opaque(mi.Color3f, [
                c / (math.pi * radius ** 2) for c in self.intensity])
""", """            self.radiance = self.illuminant * (
                self.intensity[0] / (math.pi * radius ** 2))
            dr.make_opaque(self.radiance)
"""),
]


def load_plugins(original, mi, dr):
    import glob
    for path in sorted(glob.glob(f"{original}/plugins/*/*.py")):
        name = "/".join(path.split("/")[-2:])
        code = open(path, "rb").read()
        if name not in PLUGINS:
            continue                   # not needed by spectral scenes
        if hashlib.md5(code).hexdigest() != PLUGINS[name]:
            raise RuntimeError(f"{path} is not the version that was checked")
        code = code.decode()
        if name.endswith("billboard_light.py"):
            for old, new in SPECTRAL_LIGHT:
                assert code.count(old) == 1
                code = code.replace(old, new)
        space = {"__name__": name}
        exec(compile(code, path, "exec"), space)
        space["register"](mi, dr)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("scene")
    p.add_argument("--out", required=True)
    p.add_argument("--size", type=int, default=512)
    p.add_argument("--spp", type=int, default=512)
    p.add_argument("--spp-per-pass", type=int, default=16)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--max-texture", type=int,
                   help="use smaller versions of larger packed textures (saves GPU memory)")
    p.add_argument("--camera", type=int, help="only this camera")
    p.add_argument("--lights", help="only this group of lights (light_groups.py); indoor lamps get a flat spectrum")
    p.add_argument("--groups", help="light_groups.json, needed for --lights")
    a = p.parse_args()

    import drjit as dr
    import mitsuba as mi
    import numpy as np
    mi.set_variant("cuda_spectral31")
    from pbrt2mitsuba import CIE_Y_INTEGRAL
    from spectral_library import CIE

    name = os.path.basename(os.path.normpath(a.scene))
    meshes = next((f"{a.scene}/{f}" for f in ("meshes.packed", "models")
                   if os.path.exists(f"{a.scene}/{f}")), None)
    if meshes:
        load_plugins(os.path.dirname(os.path.realpath(meshes)), mi, dr)
    t0 = time.time()
    # Like mi.load_file, but without joining meshes: that needs twice the memory
    options = {"size": str(a.size), "spp_per_pass": str(min(a.spp, a.spp_per_pass))}
    if a.max_texture:
        options["max_texture"] = str(a.max_texture)
    config = mi.parser.ParserConfig(mi.variant())
    config.merge_meshes = False
    if a.lights:
        from light_groups import select
        # Flat, with luminance 1 like every lamp spectrum in spectralize.py
        flat = CIE_Y_INTEGRAL / (CIE[1].sum() * 10)
        text = select(f"{a.scene}/scene.xml", json.load(open(a.groups))[name][a.lights],
                      ", ".join(f"{b}:{flat:.9g}" for b in range(400, 701, 10)) if a.lights != "outdoor" else None)
        mi.file_resolver().prepend(os.path.abspath(a.scene))
        state = mi.parser.parse_string(config, text, **options)
    else:
        state = mi.parser.parse_file(config, f"{a.scene}/scene.xml", **options)
    mi.parser.transform_all(config, state)
    scene = mi.parser.instantiate(config, state)
    scene = scene[0] if isinstance(scene, (list, tuple)) else scene
    dr.sync_thread()
    t1 = time.time()
    os.makedirs(a.out, exist_ok=True)
    result = {"scene": name, "lights": a.lights or "all", "load_s": round(t1 - t0, 1), "lux": []}
    for i, sensor in enumerate(scene.sensors()):
        if a.camera is not None and i != a.camera:
            continue
        passes = max(1, math.ceil(a.spp / a.spp_per_pass))
        spp = passes * min(a.spp, a.spp_per_pass)
        t2 = time.time()
        image = mi.render(scene, sensor=i, spp=spp, seed=a.seed * 1_000_003 + i)
        cube = np.array(image, dtype=np.float64)
        fov = float(mi.traverse(sensor)["x_fov"][0])
        open(f"{a.out}/cam{i}_fov.txt", "w").write(f"{fov:.9g}\n")
        sensor.film().write(f"{a.out}/cam{i}.exr")
        illumination, reflectance = cube[..., 31:62], cube[..., 62:93]
        lamp = np.all(reflectance == 1, -1)
        seen = np.any(reflectance > 0, -1) & ~lamp
        # Absolute radiance, as in dataset/renders. lighting_levels.py also divides by
        # CIE_Y_INTEGRAL, but only because it reads RT_SHMICS renders made before that
        # division was applied to the emitters.
        E = math.pi * 683 * (illumination @ CIE[1]) * 10
        result["lux"].append(round(float(E[seen].mean()), 3))
        result[f"cam{i}"] = {"spp": spp, "s": round(time.time() - t2, 1),
                             "surface": round(float(seen.mean()), 3),
                             "lamp": round(float(lamp.mean()), 3),
                             "finite": bool(np.isfinite(cube).all())}
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
