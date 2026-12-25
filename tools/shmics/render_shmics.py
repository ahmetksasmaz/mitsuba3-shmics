#!/usr/bin/env python3
"""Render SHMICS pbrt views with Mitsuba 3 on the GPU.

    render_shmics.py --out DIR [--seed 1] [--spp N] [--size N] view.pbrt ...

Writes DIR/scene_NNN/camK{,_radiance,_illumination,_reflectance}.exr (float32,
0400nm .. 0700nm), the layout of dataset/renders. Finished views are skipped
unless --force is given.
"""
import argparse
import os
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "build", "python"))
sys.path.insert(0, HERE)


def render(view, target, a):
    import drjit as dr
    import mitsuba as mi
    mi.set_variant("cuda_spectral31")
    from pbrt2mitsuba import scene_dict

    t0 = time.time()
    with tempfile.TemporaryDirectory() as work:
        description, spp = scene_dict(view, mi, work, spp=a.spp,
                                      resolution=(a.size, a.size) if a.size else None,
                                      surface_offset=a.surface_offset)
        # Several short passes keep single GPU launches short; the film
        # accumulates them.
        per_pass = min(a.spp_per_pass, spp)
        if per_pass < spp:
            description["integrator"]["samples_per_pass"] = per_pass
        scene = mi.load_dict(description)
    t1 = time.time()
    mi.render(scene, spp=spp, seed=a.seed * 1_000_003)
    dr.sync_thread()
    # The .exr without a suffix is written last and marks a finished view
    scene.sensors()[0].film().write(target)
    print(f"done {os.path.basename(view)}: {spp} spp, load {t1 - t0:.1f} s, "
          f"render+write {time.time() - t1:.1f} s", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("views", nargs="+")
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--spp", type=int)
    p.add_argument("--size", type=int, help="square resolution instead of the scene's")
    p.add_argument("--spp-per-pass", type=int, default=32)
    p.add_argument("--surface-offset", type=float, default=0.001,
                   help="raytracer_ai's ShadowRayEpsilon")
    p.add_argument("--force", action="store_true")
    a = p.parse_args()

    failed = 0
    for view in a.views:
        scene_name, cam = os.path.basename(view)[:-5].rsplit("_", 1)
        target = os.path.join(a.out, scene_name, cam + ".exr")
        if os.path.exists(target) and not a.force:
            print(f"skip {scene_name} {cam}", flush=True)
            continue
        os.makedirs(os.path.dirname(target), exist_ok=True)
        if len(a.views) == 1:
            render(view, target, a)
            continue
        # One process per view: Dr.Jit aborts if scenes with different kinds of
        # shapes share a process
        options = [f"--{k.replace('_', '-')}={v}" for k, v in vars(a).items()
                   if k not in ("views", "force") and v is not None]
        failed += subprocess.run([sys.executable, os.path.abspath(__file__), view,
                                  "--force", *options]).returncode != 0
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
