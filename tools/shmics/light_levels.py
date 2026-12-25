#!/usr/bin/env python3
"""Absolute light level of every scene, with the rule of dataset/tools/lighting_levels.py.

    light_levels.py <mitsuba_scenes dir> <render_scene.py output> ...

Reads the "lux" that render_scene.py printed for scenes converted with scale 1,
ranks the scenes, and gives the dimmest third 50-150 lux (low), the middle third
300-600 (well) and the brightest third 1000-2000 (high), log-spaced in rank
order. Writes levels.csv; spectralize_all.sh multiplies all lights of a scene by
its factor.
"""
import csv
import json
import sys

import numpy as np

CLASSES = [("low", 50, 150), ("well", 300, 600), ("high", 1000, 2000)]
OVERRIDES = {"house": "high"}        # outdoors in daylight: geometric middle of the class
lux = {}
for path in sys.argv[2:]:
    for line in open(path):
        if line.startswith("{"):
            r = json.loads(line)
            lux[r["scene"]] = float(np.mean(r["lux"]))
rows = []
for (name, lo, hi), group in zip(CLASSES, np.array_split(sorted(lux, key=lux.get), 3)):
    for j, scene in enumerate(group):
        target = lo * (hi / lo) ** (j / max(len(group) - 1, 1))
        if scene in OVERRIDES:
            name_, lo_, hi_ = next(c for c in CLASSES if c[0] == OVERRIDES[scene])
            target = (lo_ * hi_) ** 0.5
        else:
            name_ = name
        rows.append([scene, name_, f"{lux[scene]:.2f}", f"{target:.1f}", f"{target / lux[scene]:.6g}"])
with open(sys.argv[1] + "/levels.csv", "w", newline="") as f:
    csv.writer(f).writerows([["scene", "level", "lux_at_scale_1", "target_lux", "scale"], *sorted(rows)])
print(f"{len(rows)} scenes")
