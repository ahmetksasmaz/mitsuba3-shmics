#!/usr/bin/env python3
"""Divide the lights of spectral scenes into window light and indoor lamps.

    light_groups.py <mitsuba_scenes dir> <scene> ... > light_groups.json

"outdoor" is everything whose spectrum must not change: skies, suns, window
panels (upright rectangles) and images of the outside. Indoor lamps form up to
three groups. Lamps of one type (same shape kind and original colour) stay
together, and types are spread so that the groups have similar power. If there
are fewer than three types, a scene with few lamps is divided lamp by lamp.
render_scene.py --lights <group> renders one group alone, indoor lamps with a
flat spectrum, so that any lamp spectra can be applied afterwards.
"""
import csv
import json
import math
import os
import sys
import xml.etree.ElementTree as ET

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "build", "python"))


def lights(root):
    """(element that emits, shape or None) in the order of lights.csv."""
    parents = {c: p for p in root.iter() for c in p}
    for e in root.iter():
        if e.tag == "emitter" and e.get("type") != "portal":
            yield e, parents[e] if e.get("type") == "area" else None
        elif e.tag == "shape" and e.get("type") == "billboard_light":
            yield e, e


def area(shape, folder, mi):
    from spectralize import placement
    p = {"type": shape.get("type"), "to_world": mi.ScalarTransform4f(placement(shape))}
    for c in shape:
        if c.tag == "string" and c.get("name") != "visibility":
            p[c.get("name")] = f"{folder}/{c.get('value')}" if c.get("name") == "filename" else c.get("value")
        elif c.tag in ("integer", "float"):
            p[c.get("name")] = (int if c.tag == "integer" else float)(c.get("value"))
    return float(np.array(mi.load_dict(p).surface_area()).ravel()[0])


def groups(folder, mi):
    from spectralize import is_window
    root = ET.parse(f"{folder}/scene.xml").getroot()
    rows = list(csv.DictReader(open(f"{folder}/lights.csv")))
    found = list(lights(root))
    assert len(found) == len(rows), folder
    outdoor, types = [], {}
    for i, ((e, shape), r) in enumerate(zip(found, rows)):
        if shape is None or is_window(shape) or r["why"].startswith("image"):
            outdoor.append(i)
            continue
        if shape.get("type") == "billboard_light":
            half = shape.find("float[@name='cutoff_angle']")
            c = math.cos(math.radians(float(half.get("value")))) if half is not None else -1
            power = float(shape.find("float[@name='intensity']").get("value")) * 2 * math.pi * (1 - c)
        else:
            rgb = e.find("texture/rgb")
            v = np.array(rgb.get("value").replace(",", " ").split(), float) if rgb is not None else np.ones(1)
            power = float((v * [0.2126, 0.7152, 0.0722]).sum() if v.size == 3 else v[0]) * math.pi * area(shape, folder, mi)
        types.setdefault((r["kind"], shape.get("type"), r["original"]), []).append((i, power))
    units = list(types.values())
    if len(units) < 3 and sum(map(len, units)) <= 12:
        units = [[x] for u in units for x in u]
    bins = [[[], 0.0] for _ in range(min(3, len(units)))]
    for u in sorted(units, key=lambda u: -sum(p for _, p in u)):
        b = min(bins, key=lambda b: b[1])
        b[0] += [i for i, _ in u]
        b[1] += sum(p for _, p in u)
    out = {"outdoor": outdoor} if outdoor else {}
    total = sum(b[1] for b in bins) or 1
    for k, (members, power) in enumerate(sorted(bins, key=lambda b: -b[1])):
        out[f"indoor{k + 1}"] = sorted(members)
        print(f"  indoor{k + 1}: {len(members)} lamps, {100 * power / total:.0f}% of the lamp power", file=sys.stderr)
    return out


def select(path, members, flat):
    """The scene file as text, with only the given lights; flat: give them a flat spectrum."""
    tree = ET.parse(path)
    root = tree.getroot()
    parents = {c: p for p in root.iter() for c in p}
    keep = set(members)
    for i, (e, _) in enumerate(list(lights(root))):
        if i not in keep:
            parents[e].remove(e)
        elif flat:
            s = next(x for x in e.iter("spectrum") if x.get("name") == "illuminant")
            s.set("value", flat)
    return ET.tostring(root, encoding="unicode")


if __name__ == "__main__":
    import mitsuba as mi
    mi.set_variant("scalar_rgb")
    result = {}
    for s in sys.argv[2:]:
        print(s, file=sys.stderr)
        result[s] = groups(f"{sys.argv[1]}/spectral/{s}", mi)
    json.dump(result, sys.stdout)
