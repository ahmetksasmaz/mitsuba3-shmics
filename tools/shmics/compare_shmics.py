#!/usr/bin/env python3
"""Compare Mitsuba's SHMICS cubes with raytracer_ai's (or two Mitsuba seeds).

    compare_shmics.py --ref dataset/renders --test mitsuba_validation/seed1 \
        --sensors dataset/sensors --csv out.csv [--jobs 6] [scene_000/cam0 ...]

Per view and cube:
  ratio       mean(test) / mean(ref) over the image, per band: mean, min, max
  rmse_N      relative RMSE after averaging N x N pixel blocks. Noise falls as
              1 / N, a systematic difference stays.
  lr_ref/lr_test  left half / right half, to detect a mirrored image
  emitter_iou     agreement of the emitter masks (reflectance exactly 1)
  angle_*         angle in degrees between the illuminant RGBs that each camera
              sees, over all cameras; angle16 uses 16 x 16 block means
Only reads files; nothing is rendered.
"""
import argparse
import csv
import glob
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import OpenEXR

WAVE = np.arange(400, 701, 10)
BANDS = [f"{w:04d}nm" for w in WAVE]
CUBES = ("radiance", "illumination", "reflectance")
BLOCKS = (1, 4, 8, 16, 32)


def cube(path):
    with OpenEXR.File(path, separate_channels=True) as f:
        ch = f.channels()
        if sorted(ch) != BANDS:
            raise ValueError(f"{path}: unexpected channels {sorted(ch)[:4]} ..")
        return np.stack([np.asarray(ch[b].pixels, dtype=np.float32) for b in BANDS], -1)


def blocks(a, n):
    h, w = a.shape[0] // n * n, a.shape[1] // n * n
    return a[:h, :w].reshape(h // n, n, w // n, n, -1).mean((1, 3), dtype=np.float64)


def cameras(folder):
    out = {}
    for path in sorted(glob.glob(os.path.join(folder, "*.json"))):
        d = json.load(open(path))
        key = next(k for k in ("spectral_qe", "spectralQE", "qe", "QE") if k in d)
        qe = np.array(d[key], dtype=np.float64)
        qe = qe if qe.shape[0] == WAVE.size else qe.T
        out[os.path.basename(path)[:-5]] = qe[:, :3] * WAVE[:, None]
    return out


def angles(a, b):
    c = (a * b).sum(-1) / np.maximum(
        np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1), 1e-30)
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


def compare(job):
    view, ref_dir, test_dir, sensors = job
    ref = {c: cube(f"{ref_dir}/{view}_{c}.exr") for c in CUBES}
    test = {c: cube(f"{test_dir}/{view}_{c}.exr") for c in CUBES}
    rows = []
    for c in CUBES:
        r, t = ref[c], test[c]
        if r.shape != t.shape:
            raise ValueError(f"{view} {c}: {r.shape} against {t.shape}")
        ratio = t.mean((0, 1), dtype=np.float64) / r.mean((0, 1), dtype=np.float64)
        row = {"view": view, "cube": c,
               "finite": bool(np.isfinite(t).all()),
               "ratio": t.mean(dtype=np.float64) / r.mean(dtype=np.float64),
               "ratio_min": ratio.min(), "ratio_max": ratio.max()}
        for n in BLOCKS:
            rb, tb = blocks(r, n), blocks(t, n)
            row[f"rmse_{n}"] = np.sqrt(((tb - rb) ** 2).mean()) / rb.mean()
        half = r.shape[1] // 2
        row["lr_ref"] = r[:, :half].mean(dtype=np.float64) / r[:, half:].mean(dtype=np.float64)
        row["lr_test"] = t[:, :half].mean(dtype=np.float64) / t[:, half:].mean(dtype=np.float64)
        if c == "reflectance":
            mr, mt = (r == 1).all(-1), (t == 1).all(-1)
            union = (mr | mt).sum()
            row["emitter_iou"] = (mr & mt).sum() / union if union else 1.0
            row["emitter_px"] = int(mr.sum())
        if c == "illumination" and sensors:
            fine, coarse = [], []
            keep = (r.min(-1) > 0) & (t.min(-1) > 0)
            rb, tb = blocks(r, 16), blocks(t, 16)
            keep_b = (rb.min(-1) > 0) & (tb.min(-1) > 0)
            for qe in cameras(sensors).values():
                fine.append(angles(r[keep] @ qe, t[keep] @ qe))
                coarse.append(angles(rb[keep_b] @ qe, tb[keep_b] @ qe))
            fine, coarse = np.concatenate(fine), np.concatenate(coarse)
            row.update(angle_mean=fine.mean(), angle_p95=np.percentile(fine, 95),
                       angle16_mean=coarse.mean(), angle16_max=coarse.max())
        rows.append(row)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("views", nargs="*")
    p.add_argument("--ref", required=True)
    p.add_argument("--test", required=True)
    p.add_argument("--sensors")
    p.add_argument("--csv")
    p.add_argument("--jobs", type=int, default=6)
    a = p.parse_args()

    views = a.views or sorted(
        os.path.relpath(f, a.test)[:-len("_reflectance.exr")]
        for f in glob.glob(os.path.join(a.test, "scene_*", "cam*_reflectance.exr")))
    with ProcessPoolExecutor(a.jobs) as pool:
        rows = [r for rs in pool.map(compare, [(v, a.ref, a.test, a.sensors) for v in views])
                for r in rs]

    fields = list(dict.fromkeys(k for r in rows for k in r))
    if a.csv:
        with open(a.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fields)
            w.writeheader()
            w.writerows(rows)

    print(f"{'view':16s}{'cube':13s}{'ratio':>8s}{'band min':>9s}{'band max':>9s}"
          + "".join(f"{f'rmse{n}':>8s}" for n in BLOCKS) + "   L/R ref  test")
    for r in rows:
        print(f"{r['view']:16s}{r['cube']:13s}{r['ratio']:8.4f}{r['ratio_min']:9.4f}"
              f"{r['ratio_max']:9.4f}" + "".join(f"{r[f'rmse_{n}']:8.4f}" for n in BLOCKS)
              + f"  {r['lr_ref']:7.4f}{r['lr_test']:7.4f}"
              + (f"  IoU {r['emitter_iou']:.4f} ({r['emitter_px']} px)" if "emitter_iou" in r else "")
              + (f"  angle {r['angle_mean']:.3f} deg, 16px {r['angle16_mean']:.3f} max {r['angle16_max']:.3f}"
                 if "angle_mean" in r else "")
              + ("" if r["finite"] else "  NON-FINITE"))
    print()
    for c in CUBES:
        rs = [r for r in rows if r["cube"] == c]
        dev = max(max(abs(r["ratio_min"] - 1), abs(r["ratio_max"] - 1)) for r in rs)
        print(f"{c:13s} {len(rs)} views  mean ratio {np.mean([r['ratio'] for r in rs]):.5f}  "
              f"worst band deviation {100 * dev:.2f}%  mean rmse16 "
              f"{np.mean([r['rmse_16'] for r in rs]):.4f}")


if __name__ == "__main__":
    main()
