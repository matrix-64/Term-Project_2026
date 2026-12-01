#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Create two plain, text-free Orion constellation sky maps.

Required beside this script:
  - orion_stars.csv
  - sky_predict.py (the project's existing sky/orbit model)

Outputs:
  - orion_before.png
  - orion_after.png

The two images use the same sky projection, center, and limits. They contain
only a white background, black star points, and thin black constellation lines.
"""
from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import sky_predict as sp

ORION_LINES = [
    ("Meissa", "Betelgeuse"),
    ("Meissa", "Bellatrix"),
    ("Betelgeuse", "Alnitak"),
    ("Bellatrix", "Mintaka"),
    ("Alnitak", "Alnilam"),
    ("Alnilam", "Mintaka"),
    ("Alnitak", "Saiph"),
    ("Mintaka", "Rigel"),
    ("Saiph", "Rigel"),
]

STAR_ORDER = [
    "Meissa", "Betelgeuse", "Bellatrix", "Mintaka",
    "Alnilam", "Alnitak", "Saiph", "Rigel",
]


def decimal_year(d: date) -> float:
    start = date(d.year, 1, 1)
    end = date(d.year + 1, 1, 1)
    return d.year + (d - start).days / (end - start).days


def spherical_center(ra_deg: np.ndarray, dec_deg: np.ndarray) -> tuple[float, float]:
    """Circular/spherical mean, avoiding a bad RA mean near 0/360 degrees."""
    ra = np.deg2rad(np.asarray(ra_deg, dtype=float))
    dec = np.deg2rad(np.asarray(dec_deg, dtype=float))
    vx = np.cos(dec) * np.cos(ra)
    vy = np.cos(dec) * np.sin(ra)
    vz = np.sin(dec)
    x, y, z = np.mean(vx), np.mean(vy), np.mean(vz)
    ra0 = np.arctan2(y, x)
    dec0 = np.arctan2(z, np.hypot(x, y))
    return float(np.rad2deg(ra0) % 360.0), float(np.rad2deg(dec0))


def project_sky(ra_deg: np.ndarray, dec_deg: np.ndarray,
                ra0_deg: float, dec0_deg: float) -> tuple[np.ndarray, np.ndarray]:
    """Small-field tangent coordinates in degrees, with RA wrap handled."""
    dra = (np.asarray(ra_deg, dtype=float) - ra0_deg + 180.0) % 360.0 - 180.0
    x = dra * np.cos(np.deg2rad(dec0_deg))
    y = np.asarray(dec_deg, dtype=float) - dec0_deg
    return x, y


def read_stars(path: Path) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(f"Star catalogue not found: {path}")
    rows = sp.read_catalog(str(path))
    by_name = {row["name"]: row for row in rows}
    missing = [name for name in STAR_ORDER if name not in by_name]
    if missing:
        raise ValueError("Missing Orion stars: " + ", ".join(missing))
    return [by_name[name] for name in STAR_ORDER]


def shared_limits(x0: np.ndarray, y0: np.ndarray,
                  x1: np.ndarray, y1: np.ndarray,
                  padding: float = 0.16) -> tuple[float, float, float, float]:
    """Square limits around both epochs, guaranteeing no star/line is cropped."""
    all_x = np.concatenate([np.asarray(x0), np.asarray(x1)])
    all_y = np.concatenate([np.asarray(y0), np.asarray(y1)])
    xmin, xmax = float(all_x.min()), float(all_x.max())
    ymin, ymax = float(all_y.min()), float(all_y.max())
    cx, cy = 0.5 * (xmin + xmax), 0.5 * (ymin + ymax)
    span = max(xmax - xmin, ymax - ymin, 1.0e-3)
    half = 0.5 * span * (1.0 + 2.0 * padding)
    return cx - half, cx + half, cy - half, cy + half


def render_one(x: np.ndarray, y: np.ndarray, stars: list[dict],
               limits: tuple[float, float, float, float], output: Path) -> None:
    """Render only black constellation points/lines on a pure white canvas."""
    name_to_i = {row["name"]: i for i, row in enumerate(stars)}
    magnitudes = np.array([float(row.get("mag", 2.0)) for row in stars])

    # Relative apparent brightness: brighter stars get moderately larger dots.
    brightness = 10.0 ** (-0.4 * (magnitudes - magnitudes.min()))
    sizes = 20.0 + 75.0 * brightness

    fig = plt.figure(figsize=(8, 8), dpi=300, facecolor="white")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], facecolor="white")
    ax.set_xlim(limits[0], limits[1])
    ax.set_ylim(limits[2], limits[3])
    ax.set_aspect("equal", adjustable="box")
    ax.set_axis_off()

    # Thin black lines indicate the conventional Orion figure.
    for first, second in ORION_LINES:
        i, j = name_to_i[first], name_to_i[second]
        ax.plot([x[i], x[j]], [y[i], y[j]],
                color="black", linewidth=1.15,
                solid_capstyle="round", zorder=1)

    # No labels, glows, background stars, grid, or decorative elements.
    ax.scatter(x, y, s=sizes, color="black", linewidths=0, zorder=2)

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=300, facecolor="white", edgecolor="white",
                bbox_inches=None, pad_inches=0)
    plt.close(fig)


def main() -> None:
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Create separate plain white-background Orion before/after maps."
    )
    parser.add_argument("--catalog", type=Path, default=here / "orion_stars.csv")
    parser.add_argument("--out-dir", type=Path, default=here)
    parser.add_argument("--after-years", type=float, default=500_000.0)
    parser.add_argument("--max-step", type=float, default=0.002,
                        help="Orbit integration step in Myr; default 0.002 Myr.")
    parser.add_argument("--bar-speed", type=float, default=39.0)
    args = parser.parse_args()

    if args.after_years <= 0:
        parser.error("--after-years must be positive")
    if args.max_step <= 0:
        parser.error("--max-step must be positive")

    stars = read_stars(args.catalog)
    today_year = decimal_year(date.today())

    ra_j2000 = np.array([s["ra_deg"] for s in stars], dtype=float)
    dec_j2000 = np.array([s["dec_deg"] for s in stars], dtype=float)
    pmra = np.array([s["pmra_masyr"] for s in stars], dtype=float)
    pmdec = np.array([s["pmdec_masyr"] for s in stars], dtype=float)

    # The CSV coordinates are J2000.0. Advance them to today's epoch before
    # initializing the Galactic integration, using the project's sky routine.
    ra_now_all, dec_now_all = sp.linear_pm(
        ra_j2000, dec_j2000, pmra, pmdec,
        np.array([(today_year - 2000.0) / 1.0e6]),
    )
    ra_now, dec_now = ra_now_all[0], dec_now_all[0]

    after_myr = args.after_years / 1.0e6
    times = np.array([0.0, after_myr], dtype=float)

    print("Preparing the project's Milky Way model...")
    galaxy = sp.present_galaxy(float(after_myr), bar_speed=args.bar_speed)
    print("Integrating the Sun and Orion stars...")
    track = sp.sky_track(
        galaxy,
        ra_now,
        dec_now,
        np.array([s["parallax_mas"] for s in stars], dtype=float),
        pmra,
        pmdec,
        np.array([s["rv_kms"] for s in stars], dtype=float),
        times,
        max_step=args.max_step,
    )

    # One fixed projection center and one fixed square frame for both images.
    ra_center, dec_center = spherical_center(track["ra"][0], track["dec"][0])
    x_before, y_before = project_sky(track["ra"][0], track["dec"][0],
                                     ra_center, dec_center)
    x_after, y_after = project_sky(track["ra"][1], track["dec"][1],
                                   ra_center, dec_center)
    limits = shared_limits(x_before, y_before, x_after, y_after)

    before_path = args.out_dir / "orion_before.png"
    after_path = args.out_dir / "orion_after.png"
    render_one(x_before, y_before, stars, limits, before_path)
    render_one(x_after, y_after, stars, limits, after_path)

    print(f"Created: {before_path}")
    print(f"Created: {after_path}")
    print("Canvas: white. Marks: black. Text and background stars: none.")


if __name__ == "__main__":
    main()
