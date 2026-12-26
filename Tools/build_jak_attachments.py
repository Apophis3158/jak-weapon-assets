#!/usr/bin/env python3
"""
Procedural high-detail glTF 2.0 (.glb) generator for JAK tactical attachments:
  1. JAK Glassless Optic       -> Assets/Attachments/jak_glassless_optic/jak_glassless_optic.glb
  2. Paracord Grip             -> Assets/Attachments/paracord_grip/paracord_grip.glb
  3. Quartermaster Suppressor  -> Assets/Attachments/quartermaster_suppressor/quartermaster_suppressor.glb

Conventions:
  - Right-handed metric coordinates (1 unit = 1 meter): -Z forward, +Y up, +X right.
  - Pure Python 3 standard library only (zero external dependencies).
  - Embedded procedural PBR PNG textures (baseColor, ORM [R=AO, G=Roughness, B=Metallic],
    tangent-space OpenGL normal map) + explicit unit normals and MikkTSpace-compatible
    VEC4 tangents for crisp 1st-person close-up ViewModel shading in Godot 4.7.2.

Usage:
  py Tools/build_jak_attachments.py
"""

from __future__ import annotations

import array
import json
import math
import os
import struct
import zlib
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

Vec2 = Tuple[float, float]
Vec3 = Tuple[float, float, float]
Vec4 = Tuple[float, float, float, float]

ROOT_DIR = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# Vector & Matrix Math Helpers
# ---------------------------------------------------------------------------

def v3_add(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def v3_sub(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def v3_scale(a: Vec3, s: float) -> Vec3:
    return (a[0] * s, a[1] * s, a[2] * s)


def v3_dot(a: Vec3, b: Vec3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def v3_cross(a: Vec3, b: Vec3) -> Vec3:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def v3_len(a: Vec3) -> float:
    return math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])


def v3_norm(a: Vec3, fallback: Vec3 = (0.0, 1.0, 0.0)) -> Vec3:
    l = math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])
    if l < 1e-10:
        return fallback
    inv = 1.0 / l
    return (a[0] * inv, a[1] * inv, a[2] * inv)


def clamp01(x: float) -> float:
    if x < 0.0:
        return 0.0
    if x > 1.0:
        return 1.0
    return x


def clamp_byte(x: float) -> int:
    v = int(round(x * 255.0))
    return 0 if v < 0 else (255 if v > 255 else v)


def rot_x(p: Vec3, rad: float) -> Vec3:
    c = math.cos(rad)
    s = math.sin(rad)
    return (p[0], p[1] * c - p[2] * s, p[1] * s + p[2] * c)


def rot_y(p: Vec3, rad: float) -> Vec3:
    c = math.cos(rad)
    s = math.sin(rad)
    return (p[0] * c + p[2] * s, p[1], -p[0] * s + p[2] * c)


def rot_z(p: Vec3, rad: float) -> Vec3:
    c = math.cos(rad)
    s = math.sin(rad)
    return (p[0] * c - p[1] * s, p[0] * s + p[1] * c, p[2])


def basis_from_axis(axis: Vec3) -> Tuple[Vec3, Vec3, Vec3]:
    """Return right-handed orthonormal basis (u, v, w) where w = normalize(axis)."""
    w = v3_norm(axis, (0.0, 0.0, 1.0))
    ref = (0.0, 1.0, 0.0) if abs(w[1]) < 0.9 else (1.0, 0.0, 0.0)
    u = v3_norm(v3_cross(ref, w))
    v = v3_cross(w, u)
    return u, v, w


# ---------------------------------------------------------------------------
# Pure-Python PNG Encoder & Procedural PBR Texture Generators
# ---------------------------------------------------------------------------

def encode_png_rgb(width: int, height: int, rgb_bytes: bytearray) -> bytes:
    """Encode packed RGB bytes (width*height*3) into a valid PNG image."""
    stride = width * 3
    raw = bytearray((stride + 1) * height)
    dst = 0
    src = 0
    for _ in range(height):
        raw[dst] = 0  # filter type 0 (None)
        dst += 1
        raw[dst : dst + stride] = rgb_bytes[src : src + stride]
        dst += stride
        src += stride

    def chunk(tag: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    compressed = zlib.compress(bytes(raw), level=6)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", compressed)
        + chunk(b"IEND", b"")
    )


def hash2i(ix: int, iy: int, seed: int) -> float:
    n = (ix * 374761393 + iy * 668265263 + seed * 1442695041) & 0xFFFFFFFF
    n = ((n ^ (n >> 13)) * 1274126177) & 0xFFFFFFFF
    n ^= (n >> 16)
    return (n & 0xFFFF) / 65535.0


def tileable_value_noise(u: float, v: float, period_x: int, period_y: int, seed: int) -> float:
    fx = (u * period_x) % period_x
    fy = (v * period_y) % period_y
    x0 = int(fx)
    y0 = int(fy)
    tx = fx - x0
    ty = fy - y0
    sx = tx * tx * (3.0 - 2.0 * tx)
    sy = ty * ty * (3.0 - 2.0 * ty)
    x1 = (x0 + 1) % period_x
    y1 = (y0 + 1) % period_y
    v00 = hash2i(x0, y0, seed)
    v10 = hash2i(x1, y0, seed)
    v01 = hash2i(x0, y1, seed)
    v11 = hash2i(x1, y1, seed)
    a = v00 + (v10 - v00) * sx
    b = v01 + (v11 - v01) * sx
    return a + (b - a) * sy


def heightfield_to_normal_png(height_grid: List[float], w: int, h: int, strength: float) -> bytes:
    """Convert periodic scalar heightfield [0..1] into OpenGL tangent-space normal PNG."""
    rgb = bytearray(w * h * 3)
    idx = 0
    for y in range(h):
        ym = (y - 1) % h
        yp = (y + 1) % h
        row_y = y * w
        row_ym = ym * w
        row_yp = yp * w
        for x in range(w):
            xm = (x - 1) % w
            xp = (x + 1) % w
            dh_dx = (height_grid[row_y + xp] - height_grid[row_y + xm]) * 0.5 * strength
            dh_dy = (height_grid[row_yp + x] - height_grid[row_ym + x]) * 0.5 * strength
            nx = -dh_dx
            ny = -dh_dy
            nz = 1.0
            inv = 1.0 / math.sqrt(nx * nx + ny * ny + nz * nz)
            rgb[idx] = clamp_byte(nx * inv * 0.5 + 0.5)
            rgb[idx + 1] = clamp_byte(ny * inv * 0.5 + 0.5)
            rgb[idx + 2] = clamp_byte(nz * inv * 0.5 + 0.5)
            idx += 3
    return encode_png_rgb(w, h, rgb)


def make_anodized_metal_textures(
    base_rgb: Vec3,
    metallic: float,
    roughness: float,
    grain_strength: float = 0.06,
    aniso_stretch: int = 4,
    seed: int = 101,
    size: int = 256,
    normal_strength: float = 2.4,
    streak_weight: float = 0.55,
) -> Tuple[bytes, bytes, bytes]:
    """Generate seamless brushed/anodized metal (baseColor, ORM, normal)."""
    alb = bytearray(size * size * 3)
    orm = bytearray(size * size * 3)
    hgrid = [0.0] * (size * size)
    inv_s = 1.0 / size
    rem = 1.0 - streak_weight
    fine_w = rem * 0.65
    micro_w = rem * 0.35
    idx = 0
    p = 0
    for y in range(size):
        v = y * inv_s
        for x in range(size):
            u = x * inv_s
            # Fine brushed streaks along U + subtle micro-beadblast noise
            streak = tileable_value_noise(u, v, 8, max(8, 64 * aniso_stretch // 2), seed)
            fine = tileable_value_noise(u, v, 48, 48, seed + 17)
            micro = hash2i(x, y, seed + 53)
            h_val = streak_weight * streak + fine_w * fine + micro_w * micro
            hgrid[p] = h_val
            p += 1

            delta = (h_val - 0.5) * grain_strength
            r = clamp01(base_rgb[0] + delta)
            g = clamp01(base_rgb[1] + delta)
            b = clamp01(base_rgb[2] + delta * 1.08)
            alb[idx] = clamp_byte(r)
            alb[idx + 1] = clamp_byte(g)
            alb[idx + 2] = clamp_byte(b)

            ao = clamp01(0.92 + 0.08 * h_val)
            rough = clamp01(roughness + (0.5 - h_val) * 0.12)
            met = clamp01(metallic + (h_val - 0.5) * 0.05)
            orm[idx] = clamp_byte(ao)
            orm[idx + 1] = clamp_byte(rough)
            orm[idx + 2] = clamp_byte(met)
            idx += 3

    return (
        encode_png_rgb(size, size, alb),
        encode_png_rgb(size, size, orm),
        heightfield_to_normal_png(hgrid, size, size, strength=normal_strength),
    )


def make_polymer_stipple_textures(
    base_rgb: Vec3,
    roughness: float = 0.70,
    metallic: float = 0.10,
    seed: int = 211,
    size: int = 256,
    normal_strength: float = 4.2,
) -> Tuple[bytes, bytes, bytes]:
    """Generate micro-stippled tactical matte polymer textures."""
    alb = bytearray(size * size * 3)
    orm = bytearray(size * size * 3)
    hgrid = [0.0] * (size * size)
    inv_s = 1.0 / size
    idx = 0
    p = 0
    for y in range(size):
        v = y * inv_s
        for x in range(size):
            u = x * inv_s
            n1 = tileable_value_noise(u, v, 48, 48, seed)
            n2 = tileable_value_noise(u, v, 96, 96, seed + 19)
            n3 = hash2i(x, y, seed + 71)
            h_val = 0.45 * n1 + 0.35 * n2 + 0.20 * n3
            hgrid[p] = h_val
            p += 1

            delta = (h_val - 0.5) * 0.045
            alb[idx] = clamp_byte(clamp01(base_rgb[0] + delta))
            alb[idx + 1] = clamp_byte(clamp01(base_rgb[1] + delta))
            alb[idx + 2] = clamp_byte(clamp01(base_rgb[2] + delta))

            ao = clamp01(0.84 + 0.16 * h_val)
            rough = clamp01(roughness + (0.5 - h_val) * 0.14)
            orm[idx] = clamp_byte(ao)
            orm[idx + 1] = clamp_byte(rough)
            orm[idx + 2] = clamp_byte(metallic)
            idx += 3

    return (
        encode_png_rgb(size, size, alb),
        encode_png_rgb(size, size, orm),
        heightfield_to_normal_png(hgrid, size, size, strength=normal_strength),
    )


def make_paracord_weave_textures(
    base_rgb: Vec3 = (0.46, 0.41, 0.30),
    accent_rgb: Vec3 = (0.26, 0.23, 0.17),
    size: int = 256,
) -> Tuple[bytes, bytes, bytes]:
    """
    Generate realistic braided 550 paracord herringbone/diamond nylon sheath textures.
    UV convention: U = along cord length, V = around cord circumference.
    """
    alb = bytearray(size * size * 3)
    orm = bytearray(size * size * 3)
    hgrid = [0.0] * (size * size)
    inv_s = 1.0 / size
    tau = math.pi * 2.0
    # 8x8 braided diamond carrier strands
    ku = 8.0
    kv = 6.0
    idx = 0
    p = 0
    for y in range(size):
        v = y * inv_s
        for x in range(size):
            u = x * inv_s
            # Diagonal crossing nylon carrier strands (S-twist & Z-twist)
            a = u * ku + v * kv
            b = u * ku - v * kv
            # Alternating over/under weave phase
            sa = math.sin(a * tau)
            sb = math.sin(b * tau)
            ca = math.cos(a * tau)
            cb = math.cos(b * tau)

            # Strand ridge profiles (rounded cordage carriers)
            ridge_a = 0.5 + 0.5 * math.cos((a % 1.0 - 0.5) * tau)
            ridge_b = 0.5 + 0.5 * math.cos((b % 1.0 - 0.5) * tau)
            # Over/under mask creates authentic diamond braid interleaving
            over_a = 0.5 + 0.5 * math.tanh((sa * cb - sb * ca) * 2.5)
            braid_h = over_a * ridge_a + (1.0 - over_a) * ridge_b

            # Fine parallel nylon filament micro-grooves along each carrier
            fil_a = 0.5 + 0.5 * math.sin((a * 5.0) * tau)
            fil_b = 0.5 + 0.5 * math.sin((b * 5.0) * tau)
            filament = over_a * fil_a + (1.0 - over_a) * fil_b
            fuzz = tileable_value_noise(u, v, 32, 32, 907)

            h_val = clamp01(0.76 * braid_h + 0.14 * filament + 0.10 * fuzz)
            hgrid[p] = h_val
            p += 1

            # Subtle dark olive/charcoal weave tonal variation + crevice darkening
            t = clamp01(0.25 + 0.75 * braid_h)
            sheen_var = (over_a - 0.5) * 0.035 + (fuzz - 0.5) * 0.03
            r = clamp01(accent_rgb[0] + (base_rgb[0] - accent_rgb[0]) * t + sheen_var)
            g = clamp01(accent_rgb[1] + (base_rgb[1] - accent_rgb[1]) * t + sheen_var)
            b_c = clamp01(accent_rgb[2] + (base_rgb[2] - accent_rgb[2]) * t + sheen_var * 0.9)
            alb[idx] = clamp_byte(r)
            alb[idx + 1] = clamp_byte(g)
            alb[idx + 2] = clamp_byte(b_c)

            ao = clamp01(0.55 + 0.45 * braid_h)
            rough = clamp01(0.93 - 0.12 * braid_h + (0.5 - filament) * 0.04)
            orm[idx] = clamp_byte(ao)
            orm[idx + 1] = clamp_byte(rough)
            orm[idx + 2] = 0  # dielectric nylon (metallic = 0)
            idx += 3

    return (
        encode_png_rgb(size, size, alb),
        encode_png_rgb(size, size, orm),
        heightfield_to_normal_png(hgrid, size, size, strength=7.5),
    )


def make_3dprint_white_textures(
    base_rgb: Vec3 = (0.86, 0.875, 0.89),
    size: int = 256,
    layers: float = 84.0,
    normal_strength: float = 3.2,
) -> Tuple[bytes, bytes, bytes]:
    """
    Generate authentic MW3 JAK chalky matte off-white 3D-printed polymer textures
    with visible horizontal FDM/SLS layer lines, subtle extrusion jitter, and light-grey mottling.
    """
    alb = bytearray(size * size * 3)
    orm = bytearray(size * size * 3)
    hgrid = [0.0] * (size * size)
    inv_s = 1.0 / size
    tau = math.pi * 2.0
    idx = 0
    p = 0
    for y in range(size):
        v = y * inv_s
        layer_idx = int(v * layers)
        layer_jit = (hash2i(layer_idx, 13, 601) - 0.5) * 0.28
        layer_tone = (hash2i(layer_idx, 29, 613) - 0.5) * 0.032
        # Rounded FDM bead ridge profile with crisp trough between layers
        phase = (v * layers) % 1.0
        bead = math.pow(max(0.0, math.sin(phase * math.pi)), 0.55)
        for x in range(size):
            u = x * inv_s
            mottle = tileable_value_noise(u, v, 10, 10, 619)
            sls_med = tileable_value_noise(u, v, 32, 32, 631)
            grain = hash2i(x, y, 641)
            wobble = (tileable_value_noise(u, v, 16, 48, 647) - 0.5) * 0.14
            h_val = clamp01(0.56 * bead + 0.16 * mottle + 0.12 * sls_med + 0.10 * grain + layer_jit * 0.22 + wobble)
            hgrid[p] = h_val
            p += 1

            # Chalky off-white with subtle crevice darkening in layer troughs & light-grey SLS mottling
            shade = (bead - 0.55) * 0.065 + layer_tone + (mottle - 0.5) * 0.075 + (grain - 0.5) * 0.025
            r = clamp01(base_rgb[0] + shade)
            g = clamp01(base_rgb[1] + shade)
            b = clamp01(base_rgb[2] + shade * 1.02)
            alb[idx] = clamp_byte(r)
            alb[idx + 1] = clamp_byte(g)
            alb[idx + 2] = clamp_byte(b)

            ao = clamp01(0.78 + 0.22 * bead - (1.0 - mottle) * 0.05)
            rough = clamp01(0.68 + (0.5 - bead) * 0.10 + (0.5 - mottle) * 0.06)
            orm[idx] = clamp_byte(ao)
            orm[idx + 1] = clamp_byte(clamp(rough, 0.62, 0.76))
            orm[idx + 2] = clamp_byte(0.03)
            idx += 3

    return (
        encode_png_rgb(size, size, alb),
        encode_png_rgb(size, size, orm),
        heightfield_to_normal_png(hgrid, size, size, strength=normal_strength),
    )


def clamp(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else (hi if x > hi else x)


def make_3dprint_black_sintered_textures(
    base_rgb: Vec3 = (0.105, 0.112, 0.125),
    size: int = 256,
    layers: float = 72.0,
    normal_strength: float = 3.8,
) -> Tuple[bytes, bytes, bytes]:
    """
    Generate matte black rough-sintered PA12-CF / bedliner 3D-printed polymer textures
    with coarse micro-pebble relief and subtle horizontal layer striations.
    """
    alb = bytearray(size * size * 3)
    orm = bytearray(size * size * 3)
    hgrid = [0.0] * (size * size)
    inv_s = 1.0 / size
    idx = 0
    p = 0
    for y in range(size):
        v = y * inv_s
        layer_idx = int(v * layers)
        layer_tone = (hash2i(layer_idx, 17, 701) - 0.5) * 0.018
        bead = math.pow(max(0.0, math.sin(((v * layers) % 1.0) * math.pi)), 0.7)
        for x in range(size):
            u = x * inv_s
            pebble1 = tileable_value_noise(u, v, 56, 56, 709)
            pebble2 = tileable_value_noise(u, v, 112, 112, 719)
            speck = hash2i(x, y, 727)
            h_val = clamp01(0.24 * bead + 0.34 * pebble1 + 0.24 * pebble2 + 0.18 * speck)
            hgrid[p] = h_val
            p += 1

            delta = (h_val - 0.5) * 0.075 + layer_tone
            r = clamp01(base_rgb[0] + delta)
            g = clamp01(base_rgb[1] + delta)
            b = clamp01(base_rgb[2] + delta * 1.04)
            alb[idx] = clamp_byte(r)
            alb[idx + 1] = clamp_byte(g)
            alb[idx + 2] = clamp_byte(b)

            ao = clamp01(0.72 + 0.28 * h_val)
            rough = clamp(0.78 + (0.5 - h_val) * 0.14, 0.70, 0.86)
            orm[idx] = clamp_byte(ao)
            orm[idx + 1] = clamp_byte(rough)
            orm[idx + 2] = clamp_byte(0.06)
            idx += 3

    return (
        encode_png_rgb(size, size, alb),
        encode_png_rgb(size, size, orm),
        heightfield_to_normal_png(hgrid, size, size, strength=normal_strength),
    )


def make_beadblast_gunmetal_textures(
    base_rgb: Vec3 = (0.24, 0.26, 0.29),
    metallic: float = 0.76,
    roughness: float = 0.42,
    size: int = 256,
    seed: int = 809,
    normal_strength: float = 1.2,
) -> Tuple[bytes, bytes, bytes]:
    """Generate smooth satin-matte bead-blasted graphite gunmetal (no heavy streaks)."""
    alb = bytearray(size * size * 3)
    orm = bytearray(size * size * 3)
    hgrid = [0.0] * (size * size)
    inv_s = 1.0 / size
    idx = 0
    p = 0
    for y in range(size):
        v = y * inv_s
        for x in range(size):
            u = x * inv_s
            n1 = tileable_value_noise(u, v, 32, 32, seed)
            n2 = tileable_value_noise(u, v, 64, 64, seed + 19)
            micro = hash2i(x, y, seed + 41)
            h_val = 0.35 * n1 + 0.35 * n2 + 0.30 * micro
            hgrid[p] = h_val
            p += 1

            delta = (h_val - 0.5) * 0.042
            alb[idx] = clamp_byte(clamp01(base_rgb[0] + delta))
            alb[idx + 1] = clamp_byte(clamp01(base_rgb[1] + delta))
            alb[idx + 2] = clamp_byte(clamp01(base_rgb[2] + delta * 1.04))

            ao = clamp01(0.92 + 0.08 * h_val)
            rough = clamp(roughness + (0.5 - h_val) * 0.09, 0.32, 0.54)
            met = clamp(metallic + (h_val - 0.5) * 0.04, 0.65, 0.88)
            orm[idx] = clamp_byte(ao)
            orm[idx + 1] = clamp_byte(rough)
            orm[idx + 2] = clamp_byte(met)
            idx += 3

    return (
        encode_png_rgb(size, size, alb),
        encode_png_rgb(size, size, orm),
        heightfield_to_normal_png(hgrid, size, size, strength=normal_strength),
    )


def make_carbon_fiber_weave_textures(
    size: int = 256,
    cells: float = 16.0,
    normal_strength: float = 2.8,
) -> Tuple[bytes, bytes, bytes]:
    """
    Generate authentic dark 2x2 twill woven carbon-fiber PBR textures
    matching the rear housing deck of the MW3 JAK Glassless Optic.
    """
    alb = bytearray(size * size * 3)
    orm = bytearray(size * size * 3)
    hgrid = [0.0] * (size * size)
    inv_s = 1.0 / size
    tau = math.pi * 2.0
    idx = 0
    p = 0
    for y in range(size):
        v = y * inv_s
        for x in range(size):
            u = x * inv_s
            fu = u * cells
            fv = v * cells
            iu = int(fu)
            iv = int(fv)
            lu = fu - iu
            lv = fv - iv
            # 2x2 twill weave pattern
            twill = ((iu + iv) % 4) < 2
            if twill:
                # Warp tow running along U
                arch = math.sin(lv * math.pi)
                sheen = 0.5 + 0.5 * math.cos((lu - 0.5) * tau)
                tone = 0.14 + 0.18 * arch * (0.65 + 0.35 * sheen)
                rough = 0.30 + (1.0 - arch) * 0.14
            else:
                # Weft tow running along V
                arch = math.sin(lu * math.pi)
                sheen = 0.5 + 0.5 * math.cos((lv - 0.5) * tau)
                tone = 0.055 + 0.075 * arch * (0.65 + 0.35 * sheen)
                rough = 0.42 + (1.0 - arch) * 0.10
            micro = (hash2i(x, y, 881) - 0.5) * 0.02
            h_val = clamp01(0.25 + 0.65 * arch + micro)
            hgrid[p] = h_val
            p += 1

            r = clamp01(tone + micro * 0.5)
            g = clamp01(tone * 1.02 + micro * 0.5)
            b = clamp01(tone * 1.08 + micro * 0.5)
            alb[idx] = clamp_byte(r)
            alb[idx + 1] = clamp_byte(g)
            alb[idx + 2] = clamp_byte(b)

            ao = clamp01(0.68 + 0.32 * arch)
            orm[idx] = clamp_byte(ao)
            orm[idx + 1] = clamp_byte(clamp(rough, 0.28, 0.46))
            orm[idx + 2] = clamp_byte(0.14)
            idx += 3

    return (
        encode_png_rgb(size, size, alb),
        encode_png_rgb(size, size, orm),
        heightfield_to_normal_png(hgrid, size, size, strength=normal_strength),
    )


def make_heat_tinted_steel_textures(size: int = 256) -> Tuple[bytes, bytes, bytes]:
    """
    Generate brushed raw stainless/titanium inner baffle core texture with
    fine lathe turn marks and subtle suppressor thermal-patina banding.
    """
    alb = bytearray(size * size * 3)
    orm = bytearray(size * size * 3)
    hgrid = [0.0] * (size * size)
    inv_s = 1.0 / size
    idx = 0
    p = 0
    for y in range(size):
        v = y * inv_s
        # Subtle warm bronze/straw thermal tint wave along axial V
        heat = 0.5 + 0.5 * math.sin(v * math.pi * 4.0)
        for x in range(size):
            u = x * inv_s
            # Crisp circumferential lathe brushing along U
            turn = tileable_value_noise(u, v, 6, 96, 409)
            micro = tileable_value_noise(u, v, 24, 64, 431)
            speck = hash2i(x, y, 457)
            h_val = 0.62 * turn + 0.28 * micro + 0.10 * speck
            hgrid[p] = h_val
            p += 1

            # Brushed steel #767C85 blended lightly with warm heat-tint #685D51
            cool_r, cool_g, cool_b = 0.48, 0.51, 0.55
            warm_r, warm_g, warm_b = 0.44, 0.39, 0.34
            mix_h = 0.28 * heat
            delta = (h_val - 0.5) * 0.09
            r = clamp01(cool_r * (1.0 - mix_h) + warm_r * mix_h + delta)
            g = clamp01(cool_g * (1.0 - mix_h) + warm_g * mix_h + delta)
            b = clamp01(cool_b * (1.0 - mix_h) + warm_b * mix_h + delta)
            alb[idx] = clamp_byte(r)
            alb[idx + 1] = clamp_byte(g)
            alb[idx + 2] = clamp_byte(b)

            ao = clamp01(0.88 + 0.12 * h_val)
            rough = clamp01(0.28 + (0.5 - h_val) * 0.12 + mix_h * 0.05)
            met = clamp01(0.92 - mix_h * 0.04)
            orm[idx] = clamp_byte(ao)
            orm[idx + 1] = clamp_byte(rough)
            orm[idx + 2] = clamp_byte(met)
            idx += 3

    return (
        encode_png_rgb(size, size, alb),
        encode_png_rgb(size, size, orm),
        heightfield_to_normal_png(hgrid, size, size, strength=3.6),
    )


# ---------------------------------------------------------------------------
# Mesh Buffer & Geometry Primitives
# ---------------------------------------------------------------------------

class PrimitiveBuffer:
    """Accumulates vertices & triangles for a single material within a mesh node."""

    def __init__(self, material_name: str) -> None:
        self.material_name = material_name
        self.positions: List[Vec3] = []
        self.normals: List[Vec3] = []
        self.uvs: List[Vec2] = []
        self.indices: List[int] = []

    def add_vertex(self, p: Vec3, n: Vec3, uv: Vec2) -> int:
        idx = len(self.positions)
        self.positions.append(p)
        self.normals.append(v3_norm(n))
        self.uvs.append(uv)
        return idx

    def add_tri(self, i0: int, i1: int, i2: int) -> None:
        p0, p1, p2 = self.positions[i0], self.positions[i1], self.positions[i2]
        cross = v3_cross(v3_sub(p1, p0), v3_sub(p2, p0))
        if v3_dot(cross, cross) < 1e-18:
            return
        self.indices.extend((i0, i1, i2))

    def add_flat_tri(self, p0: Vec3, p1: Vec3, p2: Vec3, uv_scale: float = 12.0) -> None:
        e1 = v3_sub(p1, p0)
        e2 = v3_sub(p2, p0)
        n_raw = v3_cross(e1, e2)
        if v3_dot(n_raw, n_raw) < 1e-18:
            return
        n = v3_norm(n_raw)
        uv0, uv1, uv2 = self._box_project_uvs((p0, p1, p2), n, uv_scale)
        i0 = self.add_vertex(p0, n, uv0)
        i1 = self.add_vertex(p1, n, uv1)
        i2 = self.add_vertex(p2, n, uv2)
        self.indices.extend((i0, i1, i2))

    def add_flat_quad(
        self,
        p0: Vec3,
        p1: Vec3,
        p2: Vec3,
        p3: Vec3,
        uv_scale: float = 12.0,
        uvs: Optional[Tuple[Vec2, Vec2, Vec2, Vec2]] = None,
    ) -> None:
        e1 = v3_sub(p1, p0)
        e2 = v3_sub(p2, p0)
        n_raw = v3_cross(e1, e2)
        if v3_dot(n_raw, n_raw) < 1e-18:
            n_raw = v3_cross(v3_sub(p2, p0), v3_sub(p3, p0))
            if v3_dot(n_raw, n_raw) < 1e-18:
                return
        n = v3_norm(n_raw)
        if uvs is None:
            uv0, uv1, uv2, uv3 = self._box_project_uvs((p0, p1, p2, p3), n, uv_scale)
        else:
            uv0, uv1, uv2, uv3 = uvs
        i0 = self.add_vertex(p0, n, uv0)
        i1 = self.add_vertex(p1, n, uv1)
        i2 = self.add_vertex(p2, n, uv2)
        i3 = self.add_vertex(p3, n, uv3)
        self.add_tri(i0, i1, i2)
        self.add_tri(i0, i2, i3)

    @staticmethod
    def _box_project_uvs(pts: Sequence[Vec3], n: Vec3, scale: float) -> List[Vec2]:
        ax, ay, az = abs(n[0]), abs(n[1]), abs(n[2])
        if ax >= ay and ax >= az:
            return [(p[2] * scale, -p[1] * scale) for p in pts]
        if ay >= ax and ay >= az:
            return [(p[0] * scale, p[2] * scale) for p in pts]
        return [(p[0] * scale, -p[1] * scale) for p in pts]

    def compute_tangents(self) -> List[Vec4]:
        """Compute per-vertex MikkTSpace-compatible VEC4 tangents (xyz + handedness w)."""
        n_verts = len(self.positions)
        tan1 = [[0.0, 0.0, 0.0] for _ in range(n_verts)]
        tan2 = [[0.0, 0.0, 0.0] for _ in range(n_verts)]

        idxs = self.indices
        pos = self.positions
        uvs = self.uvs
        for t in range(0, len(idxs), 3):
            i0, i1, i2 = idxs[t], idxs[t + 1], idxs[t + 2]
            p0, p1, p2 = pos[i0], pos[i1], pos[i2]
            w0, w1, w2 = uvs[i0], uvs[i1], uvs[i2]
            x1, y1, z1 = p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]
            x2, y2, z2 = p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]
            s1, t1 = w1[0] - w0[0], w1[1] - w0[1]
            s2, t2 = w2[0] - w0[0], w2[1] - w0[1]
            denom = s1 * t2 - s2 * t1
            if abs(denom) < 1e-12:
                continue
            r = 1.0 / denom
            sdir = ((t2 * x1 - t1 * x2) * r, (t2 * y1 - t1 * y2) * r, (t2 * z1 - t1 * z2) * r)
            tdir = ((s1 * x2 - s2 * x1) * r, (s1 * y2 - s2 * y1) * r, (s1 * z2 - s2 * z1) * r)
            for idx in (i0, i1, i2):
                tan1[idx][0] += sdir[0]
                tan1[idx][1] += sdir[1]
                tan1[idx][2] += sdir[2]
                tan2[idx][0] += tdir[0]
                tan2[idx][1] += tdir[1]
                tan2[idx][2] += tdir[2]

        out: List[Vec4] = []
        for i in range(n_verts):
            n = self.normals[i]
            t_vec = (tan1[i][0], tan1[i][1], tan1[i][2])
            # Gram-Schmidt orthogonalize T against N
            ndott = v3_dot(n, t_vec)
            orth = (t_vec[0] - n[0] * ndott, t_vec[1] - n[1] * ndott, t_vec[2] - n[2] * ndott)
            if v3_dot(orth, orth) < 1e-12:
                u_fb, _, _ = basis_from_axis(n)
                out.append((u_fb[0], u_fb[1], u_fb[2], 1.0))
            else:
                tn = v3_norm(orth)
                b_vec = (tan2[i][0], tan2[i][1], tan2[i][2])
                handed = 1.0 if v3_dot(v3_cross(n, tn), b_vec) >= 0.0 else -1.0
                out.append((tn[0], tn[1], tn[2], handed))
        return out


class MeshNodeBuilder:
    """High-level CAD geometry builder that groups primitives by material for one glTF node."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.primitives: Dict[str, PrimitiveBuffer] = {}

    def mat(self, material_name: str) -> PrimitiveBuffer:
        buf = self.primitives.get(material_name)
        if buf is None:
            buf = PrimitiveBuffer(material_name)
            self.primitives[material_name] = buf
        return buf

    # --- Solid 3D Primitives ---

    def add_box(
        self,
        material: str,
        center: Vec3,
        size: Vec3,
        uv_scale: float = 12.0,
        transform: Optional[Callable[[Vec3], Vec3]] = None,
    ) -> None:
        hx, hy, hz = size[0] * 0.5, size[1] * 0.5, size[2] * 0.5
        cx, cy, cz = center
        pts = [
            (cx - hx, cy - hy, cz - hz),  # 0
            (cx + hx, cy - hy, cz - hz),  # 1
            (cx + hx, cy + hy, cz - hz),  # 2
            (cx - hx, cy + hy, cz - hz),  # 3
            (cx - hx, cy - hy, cz + hz),  # 4
            (cx + hx, cy - hy, cz + hz),  # 5
            (cx + hx, cy + hy, cz + hz),  # 6
            (cx - hx, cy + hy, cz + hz),  # 7
        ]
        if transform is not None:
            pts = [transform(p) for p in pts]
        buf = self.mat(material)
        # Outward CCW faces
        faces = (
            (0, 3, 2, 1),  # -Z
            (4, 5, 6, 7),  # +Z
            (0, 4, 7, 3),  # -X
            (1, 2, 6, 5),  # +X
            (0, 1, 5, 4),  # -Y
            (3, 7, 6, 2),  # +Y
        )
        for a, b, c, d in faces:
            buf.add_flat_quad(pts[a], pts[b], pts[c], pts[d], uv_scale=uv_scale)

    def add_chamfered_box(
        self,
        material: str,
        center: Vec3,
        size: Vec3,
        bevel: float = 0.0012,
        bevel_z: Optional[float] = None,
        uv_scale: float = 12.0,
        transform: Optional[Callable[[Vec3], Vec3]] = None,
    ) -> None:
        """True 3-axis chamfered block (26 faces) with crisp 45-degree specular catch-lights."""
        hx, hy, hz = size[0] * 0.5, size[1] * 0.5, size[2] * 0.5
        bxy = min(bevel, hx * 0.45, hy * 0.45)
        bz = min(bevel if bevel_z is None else bevel_z, hz * 0.45)
        cx, cy, cz = center

        def oct_ring(z_val: float, shrink: float) -> List[Vec3]:
            rx = hx - shrink
            ry = hy - shrink
            c = max(0.0, bxy - shrink * 0.4)
            # CCW when looking from +Z toward -Z
            ring = [
                (cx + rx - c, cy + ry, z_val),
                (cx - rx + c, cy + ry, z_val),
                (cx - rx, cy + ry - c, z_val),
                (cx - rx, cy - ry + c, z_val),
                (cx - rx + c, cy - ry, z_val),
                (cx + rx - c, cy - ry, z_val),
                (cx + rx, cy - ry + c, z_val),
                (cx + rx, cy + ry - c, z_val),
            ]
            if transform is not None:
                return [transform(p) for p in ring]
            return ring

        stations = [
            oct_ring(cz - hz, bz),
            oct_ring(cz - hz + bz, 0.0),
            oct_ring(cz + hz - bz, 0.0),
            oct_ring(cz + hz, bz),
        ]
        self.add_loft(
            material,
            stations,
            closed=True,
            cap_start=True,
            cap_end=True,
            smooth_ring=False,
            uv_scale=uv_scale,
        )

    def add_loft(
        self,
        material: str,
        stations: Sequence[Sequence[Vec3]],
        closed: bool = True,
        cap_start: bool = True,
        cap_end: bool = True,
        smooth_ring: bool = False,
        uv_scale: float = 12.0,
        flip: bool = False,
    ) -> None:
        """
        Loft a solid surface through ordered 3D cross-section rings.
        Convention: when stations progress along a direction D (e.g. -Z -> +Z),
        ring points ordered CCW when looking from end toward start produce outward normals.
        """
        if len(stations) < 2:
            return
        m = len(stations[0])
        if m < 3:
            return
        buf = self.mat(material)

        # Auto-check outward orientation on first band if closed
        if closed:
            # Compute ring 0 centroid & average normal dot radial vector
            c0 = (
                sum(p[0] for p in stations[0]) / m,
                sum(p[1] for p in stations[0]) / m,
                sum(p[2] for p in stations[0]) / m,
            )
            c1 = (
                sum(p[0] for p in stations[1]) / m,
                sum(p[1] for p in stations[1]) / m,
                sum(p[2] for p in stations[1]) / m,
            )
            cm = ((c0[0] + c1[0]) * 0.5, (c0[1] + c1[1]) * 0.5, (c0[2] + c1[2]) * 0.5)
            score = 0.0
            for j in range(m):
                jn = (j + 1) % m
                p00 = stations[0][j]
                p01 = stations[0][jn]
                p10 = stations[1][j]
                n_est = v3_cross(v3_sub(p10, p00), v3_sub(p01, p00))
                mid = ((p00[0] + p01[0] + p10[0]) / 3.0, (p00[1] + p01[1] + p10[1]) / 3.0, (p00[2] + p01[2] + p10[2]) / 3.0)
                score += v3_dot(n_est, v3_sub(mid, cm))
            invert = (score < 0.0) ^ flip
        else:
            invert = flip

        seg_count = m if closed else m - 1

        if not smooth_ring:
            for s in range(len(stations) - 1):
                r0 = stations[s]
                r1 = stations[s + 1]
                for j in range(seg_count):
                    jn = (j + 1) % m
                    p00, p01, p11, p10 = r0[j], r0[jn], r1[jn], r1[j]
                    if invert:
                        buf.add_flat_quad(p00, p01, p11, p10, uv_scale=uv_scale)
                    else:
                        buf.add_flat_quad(p00, p10, p11, p01, uv_scale=uv_scale)
        else:
            # Smooth around ring, flat or smooth across stations
            ring_u: List[float] = [0.0]
            for j in range(seg_count):
                jn = (j + 1) % m
                ring_u.append(ring_u[-1] + v3_len(v3_sub(stations[0][jn], stations[0][j])))
            station_v: List[float] = [0.0]
            for s in range(len(stations) - 1):
                c0 = (
                    sum(p[0] for p in stations[s]) / m,
                    sum(p[1] for p in stations[s]) / m,
                    sum(p[2] for p in stations[s]) / m,
                )
                c1 = (
                    sum(p[0] for p in stations[s + 1]) / m,
                    sum(p[1] for p in stations[s + 1]) / m,
                    sum(p[2] for p in stations[s + 1]) / m,
                )
                station_v.append(station_v[-1] + v3_len(v3_sub(c1, c0)))

            # Compute vertex normals per (s, j)
            ns = len(stations)
            v_indices: List[List[int]] = []
            for s in range(ns):
                row_idx: List[int] = []
                r_curr = stations[s]
                r_prev = stations[max(0, s - 1)]
                r_next = stations[min(ns - 1, s + 1)]
                for j in range(seg_count + 1):
                    jj = j % m
                    jp = (jj - 1) % m
                    jn = (jj + 1) % m
                    du = v3_sub(r_curr[jn], r_curr[jp])
                    dv = v3_sub(r_next[jj], r_prev[jj])
                    n = v3_norm(v3_cross(du, dv) if invert else v3_cross(dv, du))
                    uv = (ring_u[j] * uv_scale, station_v[s] * uv_scale)
                    row_idx.append(buf.add_vertex(r_curr[jj], n, uv))
                v_indices.append(row_idx)
            for s in range(ns - 1):
                for j in range(seg_count):
                    i00 = v_indices[s][j]
                    i01 = v_indices[s][j + 1]
                    i10 = v_indices[s + 1][j]
                    i11 = v_indices[s + 1][j + 1]
                    if invert:
                        buf.add_tri(i00, i01, i11)
                        buf.add_tri(i00, i11, i10)
                    else:
                        buf.add_tri(i00, i10, i11)
                        buf.add_tri(i00, i11, i01)

        # Flat caps for closed convex/star-shaped cross-sections
        if closed and cap_start:
            r = stations[0]
            c = (
                sum(p[0] for p in r) / m,
                sum(p[1] for p in r) / m,
                sum(p[2] for p in r) / m,
            )
            # Start cap normal should point opposite to station progression (c0 - c1)
            c1 = (
                sum(p[0] for p in stations[1]) / m,
                sum(p[1] for p in stations[1]) / m,
                sum(p[2] for p in stations[1]) / m,
            )
            want = v3_sub(c, c1)
            test_n = v3_cross(v3_sub(r[1], r[0]), v3_sub(c, r[0]))
            flip_cap = v3_dot(test_n, want) < 0.0
            for j in range(m):
                jn = (j + 1) % m
                if flip_cap:
                    buf.add_flat_tri(c, r[jn], r[j], uv_scale=uv_scale)
                else:
                    buf.add_flat_tri(c, r[j], r[jn], uv_scale=uv_scale)

        if closed and cap_end:
            r = stations[-1]
            c = (
                sum(p[0] for p in r) / m,
                sum(p[1] for p in r) / m,
                sum(p[2] for p in r) / m,
            )
            c_prev = (
                sum(p[0] for p in stations[-2]) / m,
                sum(p[1] for p in stations[-2]) / m,
                sum(p[2] for p in stations[-2]) / m,
            )
            want = v3_sub(c, c_prev)
            test_n = v3_cross(v3_sub(r[1], r[0]), v3_sub(c, r[0]))
            flip_cap = v3_dot(test_n, want) < 0.0
            for j in range(m):
                jn = (j + 1) % m
                if flip_cap:
                    buf.add_flat_tri(c, r[jn], r[j], uv_scale=uv_scale)
                else:
                    buf.add_flat_tri(c, r[j], r[jn], uv_scale=uv_scale)

    def add_lathe(
        self,
        material: str,
        profile_ar: Sequence[Tuple[float, float]],
        origin: Vec3 = (0.0, 0.0, 0.0),
        axis: Vec3 = (0.0, 0.0, 1.0),
        segments: int = 32,
        cap_start: bool = False,
        cap_end: bool = False,
        smooth_ring: bool = True,
        uv_scale: float = 12.0,
        flip: bool = False,
    ) -> None:
        """
        Revolve (axial_coord, radius) profile around an axis passing through origin.
        Supports sharp step shoulders by splitting stations whenever consecutive points share axial or sharp corners.
        """
        u_ax, v_ax, w_ax = basis_from_axis(axis)
        tau = math.pi * 2.0
        cos_t = [math.cos(tau * i / segments) for i in range(segments)]
        sin_t = [math.sin(tau * i / segments) for i in range(segments)]

        def make_ring(a: float, r: float) -> List[Vec3]:
            cx = origin[0] + w_ax[0] * a
            cy = origin[1] + w_ax[1] * a
            cz = origin[2] + w_ax[2] * a
            rr = max(r, 1e-6)
            return [
                (
                    cx + (u_ax[0] * cos_t[i] + v_ax[0] * sin_t[i]) * rr,
                    cy + (u_ax[1] * cos_t[i] + v_ax[1] * sin_t[i]) * rr,
                    cz + (u_ax[2] * cos_t[i] + v_ax[2] * sin_t[i]) * rr,
                )
                for i in range(segments)
            ]

        buf = self.mat(material)
        # Emit band-by-band so sharp radial steps keep crisp normals while circumferential shading stays smooth!
        v_acc = 0.0
        for s in range(len(profile_ar) - 1):
            a0, r0 = profile_ar[s]
            a1, r1 = profile_ar[s + 1]
            da = a1 - a0
            dr = r1 - r0
            seg_len = math.hypot(da, dr)
            if seg_len < 1e-9:
                continue
            # Outward radial/axial normal slope in (radial, axial) plane:
            # As axial goes a0 -> a1 (positive da), outward normal has radial component +da and axial component -dr
            nr = da / seg_len
            na = -dr / seg_len
            if flip:
                nr, na = -nr, -na

            r0_pts = make_ring(a0, r0)
            r1_pts = make_ring(a1, r1)
            avg_r = max((r0 + r1) * 0.5, 0.002)
            circum = tau * avg_r

            if smooth_ring:
                row0: List[int] = []
                row1: List[int] = []
                for i in range(segments + 1):
                    ii = i % segments
                    rad_dir = (
                        u_ax[0] * cos_t[ii] + v_ax[0] * sin_t[ii],
                        u_ax[1] * cos_t[ii] + v_ax[1] * sin_t[ii],
                        u_ax[2] * cos_t[ii] + v_ax[2] * sin_t[ii],
                    )
                    n = v3_norm((
                        rad_dir[0] * nr + w_ax[0] * na,
                        rad_dir[1] * nr + w_ax[1] * na,
                        rad_dir[2] * nr + w_ax[2] * na,
                    ))
                    u_coord = (i / segments) * circum * uv_scale
                    row0.append(buf.add_vertex(r0_pts[ii], n, (u_coord, v_acc * uv_scale)))
                    row1.append(buf.add_vertex(r1_pts[ii], n, (u_coord, (v_acc + seg_len) * uv_scale)))

                # Verify triangle winding against outward normal n
                p00, p01, p10 = r0_pts[0], r0_pts[1], r1_pts[0]
                n0 = buf.normals[row0[0]]
                tri_n = v3_cross(v3_sub(p10, p00), v3_sub(p01, p00))
                invert_w = v3_dot(tri_n, n0) < 0.0

                for i in range(segments):
                    if invert_w:
                        buf.add_tri(row0[i], row0[i + 1], row1[i + 1])
                        buf.add_tri(row0[i], row1[i + 1], row1[i])
                    else:
                        buf.add_tri(row0[i], row1[i], row1[i + 1])
                        buf.add_tri(row0[i], row1[i + 1], row0[i + 1])
            else:
                for i in range(segments):
                    ii = (i + 1) % segments
                    p00, p01, p11, p10 = r0_pts[i], r0_pts[ii], r1_pts[ii], r1_pts[i]
                    mid_r = (
                        u_ax[0] * (cos_t[i] + cos_t[ii]) + v_ax[0] * (sin_t[i] + sin_t[ii]),
                        u_ax[1] * (cos_t[i] + cos_t[ii]) + v_ax[1] * (sin_t[i] + sin_t[ii]),
                        u_ax[2] * (cos_t[i] + cos_t[ii]) + v_ax[2] * (sin_t[i] + sin_t[ii]),
                    )
                    want = (mid_r[0] * nr + w_ax[0] * na, mid_r[1] * nr + w_ax[1] * na, mid_r[2] * nr + w_ax[2] * na)
                    tri_n = v3_cross(v3_sub(p10, p00), v3_sub(p01, p00))
                    if v3_dot(tri_n, want) < 0.0:
                        buf.add_flat_quad(p00, p01, p11, p10, uv_scale=uv_scale)
                    else:
                        buf.add_flat_quad(p00, p10, p11, p01, uv_scale=uv_scale)
            v_acc += seg_len

        if cap_start and profile_ar[0][1] > 1e-6:
            a0, r0 = profile_ar[0]
            ring = make_ring(a0, r0)
            c = v3_add(origin, v3_scale(w_ax, a0))
            want = v3_scale(w_ax, 1.0 if flip else -1.0)
            test_n = v3_cross(v3_sub(ring[1], ring[0]), v3_sub(c, ring[0]))
            rev = v3_dot(test_n, want) < 0.0
            for i in range(segments):
                ii = (i + 1) % segments
                if rev:
                    buf.add_flat_tri(c, ring[ii], ring[i], uv_scale=uv_scale)
                else:
                    buf.add_flat_tri(c, ring[i], ring[ii], uv_scale=uv_scale)

        if cap_end and profile_ar[-1][1] > 1e-6:
            a1, r1 = profile_ar[-1]
            ring = make_ring(a1, r1)
            c = v3_add(origin, v3_scale(w_ax, a1))
            want = v3_scale(w_ax, -1.0 if flip else 1.0)
            test_n = v3_cross(v3_sub(ring[1], ring[0]), v3_sub(c, ring[0]))
            rev = v3_dot(test_n, want) < 0.0
            for i in range(segments):
                ii = (i + 1) % segments
                if rev:
                    buf.add_flat_tri(c, ring[ii], ring[i], uv_scale=uv_scale)
                else:
                    buf.add_flat_tri(c, ring[i], ring[ii], uv_scale=uv_scale)

    def add_knurled_band(
        self,
        material: str,
        origin: Vec3,
        axis: Vec3,
        a0: float,
        a1: float,
        r_inner: float,
        r_outer: float,
        teeth: int = 24,
        bevel: float = 0.0005,
        cap_start: bool = True,
        cap_end: bool = True,
        uv_scale: float = 14.0,
    ) -> None:
        """Crisp machined toothed/knurled cylinder band with beveled ends."""
        u_ax, v_ax, w_ax = basis_from_axis(axis)
        n_pts = teeth * 4
        tau = math.pi * 2.0

        def make_ring(a: float, crest_scale: float) -> List[Vec3]:
            cx = origin[0] + w_ax[0] * a
            cy = origin[1] + w_ax[1] * a
            cz = origin[2] + w_ax[2] * a
            r_hi = r_inner + (r_outer - r_inner) * crest_scale
            pts: List[Vec3] = []
            for i in range(n_pts):
                ang = tau * i / n_pts
                r = r_hi if (i % 4 in (1, 2)) else r_inner
                ca, sa = math.cos(ang), math.sin(ang)
                pts.append((
                    cx + (u_ax[0] * ca + v_ax[0] * sa) * r,
                    cy + (u_ax[1] * ca + v_ax[1] * sa) * r,
                    cz + (u_ax[2] * ca + v_ax[2] * sa) * r,
                ))
            return pts

        b = min(bevel, abs(a1 - a0) * 0.25)
        sgn = 1.0 if a1 >= a0 else -1.0
        stations = [
            make_ring(a0, 0.25),
            make_ring(a0 + sgn * b, 1.0),
            make_ring(a1 - sgn * b, 1.0),
            make_ring(a1, 0.25),
        ]
        self.add_loft(
            material,
            stations,
            closed=True,
            cap_start=cap_start,
            cap_end=cap_end,
            smooth_ring=False,
            uv_scale=uv_scale,
        )

    def add_hex_bolt(
        self,
        material: str,
        dark_material: str,
        pos: Vec3,
        axis: Vec3,
        head_r: float = 0.0024,
        head_h: float = 0.0014,
        socket_r: float = 0.0013,
        socket_d: float = 0.0009,
    ) -> None:
        """Chamfered socket-head Allen screw with recessed hex pocket."""
        b = min(head_r * 0.22, head_h * 0.35)
        # Outer cylindrical chamfered head
        self.add_lathe(
            material,
            [
                (0.0, head_r),
                (head_h - b, head_r),
                (head_h, head_r - b),
                (head_h, socket_r),
            ],
            origin=pos,
            axis=axis,
            segments=16,
            cap_start=True,
            cap_end=False,
            smooth_ring=True,
            uv_scale=20.0,
        )
        # Hexagonal recessed socket walls & dark floor
        u_ax, v_ax, w_ax = basis_from_axis(axis)
        tau = math.pi * 2.0
        ring_top: List[Vec3] = []
        ring_bot: List[Vec3] = []
        for i in range(6):
            ang = tau * i / 6.0
            dx = (u_ax[0] * math.cos(ang) + v_ax[0] * math.sin(ang)) * socket_r
            dy = (u_ax[1] * math.cos(ang) + v_ax[1] * math.sin(ang)) * socket_r
            dz = (u_ax[2] * math.cos(ang) + v_ax[2] * math.sin(ang)) * socket_r
            ring_top.append((pos[0] + w_ax[0] * head_h + dx, pos[1] + w_ax[1] * head_h + dy, pos[2] + w_ax[2] * head_h + dz))
            ring_bot.append((pos[0] + w_ax[0] * (head_h - socket_d) + dx, pos[1] + w_ax[1] * (head_h - socket_d) + dy, pos[2] + w_ax[2] * (head_h - socket_d) + dz))
        buf = self.mat(dark_material)
        c_bot = v3_add(pos, v3_scale(w_ax, head_h - socket_d))
        for i in range(6):
            ii = (i + 1) % 6
            # Inner walls face inward toward center
            p00, p01, p11, p10 = ring_top[i], ring_top[ii], ring_bot[ii], ring_bot[i]
            mid = ((p00[0] + p01[0]) * 0.5, (p00[1] + p01[1]) * 0.5, (p00[2] + p01[2]) * 0.5)
            to_in = v3_sub(v3_add(pos, v3_scale(w_ax, head_h)), mid)
            if v3_dot(v3_cross(v3_sub(p10, p00), v3_sub(p01, p00)), to_in) < 0.0:
                buf.add_flat_quad(p00, p01, p11, p10, uv_scale=24.0)
            else:
                buf.add_flat_quad(p00, p10, p11, p01, uv_scale=24.0)
            # Floor faces +axis
            if v3_dot(v3_cross(v3_sub(ring_bot[ii], c_bot), v3_sub(ring_bot[i], c_bot)), w_ax) > 0.0:
                buf.add_flat_tri(c_bot, ring_bot[ii], ring_bot[i], uv_scale=24.0)
            else:
                buf.add_flat_tri(c_bot, ring_bot[i], ring_bot[ii], uv_scale=24.0)

    def add_swept_tube(
        self,
        material: str,
        points: Sequence[Vec3],
        rx: float,
        ry: Optional[float] = None,
        radial_segments: int = 10,
        uv_u_per_meter: float = 36.0,
        uv_v_repeats: float = 1.0,
        cap_start: bool = True,
        cap_end: bool = True,
        up_hint: Optional[Callable[[int, Vec3, Vec3], Vec3]] = None,
    ) -> None:
        """Sweep an elliptical/circular tube along a 3D curve using a parallel-transport frame."""
        n_pts = len(points)
        if n_pts < 2:
            return
        if ry is None:
            ry = rx
        buf = self.mat(material)

        # Compute tangents
        tangents: List[Vec3] = []
        for i in range(n_pts):
            if i == 0:
                t = v3_norm(v3_sub(points[1], points[0]))
            elif i == n_pts - 1:
                t = v3_norm(v3_sub(points[-1], points[-2]))
            else:
                t = v3_norm(v3_sub(points[i + 1], points[i - 1]))
            tangents.append(t)

        # Parallel-transport frames (N, B)
        normals: List[Vec3] = []
        binormals: List[Vec3] = []
        if up_hint is not None:
            for i in range(n_pts):
                t = tangents[i]
                h = up_hint(i, points[i], t)
                b = v3_norm(v3_cross(t, h))
                n = v3_norm(v3_cross(b, t))
                normals.append(n)
                binormals.append(b)
        else:
            u0, v0, _ = basis_from_axis(tangents[0])
            normals.append(u0)
            binormals.append(v0)
            for i in range(1, n_pts):
                t_prev = tangents[i - 1]
                t_curr = tangents[i]
                n_prev = normals[-1]
                # Project n_prev perpendicular to t_curr
                dot = v3_dot(n_prev, t_curr)
                n_curr = v3_norm(v3_sub(n_prev, v3_scale(t_curr, dot)), n_prev)
                b_curr = v3_norm(v3_cross(t_curr, n_curr))
                normals.append(n_curr)
                binormals.append(b_curr)

        tau = math.pi * 2.0
        cos_a = [math.cos(tau * j / radial_segments) for j in range(radial_segments + 1)]
        sin_a = [math.sin(tau * j / radial_segments) for j in range(radial_segments + 1)]

        arc_len = 0.0
        rows: List[List[int]] = []
        for i in range(n_pts):
            if i > 0:
                arc_len += v3_len(v3_sub(points[i], points[i - 1]))
            p = points[i]
            n_ax = normals[i]
            b_ax = binormals[i]
            u_coord = arc_len * uv_u_per_meter
            row: List[int] = []
            for j in range(radial_segments + 1):
                ca, sa = cos_a[j], sin_a[j]
                offset = (
                    n_ax[0] * (rx * ca) + b_ax[0] * (ry * sa),
                    n_ax[1] * (rx * ca) + b_ax[1] * (ry * sa),
                    n_ax[2] * (rx * ca) + b_ax[2] * (ry * sa),
                )
                nrm = v3_norm((
                    n_ax[0] * (ca / rx) + b_ax[0] * (sa / ry),
                    n_ax[1] * (ca / rx) + b_ax[1] * (sa / ry),
                    n_ax[2] * (ca / rx) + b_ax[2] * (sa / ry),
                ))
                v_coord = (j / radial_segments) * uv_v_repeats
                row.append(buf.add_vertex(v3_add(p, offset), nrm, (u_coord, v_coord)))
            rows.append(row)

        # Verify winding from first quad
        p00 = buf.positions[rows[0][0]]
        p01 = buf.positions[rows[0][1]]
        p10 = buf.positions[rows[1][0]]
        n0 = buf.normals[rows[0][0]]
        invert_w = v3_dot(v3_cross(v3_sub(p10, p00), v3_sub(p01, p00)), n0) < 0.0

        for i in range(n_pts - 1):
            r0 = rows[i]
            r1 = rows[i + 1]
            for j in range(radial_segments):
                if invert_w:
                    buf.add_tri(r0[j], r0[j + 1], r1[j + 1])
                    buf.add_tri(r0[j], r1[j + 1], r1[j])
                else:
                    buf.add_tri(r0[j], r1[j], r1[j + 1])
                    buf.add_tri(r0[j], r1[j + 1], r0[j + 1])

        if cap_start:
            c = points[0]
            want = v3_scale(tangents[0], -1.0)
            r = [buf.positions[idx] for idx in rows[0][:radial_segments]]
            rev = v3_dot(v3_cross(v3_sub(r[1], r[0]), v3_sub(c, r[0])), want) < 0.0
            for j in range(radial_segments):
                jn = (j + 1) % radial_segments
                if rev:
                    buf.add_flat_tri(c, r[jn], r[j], uv_scale=20.0)
                else:
                    buf.add_flat_tri(c, r[j], r[jn], uv_scale=20.0)

        if cap_end:
            c = points[-1]
            want = tangents[-1]
            r = [buf.positions[idx] for idx in rows[-1][:radial_segments]]
            rev = v3_dot(v3_cross(v3_sub(r[1], r[0]), v3_sub(c, r[0])), want) < 0.0
            for j in range(radial_segments):
                jn = (j + 1) % radial_segments
                if rev:
                    buf.add_flat_tri(c, r[jn], r[j], uv_scale=20.0)
                else:
                    buf.add_flat_tri(c, r[j], r[jn], uv_scale=20.0)


# ---------------------------------------------------------------------------
# glTF 2.0 (.glb) Writer & Self-Validator
# ---------------------------------------------------------------------------

class MaterialSpec:
    def __init__(
        self,
        name: str,
        base_color_factor: Vec4 = (1.0, 1.0, 1.0, 1.0),
        metallic_factor: float = 1.0,
        roughness_factor: float = 1.0,
        base_color_png: Optional[bytes] = None,
        orm_png: Optional[bytes] = None,
        normal_png: Optional[bytes] = None,
        normal_scale: float = 1.0,
        emissive_factor: Optional[Vec3] = None,
        emissive_strength: float = 1.0,
        double_sided: bool = False,
    ) -> None:
        self.name = name
        self.base_color_factor = base_color_factor
        self.metallic_factor = metallic_factor
        self.roughness_factor = roughness_factor
        self.base_color_png = base_color_png
        self.orm_png = orm_png
        self.normal_png = normal_png
        self.normal_scale = normal_scale
        self.emissive_factor = emissive_factor
        self.emissive_strength = emissive_strength
        self.double_sided = double_sided


def write_glb(
    out_path: Path,
    root_name: str,
    nodes: Sequence[MeshNodeBuilder],
    materials: Dict[str, MaterialSpec],
) -> Dict[str, object]:
    """Serialize MeshNodeBuilders + Materials into a spec-compliant glTF 2.0 .glb binary."""
    out_path.parent.mkdir(parents=True, exist_ok=True)

    bin_chunks = bytearray()
    buffer_views: List[Dict[str, object]] = []
    accessors: List[Dict[str, object]] = []
    images: List[Dict[str, object]] = []
    textures: List[Dict[str, object]] = []
    gltf_materials: List[Dict[str, object]] = []
    gltf_meshes: List[Dict[str, object]] = []
    gltf_nodes: List[Dict[str, object]] = []
    extensions_used: List[str] = []

    def append_bin(data: bytes, target: Optional[int] = None) -> int:
        # 4-byte align offset
        pad = (4 - (len(bin_chunks) % 4)) % 4
        if pad:
            bin_chunks.extend(b"\x00" * pad)
        offset = len(bin_chunks)
        bin_chunks.extend(data)
        bv: Dict[str, object] = {
            "buffer": 0,
            "byteOffset": offset,
            "byteLength": len(data),
        }
        if target is not None:
            bv["target"] = target
        bv_idx = len(buffer_views)
        buffer_views.append(bv)
        return bv_idx

    def add_png_texture(png_bytes: bytes, label: str) -> int:
        bv_idx = append_bin(png_bytes, target=None)
        img_idx = len(images)
        images.append({
            "name": label,
            "bufferView": bv_idx,
            "mimeType": "image/png",
        })
        tex_idx = len(textures)
        textures.append({
            "sampler": 0,
            "source": img_idx,
        })
        return tex_idx

    # Register materials in deterministic order
    mat_index_map: Dict[str, int] = {}
    uses_emissive_strength = False
    for mat_name, spec in materials.items():
        pbr: Dict[str, object] = {
            "baseColorFactor": list(spec.base_color_factor),
            "metallicFactor": spec.metallic_factor,
            "roughnessFactor": spec.roughness_factor,
        }
        mat_dict: Dict[str, object] = {
            "name": spec.name,
            "pbrMetallicRoughness": pbr,
        }
        if spec.base_color_png is not None:
            pbr["baseColorTexture"] = {"index": add_png_texture(spec.base_color_png, f"{spec.name}_albedo")}
        if spec.orm_png is not None:
            orm_tex = add_png_texture(spec.orm_png, f"{spec.name}_orm")
            pbr["metallicRoughnessTexture"] = {"index": orm_tex}
            mat_dict["occlusionTexture"] = {"index": orm_tex, "strength": 1.0}
        if spec.normal_png is not None:
            mat_dict["normalTexture"] = {
                "index": add_png_texture(spec.normal_png, f"{spec.name}_normal"),
                "scale": spec.normal_scale,
            }
        if spec.emissive_factor is not None:
            mat_dict["emissiveFactor"] = list(spec.emissive_factor)
            if spec.emissive_strength != 1.0:
                mat_dict["extensions"] = {
                    "KHR_materials_emissive_strength": {
                        "emissiveStrength": spec.emissive_strength,
                    }
                }
                uses_emissive_strength = True
        if spec.double_sided:
            mat_dict["doubleSided"] = True
        mat_index_map[mat_name] = len(gltf_materials)
        gltf_materials.append(mat_dict)

    if uses_emissive_strength:
        extensions_used.append("KHR_materials_emissive_strength")

    # Root node = index 0, children = mesh nodes
    child_indices: List[int] = []
    gltf_nodes.append({"name": root_name, "children": child_indices})

    total_tris = 0
    total_verts = 0
    global_min = [float("inf"), float("inf"), float("inf")]
    global_max = [float("-inf"), float("-inf"), float("-inf")]

    for node in nodes:
        prim_defs: List[Dict[str, object]] = []
        for mat_name, prim in node.primitives.items():
            if not prim.indices or not prim.positions:
                continue
            v_count = len(prim.positions)
            i_count = len(prim.indices)
            total_verts += v_count
            total_tris += i_count // 3

            # Compute bounds & pack float buffers
            p_min = [float("inf"), float("inf"), float("inf")]
            p_max = [float("-inf"), float("-inf"), float("-inf")]
            pos_arr = array.array("f")
            for p in prim.positions:
                for k in range(3):
                    if p[k] < p_min[k]:
                        p_min[k] = p[k]
                    if p[k] > p_max[k]:
                        p_max[k] = p[k]
                    if p[k] < global_min[k]:
                        global_min[k] = p[k]
                    if p[k] > global_max[k]:
                        global_max[k] = p[k]
                pos_arr.extend(p)

            nrm_arr = array.array("f")
            for n in prim.normals:
                nrm_arr.extend(n)

            uv_arr = array.array("f")
            for uv in prim.uvs:
                uv_arr.extend(uv)

            tangents = prim.compute_tangents()
            tan_arr = array.array("f")
            for tg in tangents:
                tan_arr.extend(tg)

            # Index buffer: UNSIGNED_SHORT when <= 65535 else UNSIGNED_INT
            if v_count <= 65535:
                idx_arr = array.array("H", prim.indices)
                idx_comp_type = 5123  # UNSIGNED_SHORT
            else:
                idx_arr = array.array("I", prim.indices)
                idx_comp_type = 5125  # UNSIGNED_INT

            pos_bv = append_bin(pos_arr.tobytes(), target=34962)
            nrm_bv = append_bin(nrm_arr.tobytes(), target=34962)
            tan_bv = append_bin(tan_arr.tobytes(), target=34962)
            uv_bv = append_bin(uv_arr.tobytes(), target=34962)
            idx_bv = append_bin(idx_arr.tobytes(), target=34963)

            pos_acc = len(accessors)
            accessors.append({
                "bufferView": pos_bv,
                "componentType": 5126,
                "count": v_count,
                "type": "VEC3",
                "min": p_min,
                "max": p_max,
            })
            nrm_acc = len(accessors)
            accessors.append({
                "bufferView": nrm_bv,
                "componentType": 5126,
                "count": v_count,
                "type": "VEC3",
            })
            tan_acc = len(accessors)
            accessors.append({
                "bufferView": tan_bv,
                "componentType": 5126,
                "count": v_count,
                "type": "VEC4",
            })
            uv_acc = len(accessors)
            accessors.append({
                "bufferView": uv_bv,
                "componentType": 5126,
                "count": v_count,
                "type": "VEC2",
            })
            idx_acc = len(accessors)
            accessors.append({
                "bufferView": idx_bv,
                "componentType": idx_comp_type,
                "count": i_count,
                "type": "SCALAR",
            })

            prim_defs.append({
                "attributes": {
                    "POSITION": pos_acc,
                    "NORMAL": nrm_acc,
                    "TANGENT": tan_acc,
                    "TEXCOORD_0": uv_acc,
                },
                "indices": idx_acc,
                "material": mat_index_map[mat_name],
                "mode": 4,
            })

        if not prim_defs:
            continue
        mesh_idx = len(gltf_meshes)
        gltf_meshes.append({"name": node.name, "primitives": prim_defs})
        node_idx = len(gltf_nodes)
        gltf_nodes.append({"name": node.name, "mesh": mesh_idx})
        child_indices.append(node_idx)

    # Pad BIN chunk to 4 bytes
    bin_pad = (4 - (len(bin_chunks) % 4)) % 4
    if bin_pad:
        bin_chunks.extend(b"\x00" * bin_pad)

    gltf: Dict[str, object] = {
        "asset": {
            "version": "2.0",
            "generator": "JAKProceduralAttachmentBuilder (Godot 4.7.2)",
        },
        "scene": 0,
        "scenes": [{"name": root_name, "nodes": [0]}],
        "nodes": gltf_nodes,
        "meshes": gltf_meshes,
        "materials": gltf_materials,
        "accessors": accessors,
        "bufferViews": buffer_views,
        "buffers": [{"byteLength": len(bin_chunks)}],
    }
    if images:
        gltf["images"] = images
        gltf["textures"] = textures
        gltf["samplers"] = [{
            "magFilter": 9729,  # LINEAR
            "minFilter": 9987,  # LINEAR_MIPMAP_LINEAR
            "wrapS": 10497,     # REPEAT
            "wrapT": 10497,     # REPEAT
        }]
    if extensions_used:
        gltf["extensionsUsed"] = extensions_used

    json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    json_pad = (4 - (len(json_bytes) % 4)) % 4
    if json_pad:
        json_bytes += b" " * json_pad

    total_length = 12 + 8 + len(json_bytes) + 8 + len(bin_chunks)
    header = struct.pack("<4sII", b"glTF", 2, total_length)
    chunk0 = struct.pack("<I4s", len(json_bytes), b"JSON") + json_bytes
    chunk1 = struct.pack("<I4s", len(bin_chunks), b"BIN\x00") + bytes(bin_chunks)

    out_path.write_bytes(header + chunk0 + chunk1)

    return {
        "path": str(out_path),
        "bytes": total_length,
        "triangles": total_tris,
        "vertices": total_verts,
        "bbox_min": tuple(round(v, 5) for v in global_min),
        "bbox_max": tuple(round(v, 5) for v in global_max),
        "size": tuple(round(global_max[k] - global_min[k], 5) for k in range(3)),
    }


def validate_glb(path: Path) -> None:
    """Strictly verify glTF 2.0 binary integrity, alignment, finite vertex attributes, and bounds."""
    data = path.read_bytes()
    assert len(data) >= 20, f"{path}: file too small"
    magic, version, declared_len = struct.unpack_from("<4sII", data, 0)
    assert magic == b"glTF", f"{path}: bad magic {magic!r}"
    assert version == 2, f"{path}: bad version {version}"
    assert declared_len == len(data), f"{path}: length mismatch {declared_len} != {len(data)}"

    j_len, j_type = struct.unpack_from("<I4s", data, 12)
    assert j_type == b"JSON" and j_len % 4 == 0
    gltf = json.loads(data[20 : 20 + j_len].decode("utf-8"))

    b_off = 20 + j_len
    b_len, b_type = struct.unpack_from("<I4s", data, b_off)
    assert b_type == b"BIN\x00" and b_len % 4 == 0
    bin_data = memoryview(data[b_off + 8 : b_off + 8 + b_len])
    assert gltf["buffers"][0]["byteLength"] == b_len

    bvs = gltf["bufferViews"]
    for i, bv in enumerate(bvs):
        assert bv["byteOffset"] % 4 == 0, f"{path}: bufferView[{i}] unaligned"
        assert bv["byteOffset"] + bv["byteLength"] <= b_len

    accs = gltf["accessors"]
    type_comps = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}
    for mesh in gltf["meshes"]:
        for prim in mesh["primitives"]:
            attrs = prim["attributes"]
            v_count = accs[attrs["POSITION"]]["count"]
            for attr_name, acc_idx in attrs.items():
                acc = accs[acc_idx]
                assert acc["count"] == v_count
                bv = bvs[acc["bufferView"]]
                comps = type_comps[acc["type"]]
                floats = struct.unpack_from(f"<{v_count * comps}f", bin_data, bv["byteOffset"])
                for f in floats:
                    assert math.isfinite(f), f"{path}: non-finite {attr_name}"
                if attr_name == "POSITION":
                    mn, mx = acc["min"], acc["max"]
                    for k in range(3):
                        vals = floats[k::3]
                        assert abs(min(vals) - mn[k]) < 1e-5
                        assert abs(max(vals) - mx[k]) < 1e-5
                elif attr_name == "NORMAL":
                    for i in range(0, len(floats), 3):
                        l = math.sqrt(floats[i] ** 2 + floats[i + 1] ** 2 + floats[i + 2] ** 2)
                        assert abs(l - 1.0) < 1e-3, f"{path}: non-unit normal {l}"
                elif attr_name == "TANGENT":
                    for i in range(0, len(floats), 4):
                        l = math.sqrt(floats[i] ** 2 + floats[i + 1] ** 2 + floats[i + 2] ** 2)
                        assert abs(l - 1.0) < 1e-3, f"{path}: non-unit tangent {l}"
                        assert floats[i + 3] in (-1.0, 1.0)

            idx_acc = accs[prim["indices"]]
            bv = bvs[idx_acc["bufferView"]]
            fmt = "H" if idx_acc["componentType"] == 5123 else "I"
            idxs = struct.unpack_from(f"<{idx_acc['count']}{fmt}", bin_data, bv["byteOffset"])
            assert len(idxs) % 3 == 0
            assert max(idxs) < v_count

    # Verify embedded PNG signatures
    for img in gltf.get("images", []):
        bv = bvs[img["bufferView"]]
        hdr = bytes(bin_data[bv["byteOffset"] : bv["byteOffset"] + 8])
        assert hdr == b"\x89PNG\r\n\x1a\n", f"{path}: invalid embedded PNG {img['name']}"


# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# 1. JAK Glassless Optic (MW3 Aftermarket Part — Canted White 3D-Printed Wings
#    + Internal Obtuse Black Emitter Prongs + Woven Carbon-Fiber Rear Deck)
# ---------------------------------------------------------------------------

def build_jak_glassless_optic() -> Dict[str, object]:
    """
    Origin (0, 0, 0): bottom center flush on MIL-STD-1913 Picatinny top rail.
    SightAimPoint / LensMesh: (0.0, 0.030, -0.002).
    Rearmost +Z <= +0.0315 m (safely < 0.036 m limit).
    STRICTLY OPEN TOP: inward-canted (~11 deg) boot/L-shaped matte off-white 3D-printed
    twin wings, internal matte-black obtuse-angled emitter prongs pointing directly at the
    blue reticle dot, twin 45 deg mini projector tubes, and woven carbon-fiber rear deck.
    """
    white_alb, white_orm, white_nrm = make_3dprint_white_textures(
        base_rgb=(0.86, 0.875, 0.89),
        size=256,
        layers=88.0,
        normal_strength=3.0,
    )
    cf_alb, cf_orm, cf_nrm = make_carbon_fiber_weave_textures(
        size=256,
        cells=16.0,
        normal_strength=2.8,
    )
    black_alb, black_orm, black_nrm = make_3dprint_black_sintered_textures(
        base_rgb=(0.085, 0.090, 0.102),
        size=256,
        layers=72.0,
        normal_strength=3.2,
    )
    steel_alb, steel_orm, steel_nrm = make_beadblast_gunmetal_textures(
        base_rgb=(0.24, 0.26, 0.29),
        metallic=0.88,
        roughness=0.30,
        size=256,
        seed=149,
        normal_strength=1.0,
    )

    materials = {
        "print_white": MaterialSpec(
            "JAK_3DPrintWhite",
            base_color_png=white_alb,
            orm_png=white_orm,
            normal_png=white_nrm,
            normal_scale=0.95,
        ),
        "carbon_fiber": MaterialSpec(
            "JAK_CarbonFiberDeck",
            base_color_png=cf_alb,
            orm_png=cf_orm,
            normal_png=cf_nrm,
            normal_scale=0.90,
        ),
        "print_black": MaterialSpec(
            "JAK_BlackEmitterMetal",
            base_color_png=black_alb,
            orm_png=black_orm,
            normal_png=black_nrm,
            normal_scale=0.75,
        ),
        "steel": MaterialSpec(
            "JAK_DarkSteelHardware",
            base_color_png=steel_alb,
            orm_png=steel_orm,
            normal_png=steel_nrm,
            normal_scale=0.65,
        ),
        "soot": MaterialSpec(
            "JAK_OpticalRecess",
            base_color_factor=(0.025, 0.028, 0.035, 1.0),
            metallic_factor=0.1,
            roughness_factor=0.90,
        ),
        "cyan_emitter": MaterialSpec(
            "JAK_CyanEmitter",
            base_color_factor=(0.08, 0.52, 0.88, 1.0),
            metallic_factor=0.12,
            roughness_factor=0.15,
            emissive_factor=(0.14, 0.76, 1.0),
            emissive_strength=2.6,
        ),
    }

    nodes: List[MeshNodeBuilder] = []

    # --- Node 1: Matte Off-White / Cool-Grey 3D-Printed Picatinny Clamp Skirt ---
    clamp = MeshNodeBuilder("PicatinnyClampSkirt")

    def clamp_ring(z_val: float, shrink: float = 0.0) -> List[Vec3]:
        s = shrink
        return [
            (0.0114 - s, 0.000 + s * 0.25, z_val),
            (-0.0114 + s, 0.000 + s * 0.25, z_val),
            (-0.0138 + s, 0.0028, z_val),
            (-0.0144 + s, 0.0080, z_val),
            (-0.0130 + s, 0.0095, z_val),
            (0.0130 - s, 0.0095, z_val),
            (0.0144 - s, 0.0080, z_val),
            (0.0138 - s, 0.0028, z_val),
        ]

    clamp.add_loft(
        "print_white",
        [
            clamp_ring(-0.0320, 0.0012),
            clamp_ring(-0.0302, 0.0),
            clamp_ring(0.0282, 0.0),
            clamp_ring(0.0300, 0.0012),
        ],
        closed=True,
        cap_start=True,
        cap_end=True,
    )
    clamp.add_chamfered_box("print_white", (-0.0150, 0.0049, -0.004), (0.0024, 0.0062, 0.026), bevel=0.0005)
    clamp.add_chamfered_box("steel", (-0.0162, 0.0049, -0.004), (0.0012, 0.0054, 0.0042), bevel=0.0003)
    clamp.add_hex_bolt("steel", "soot", (-0.0160, 0.0049, -0.013), (-1.0, 0.0, 0.0), head_r=0.0020, head_h=0.0012, socket_r=0.0010, socket_d=0.0008)
    clamp.add_hex_bolt("steel", "soot", (-0.0160, 0.0049, 0.005), (-1.0, 0.0, 0.0), head_r=0.0020, head_h=0.0012, socket_r=0.0010, socket_d=0.0008)
    for bz in (-0.013, 0.005):
        clamp.add_lathe("steel", [(0.0, 0.0021), (0.0009, 0.0021), (0.0012, 0.0016)], origin=(0.0140, 0.0049, bz), axis=(1.0, 0.0, 0.0), segments=6, cap_end=True, smooth_ring=False)
    clamp.add_chamfered_box("print_white", (0.0, 0.0108, -0.014), (0.0320, 0.0040, 0.036), bevel=0.0008)
    nodes.append(clamp)

    # --- Nodes 2 & 3: Inward-Canted (~11 deg) White 3D-Printed Twin Wings ---
    # Inner face tapers smoothly inward from |x_in|=0.0158 at y=0.010 to |x_in|=0.0110 at y=0.0445
    # (exact boot/L-shape in side profile + subtle flared lower shoulder matching Photo 1!)
    def wing_inner_x(y: float) -> float:
        t = clamp01((y - 0.0095) / (0.0445 - 0.0095))
        # Flared slight curve at the bottom shoulder, then clean ~11 deg inward cant
        flare = 0.0014 * math.exp(-t * 6.5)
        return 0.0156 - t * 0.0046 + flare

    def build_twin_wing(side: float, node_name: str) -> MeshNodeBuilder:
        wing = MeshNodeBuilder(node_name)
        ch = 0.00065
        thickness = 0.0034

        prof_zy: List[Tuple[float, float]] = [
            (-0.0312, 0.0095),
            (-0.0312, 0.0398),
            (-0.0300, 0.0432),
            (-0.0274, 0.0445),
            (-0.0226, 0.0442),
            (-0.0202, 0.0420),
            (-0.0184, 0.0365),
            (-0.0156, 0.0312),
            (-0.0112, 0.0268),
            (-0.0052, 0.0244),
            (0.0018, 0.0235),
            (0.0096, 0.0232),
            (0.0122, 0.0215),
            (0.0122, 0.0122),
            (0.0098, 0.0095),
        ]

        cx_zy = sum(p[0] for p in prof_zy) / len(prof_zy)
        cy_zy = sum(p[1] for p in prof_zy) / len(prof_zy)

        def make_canted_ring(offset_x: float, inset: float) -> List[Vec3]:
            pts: List[Vec3] = []
            for pz, py in prof_zy:
                if inset > 0.0:
                    dz = pz - cx_zy
                    dy = py - cy_zy
                    l = math.hypot(dz, dy)
                    s = max(0.2, (l - inset) / l) if l > 1e-8 else 1.0
                    yy = cy_zy + dy * s
                    zz = cx_zy + dz * s
                else:
                    yy = py
                    zz = pz
                xx = side * (wing_inner_x(yy) + offset_x)
                pts.append((xx, yy, zz))
            if side < 0.0:
                return list(reversed(pts))
            return pts

        stations = [
            make_canted_ring(0.0, ch),
            make_canted_ring(ch, 0.0),
            make_canted_ring(thickness - ch, 0.0),
            make_canted_ring(thickness, ch),
        ]
        wing.add_loft("print_white", stations, closed=True, cap_start=True, cap_end=True, uv_scale=18.0)

        # Two recessed dark metallic hex/Torx fasteners on the canted outer face
        cant_ang = side * math.radians(8.5)
        n_out = v3_norm((side * math.cos(math.radians(8.5)), math.sin(math.radians(8.5)), 0.0))
        for sz, sy in ((-0.0220, 0.0175), (-0.0020, 0.0175)):
            sx = side * (wing_inner_x(sy) + thickness - 0.0004)
            wing.add_hex_bolt(
                "steel",
                "soot",
                (sx, sy, sz),
                n_out,
                head_r=0.0020,
                head_h=0.0009,
                socket_r=0.0011,
                socket_d=0.0007,
            )
        return wing

    nodes.append(build_twin_wing(-1.0, "LeftTwinWing"))
    nodes.append(build_twin_wing(1.0, "RightTwinWing"))

    # --- Node 4: Internal Obtuse-Angled Black Emitter Prongs + 45° Mini Projector Tubes ---
    # Directly visible in Photo 1: sleek black brackets rising closely inside the canted wings
    # and bending inward at an obtuse angle (~110 deg) with tapered tips pointing toward (0, 0.030, -0.002)!
    prongs = MeshNodeBuilder("InternalEmitterProngs")
    for side in (-1.0, 1.0):
        # Parallel-canted vertical spine + obtuse inward-bent tip arm (z centered around -0.011)
        # Note: leave wide open central gap |x| < 0.0062 around reticle dot (0, 0.030, -0.002)
        prong_pts: List[Vec3] = [
            (side * 0.0132, 0.0132, -0.0085),
            (side * 0.0119, 0.0185, -0.0095),
            (side * 0.0108, 0.0245, -0.0102),
            (side * 0.0102, 0.0282, -0.0105),
            (side * 0.0092, 0.0298, -0.0105),  # Obtuse elbow bend (~110 deg inward)
            (side * 0.0074, 0.0303, -0.0102),
            (side * 0.0062, 0.0305, -0.0098),  # Tapered emitter tip pointing directly at blue dot
        ]
        # Swept rectangular-chamfered blade (flat front/back profile, sleek thickness)
        prongs.add_swept_tube(
            "print_black",
            prong_pts,
            rx=0.00085,
            ry=0.00145,
            radial_segments=8,
            uv_u_per_meter=40.0,
            cap_start=True,
            cap_end=True,
        )
        # Subtle cyan optical micro-dot glint right on the tip face pointing inward
        prongs.add_chamfered_box(
            "cyan_emitter",
            (side * 0.0060, 0.0305, -0.0098),
            (0.0005, 0.0008, 0.0008),
            bevel=0.0001,
        )
        # Twin 45° inward-canted dark-steel mini projector tubes at bottom-inner corners (Photo 1!)
        tube_origin = (side * 0.0102, 0.0148, -0.0045)
        tube_axis = v3_norm((-side * 0.72, 0.69, -0.10))
        prongs.add_lathe(
            "steel",
            [
                (0.0, 0.0020),
                (0.0046, 0.0020),
                (0.0052, 0.0017),
                (0.0052, 0.0012),
                (0.0022, 0.0012),
            ],
            origin=tube_origin,
            axis=tube_axis,
            segments=16,
            cap_start=False,
            cap_end=False,
        )
        prongs.add_lathe(
            "soot",
            [(0.0022, 0.0012), (0.0012, 0.0001)],
            origin=tube_origin,
            axis=tube_axis,
            segments=12,
        )
    nodes.append(prongs)

    # --- Node 5: Woven Carbon-Fiber Rear Emitter Deck (z: -0.020 .. +0.031, y <= 0.0215) ---
    emitter = MeshNodeBuilder("RearEmitterBlock")

    def deck_ring(z_val: float, half_w: float, y_bot: float, y_top: float, cham: float) -> List[Vec3]:
        return [
            (half_w - cham, y_bot, z_val),
            (-half_w + cham, y_bot, z_val),
            (-half_w, y_bot + cham, z_val),
            (-half_w, y_top - cham, z_val),
            (-half_w + cham * 1.1, y_top, z_val),
            (half_w - cham * 1.1, y_top, z_val),
            (half_w, y_top - cham, z_val),
            (half_w, y_bot + cham, z_val),
        ]

    emitter.add_loft(
        "carbon_fiber",
        [
            deck_ring(-0.0205, 0.0138, 0.0092, 0.0156, 0.0010),
            deck_ring(-0.0100, 0.0144, 0.0092, 0.0168, 0.0012),
            deck_ring(0.0105, 0.0148, 0.0092, 0.0192, 0.0014),
            deck_ring(0.0245, 0.0142, 0.0092, 0.0206, 0.0016),
            deck_ring(0.0298, 0.0120, 0.0095, 0.0192, 0.0016),
            deck_ring(0.0310, 0.0096, 0.0108, 0.0172, 0.0012),
        ],
        closed=True,
        cap_start=True,
        cap_end=True,
        uv_scale=28.0,
    )
    # Sculpted rounded twin rear contour lobes on the carbon-fiber housing (Photo 1!)
    for sx in (-0.0076, 0.0076):
        emitter.add_chamfered_box("carbon_fiber", (sx, 0.0162, 0.0278), (0.0072, 0.0076, 0.0056), bevel=0.0020, uv_scale=28.0)

    # Recessed central optical emitter well pointing toward (0, 0.030, -0.002)
    proj_axis = v3_norm((0.0, 0.030 - 0.017, -0.002 - 0.004))
    proj_origin = (0.0, 0.0168, 0.0055)
    emitter.add_lathe(
        "soot",
        [
            (0.0, 0.0046),
            (0.0038, 0.0046),
            (0.0046, 0.0038),
            (0.0046, 0.0028),
            (0.0018, 0.0028),
        ],
        origin=proj_origin,
        axis=proj_axis,
        segments=24,
        cap_start=False,
        cap_end=False,
        smooth_ring=True,
    )
    emitter.add_lathe(
        "cyan_emitter",
        [
            (0.0020, 0.0025),
            (0.0024, 0.0020),
            (0.0026, 0.0001),
        ],
        origin=proj_origin,
        axis=proj_axis,
        segments=20,
        cap_start=False,
        cap_end=False,
        smooth_ring=True,
    )
    nodes.append(emitter)

    # --- Node 6: Rear Central Slotted Adjustment Screw & Side Controls ---
    knurled = MeshNodeBuilder("RearKnurledModule")
    # Prominent low-profile central battery/elevation cap between the rounded carbon lobes (Photo 1!)
    knurled.add_knurled_band(
        "print_black",
        origin=(0.0, 0.0180, 0.0195),
        axis=(0.0, 1.0, 0.0),
        a0=0.0,
        a1=0.0038,
        r_inner=0.0052,
        r_outer=0.0058,
        teeth=24,
        bevel=0.0004,
    )
    knurled.add_lathe(
        "steel",
        [(0.0036, 0.0045), (0.0042, 0.0042), (0.0043, 0.0034)],
        origin=(0.0, 0.0180, 0.0195),
        axis=(0.0, 1.0, 0.0),
        segments=24,
        cap_end=True,
    )
    knurled.add_box("soot", (0.0, 0.0222, 0.0195), (0.0058, 0.0005, 0.0009))
    # Rear recessed coin-slot cap visible straight-on from ADS
    knurled.add_lathe(
        "print_black",
        [(0.0, 0.0034), (0.0014, 0.0034), (0.0016, 0.0028)],
        origin=(0.0, 0.0156, 0.0298),
        axis=(0.0, 0.0, 1.0),
        segments=18,
        cap_end=True,
    )
    knurled.add_box("soot", (0.0, 0.0156, 0.0313), (0.0044, 0.0008, 0.0005))
    # Left-side brightness button bezel
    knurled.add_chamfered_box("print_black", (-0.0148, 0.0145, 0.0195), (0.0018, 0.0046, 0.0095), bevel=0.0004)
    knurled.add_chamfered_box("steel", (-0.0156, 0.0145, 0.0195), (0.0009, 0.0026, 0.0052), bevel=0.0003)
    # Right-side windage dial boss
    knurled.add_knurled_band(
        "steel",
        origin=(0.0142, 0.0145, 0.0195),
        axis=(1.0, 0.0, 0.0),
        a0=0.0,
        a1=0.0026,
        r_inner=0.0030,
        r_outer=0.0036,
        teeth=18,
        bevel=0.0004,
    )
    nodes.append(knurled)

    out_path = ROOT_DIR / "Attachments" / "jak_glassless_optic" / "jak_glassless_optic.glb"
    stats = write_glb(out_path, "JAKGlasslessOptic", nodes, materials)
    validate_glb(out_path)
    return stats


# ---------------------------------------------------------------------------
# 2. Paracord Grip (MW3 Season 5 — Skeletal Angled Foregrip with
#    Vertical Serrated Front Handstop + 10 Tan Upper / 12 Black Lower Strands)
# ---------------------------------------------------------------------------

def build_paracord_grip() -> Dict[str, object]:
    """
    Origin (0, 0, 0): top center flush against bottom underbarrel rail (y = 0.000).
    Matches MW3 HD references (Photos 2, 3, 4):
      - Flat top Picatinny clamp bar (z: -0.052 .. +0.050, y: 0.000 .. -0.011)
      - Prominent VERTICAL serrated front barricade/index handstop (z: -0.050 .. -0.036, y: -0.011 .. -0.042)
      - Diagonal main grip strut (~38 deg downward-rearward) wrapped in DUAL-TONE 550 paracord:
          * 12 tightly wound BLACK 550 paracord coils wrapping the lower/underneath core
          * 10 distinct TAN/COYOTE 550 paracord strands laced along the upper/front ridge
      - Curved rear handstop / pinky hook (down to y=-0.052, z=+0.028)
      - Genuine OPEN triangular/trapezoidal skeletal void in the center!
    """
    frame_alb, frame_orm, frame_nrm = make_3dprint_black_sintered_textures(
        base_rgb=(0.115, 0.122, 0.136),
        size=256,
        layers=64.0,
        normal_strength=2.2,
    )
    steel_alb, steel_orm, steel_nrm = make_beadblast_gunmetal_textures(
        base_rgb=(0.28, 0.30, 0.34),
        metallic=0.88,
        roughness=0.32,
        size=256,
        seed=241,
        normal_strength=1.1,
    )
    tan_alb, tan_orm, tan_nrm = make_paracord_weave_textures(
        base_rgb=(0.50, 0.44, 0.31),    # warm tan/coyote 550 paracord (upper 10 strands)
        accent_rgb=(0.28, 0.24, 0.17),
    )
    blk_alb, blk_orm, blk_nrm = make_paracord_weave_textures(
        base_rgb=(0.13, 0.135, 0.148),  # matte charcoal-black 550 paracord (lower 12 strands)
        accent_rgb=(0.05, 0.052, 0.058),
    )

    materials = {
        "frame_metal": MaterialSpec(
            "Paracord_CharcoalFrame",
            base_color_png=frame_alb,
            orm_png=frame_orm,
            normal_png=frame_nrm,
            normal_scale=0.85,
        ),
        "steel": MaterialSpec(
            "Paracord_SteelHardware",
            base_color_png=steel_alb,
            orm_png=steel_orm,
            normal_png=steel_nrm,
            normal_scale=0.70,
        ),
        "soot": MaterialSpec(
            "Paracord_Recess",
            base_color_factor=(0.025, 0.028, 0.032, 1.0),
            metallic_factor=0.1,
            roughness_factor=0.90,
        ),
        "paracord_tan": MaterialSpec(
            "Paracord_TanNylonWeave",
            base_color_png=tan_alb,
            orm_png=tan_orm,
            normal_png=tan_nrm,
            normal_scale=1.40,
        ),
        "paracord_black": MaterialSpec(
            "Paracord_BlackNylonWeave",
            base_color_png=blk_alb,
            orm_png=blk_orm,
            normal_png=blk_nrm,
            normal_scale=1.40,
        ),
    }

    nodes: List[MeshNodeBuilder] = []

    # --- Node 1: Top Rail Mount Clamp Bar, Bolt Lugs & VERTICAL Serrated Front Handstop ---
    mount = MeshNodeBuilder("RailMountClamp")

    def clamp_bar_ring(z_val: float, hw: float, y_bot: float, ch: float = 0.0012) -> List[Vec3]:
        return [
            (hw - ch, 0.000, z_val),
            (-hw + ch, 0.000, z_val),
            (-hw, -ch, z_val),
            (-hw, y_bot + ch, z_val),
            (-hw + ch, y_bot, z_val),
            (hw - ch, y_bot, z_val),
            (hw, y_bot + ch, z_val),
            (hw, -ch, z_val),
        ]

    mount.add_loft(
        "frame_metal",
        [
            clamp_bar_ring(-0.052, 0.0108, -0.0095, 0.0012),
            clamp_bar_ring(-0.049, 0.0120, -0.0110, 0.0014),
            clamp_bar_ring(0.047, 0.0120, -0.0110, 0.0014),
            clamp_bar_ring(0.050, 0.0108, -0.0095, 0.0012),
        ],
        closed=True,
        cap_start=True,
        cap_end=True,
    )

    # Two rounded-square vertical clamp lugs (front z=-0.038, rear z=+0.038)
    for lz in (-0.038, 0.038):
        mount.add_chamfered_box("frame_metal", (0.0, -0.0085, lz), (0.0256, 0.0165, 0.0175), bevel=0.0022)

    # PROMINENT VERTICAL FRONT HANDSTOP descending from front clamp lug (y: -0.011 .. -0.042, z: -0.050 .. -0.037)
    # Concave rear finger curve + 5 crisp horizontal traction ribs/serrations on front (-Z) face (Photos 3 & 4!)
    fs_stations = [
        # (y, z_front, z_back, half_w)
        (-0.0105, -0.0502, -0.0362, 0.0096),
        (-0.0170, -0.0502, -0.0376, 0.0092),
        (-0.0245, -0.0500, -0.0398, 0.0088),
        (-0.0325, -0.0496, -0.0408, 0.0086),
        (-0.0390, -0.0488, -0.0404, 0.0082),
        (-0.0420, -0.0476, -0.0414, 0.0068),
    ]
    fs_rings: List[List[Vec3]] = []
    for fy, zf, zb, hw in fs_stations:
        ch = min(0.0015, hw * 0.25, abs(zb - zf) * 0.28)
        fs_rings.append([
            (hw - ch, fy, zf),
            (-hw + ch, fy, zf),
            (-hw, fy, zf + ch),
            (-hw, fy, zb - ch),
            (-hw + ch, fy, zb),
            (hw - ch, fy, zb),
            (hw, fy, zb - ch),
            (hw, fy, zf + ch),
        ])
    mount.add_loft("frame_metal", fs_rings, closed=True, cap_start=True, cap_end=True)

    # 5 crisp horizontal traction ribs/serrations fused cleanly into the front (-Z) barricade face
    for k in range(5):
        ry = -0.0150 - k * 0.0056
        mount.add_chamfered_box("frame_metal", (0.0, ry, -0.0496), (0.0148, 0.0028, 0.0028), bevel=0.0005)
        mount.add_chamfered_box("soot", (0.0, ry - 0.0024, -0.0494), (0.0140, 0.0012, 0.0018), bevel=0.0002)
    nodes.append(mount)

    # --- Node 2: Skeletal Angled Frame (Diagonal Strut + Curved Rear Handstop Hook) ---
    frame = MeshNodeBuilder("AngledSkeletalFrame")

    p_strut_top = (0.0, -0.0110, -0.0320)
    p_strut_bot = (0.0, -0.0465, 0.0235)
    strut_dir = v3_norm(v3_sub(p_strut_bot, p_strut_top))
    u_st = (1.0, 0.0, 0.0)
    w_st = strut_dir
    v_st = v3_norm(v3_cross(w_st, u_st))
    # Ensure v_st points toward the UPPER/FRONT (+Y, -Z) side of the diagonal strut!
    if v_st[1] < 0.0:
        v_st = (-v_st[0], -v_st[1], -v_st[2])

    def strut_ring(t: float, hw: float = 0.0090, hh: float = 0.0060, ch: float = 0.0016) -> List[Vec3]:
        c = v3_add(p_strut_top, v3_scale(v3_sub(p_strut_bot, p_strut_top), t))
        pts_uv = [
            (hw - ch, hh),
            (-hw + ch, hh),
            (-hw, hh - ch),
            (-hw, -hh + ch),
            (-hw + ch, -hh),
            (hw - ch, -hh),
            (hw, -hh + ch),
            (hw, hh - ch),
        ]
        return [
            (
                c[0] + u_st[0] * pu + v_st[0] * pv,
                c[1] + u_st[1] * pu + v_st[1] * pv,
                c[2] + u_st[2] * pu + v_st[2] * pv,
            )
            for pu, pv in pts_uv
        ]

    frame.add_loft(
        "frame_metal",
        [strut_ring(0.0, 0.0096, 0.0066), strut_ring(0.12, 0.0090, 0.0060), strut_ring(0.88, 0.0090, 0.0060), strut_ring(1.0, 0.0094, 0.0066)],
        closed=True,
        cap_start=True,
        cap_end=True,
    )

    hook_stations_zy = [
        (0.0410, -0.0105, 0.0106, 0.0072),
        (0.0418, -0.0185, 0.0098, 0.0064),
        (0.0378, -0.0275, 0.0094, 0.0058),
        (0.0322, -0.0365, 0.0094, 0.0058),
        (0.0275, -0.0448, 0.0098, 0.0068),
        (0.0282, -0.0508, 0.0092, 0.0064),
        (0.0265, -0.0526, 0.0074, 0.0046),
    ]
    hook_rings: List[List[Vec3]] = []
    for zc, yc, hw, hz in hook_stations_zy:
        ch = min(0.0018, hw * 0.25, hz * 0.30)
        hook_rings.append([
            (hw - ch, yc, zc - hz),
            (-hw + ch, yc, zc - hz),
            (-hw, yc, zc - hz + ch),
            (-hw, yc, zc + hz - ch),
            (-hw + ch, yc, zc + hz),
            (hw - ch, yc, zc + hz),
            (hw, yc, zc + hz - ch),
            (hw, yc, zc - hz + ch),
        ])
    frame.add_loft("frame_metal", hook_rings, closed=True, cap_start=True, cap_end=True)
    frame.add_chamfered_box("frame_metal", (0.0, -0.0455, 0.0235), (0.0190, 0.0105, 0.0145), bevel=0.0020)
    nodes.append(frame)

    # --- Node 3: Dual-Tone 550 Paracord Wrap (10 Tan Upper Strands + 12 Black Lower Strands) ---
    wrap = MeshNodeBuilder("ParacordWrap550")
    t_start = 0.14
    t_end = 0.86

    # 12 tightly wound BLACK 550 paracord coils wrapping the lower/underside & core of the strut
    n_black = 12
    for k in range(n_black):
        tk = t_start + (t_end - t_start) * ((k + 0.5) / n_black)
        c = v3_add(p_strut_top, v3_scale(v3_sub(p_strut_bot, p_strut_top), tk))
        swell = 1.0 + 0.05 * math.sin(((k + 0.5) / n_black) * math.pi)
        strand_pts: List[Vec3] = []
        # Full loop around the diagonal strut with slight diagonal pitch
        segs = 20
        for j in range(segs + 1):
            ang = (j / segs) * math.pi * 2.0
            ca, sa = math.cos(ang), math.sin(ang)
            ru = 0.0102 * swell
            rv = 0.0074 * swell
            dw = (j / segs - 0.5) * 0.0022
            strand_pts.append((
                c[0] + u_st[0] * ru * ca + v_st[0] * rv * sa + w_st[0] * dw,
                c[1] + u_st[1] * ru * ca + v_st[1] * rv * sa + w_st[1] * dw,
                c[2] + u_st[2] * ru * ca + v_st[2] * rv * sa + w_st[2] * dw,
            ))
        wrap.add_swept_tube(
            "paracord_black",
            strand_pts,
            rx=0.00195,
            ry=0.00185,
            radial_segments=8,
            uv_u_per_meter=48.0,
            cap_start=False,
            cap_end=False,
        )

    # 10 distinct TAN/COYOTE 550 paracord braided bights laced along the UPPER/FRONT (+v_st) ridge
    n_tan = 10
    for k in range(n_tan):
        tk = t_start + (t_end - t_start) * ((k + 0.5) / n_tan)
        c = v3_add(p_strut_top, v3_scale(v3_sub(p_strut_bot, p_strut_top), tk))
        swell = 1.0 + 0.06 * math.sin(((k + 0.5) / n_tan) * math.pi)
        sgn = 1.0 if (k % 2 == 0) else -1.0
        bight: List[Vec3] = []
        # Sweeps over the entire upper arc (-100 deg .. +100 deg around +v_st) so all 10 tan strands read clearly in side profile!
        for j in range(15):
            u = j / 14.0
            ang = (u - 0.5) * math.pi * 1.12
            du = math.sin(ang) * 0.0110 * swell * sgn
            dv = math.cos(ang) * 0.0092 * swell + 0.0012
            dw = (u - 0.5) * 0.0028 * sgn
            bight.append((
                c[0] + u_st[0] * du + v_st[0] * dv + w_st[0] * dw,
                c[1] + u_st[1] * du + v_st[1] * dv + w_st[1] * dw,
                c[2] + u_st[2] * du + v_st[2] * dv + w_st[2] * dw,
            ))
        wrap.add_swept_tube(
            "paracord_tan",
            bight,
            rx=0.00180,
            ry=0.00170,
            radial_segments=8,
            uv_u_per_meter=48.0,
            cap_start=True,
            cap_end=True,
        )
    nodes.append(wrap)

    # --- Node 4: Clamp Hardware (Recessed Steel Hex Cross-Bolts & Side Groove) ---
    hw_node = MeshNodeBuilder("ClampHardware")
    for lz in (-0.038, 0.038):
        hw_node.add_hex_bolt("steel", "soot", (-0.0124, -0.0085, lz), (-1.0, 0.0, 0.0), head_r=0.0031, head_h=0.0016, socket_r=0.0016, socket_d=0.0011)
        hw_node.add_hex_bolt("steel", "soot", (0.0124, -0.0085, lz), (1.0, 0.0, 0.0), head_r=0.0031, head_h=0.0016, socket_r=0.0016, socket_d=0.0011)
    for side in (-1.0, 1.0):
        hw_node.add_chamfered_box("soot", (side * 0.0119, -0.0055, 0.0), (0.0010, 0.0028, 0.044), bevel=0.0003)
    nodes.append(hw_node)

    out_path = ROOT_DIR / "Attachments" / "paracord_grip" / "paracord_grip.glb"
    stats = write_glb(out_path, "ParacordGrip", nodes, materials)
    validate_glb(out_path)
    return stats


# ---------------------------------------------------------------------------
# 3. Quartermaster Suppressor (MW3 Season 5 — Sculpted Bulbous Cylindrical)
# ---------------------------------------------------------------------------

def build_quartermaster_suppressor() -> Dict[str, object]:
    """
    Origin (0, 0, 0): rear mounting collar barrel shoulder; extends forward along -Z to z = -0.172 m.
    MuzzlePoint in .tscn: (0.0, 0.0, -0.175).
    Matches MW3 Season 5 Quartermaster Suppressor silhouette:
      - Rear stepped dark cylindrical mounting collar (z: 0.000 .. -0.022)
      - Large-bore sculpted bulbous torpedo-profiled graphite gunmetal body (z: -0.018 .. -0.126,
        max radius 0.0255 m = Ø 51 mm)
      - Signature left & right circular recessed 3-vane / 3-blade side baffle pockets (z = -0.048)
      - Slotted/fluted rounded-nose satin-charcoal muzzle cap (z: -0.125 .. -0.172) with
        10 longitudinal pill-shaped vents & deep Ø 0.012 m central bore!
    """
    body_alb, body_orm, body_nrm = make_beadblast_gunmetal_textures(
        base_rgb=(0.24, 0.26, 0.29),
        metallic=0.76,
        roughness=0.42,
        size=256,
        seed=809,
        normal_strength=1.1,
    )
    cap_alb, cap_orm, cap_nrm = make_beadblast_gunmetal_textures(
        base_rgb=(0.115, 0.122, 0.135),
        metallic=0.68,
        roughness=0.48,
        size=256,
        seed=829,
        normal_strength=1.2,
    )
    soot_alb, soot_orm, soot_nrm = make_polymer_stipple_textures(
        base_rgb=(0.032, 0.035, 0.040),
        roughness=0.92,
        metallic=0.10,
        seed=337,
    )

    materials = {
        "gunmetal_body": MaterialSpec(
            "QM_BeadblastGunmetal",
            base_color_png=body_alb,
            orm_png=body_orm,
            normal_png=body_nrm,
            normal_scale=0.80,
        ),
        "charcoal_cap": MaterialSpec(
            "QM_SatinCharcoalCap",
            base_color_png=cap_alb,
            orm_png=cap_orm,
            normal_png=cap_nrm,
            normal_scale=0.85,
        ),
        "soot": MaterialSpec(
            "QM_CarbonSootInterior",
            base_color_png=soot_alb,
            orm_png=soot_orm,
            normal_png=soot_nrm,
            normal_scale=0.70,
        ),
    }

    nodes: List[MeshNodeBuilder] = []

    # --- Node 1: Rear Mounting Collar (z: 0.000 .. -0.022) ---
    collar = MeshNodeBuilder("RearMountCollar")
    collar.add_lathe(
        "charcoal_cap",
        [
            (0.0000, 0.0110),
            (0.0000, 0.0162),
            (0.0020, 0.0182),
            (0.0075, 0.0182),
            (0.0085, 0.0170),
            (0.0110, 0.0170),
            (0.0122, 0.0186),
            (0.0220, 0.0186),
        ],
        origin=(0.0, 0.0, 0.0),
        axis=(0.0, 0.0, -1.0),
        segments=36,
        cap_start=False,
        cap_end=False,
    )
    # Recessed dark inner barrel mounting socket
    collar.add_lathe(
        "soot",
        [
            (0.0140, 0.0001),
            (0.0140, 0.0110),
            (0.0000, 0.0110),
        ],
        origin=(0.0, 0.0, 0.0),
        axis=(0.0, 0.0, -1.0),
        segments=24,
    )
    nodes.append(collar)

    # --- Node 2: Sculpted Bulbous Cylindrical Body (z: -0.018 .. -0.126) ---
    body = MeshNodeBuilder("SculptedBulbousBody")
    # Smooth organic torpedo-like swell peaking at R = 0.0255 m around z = -0.055 .. -0.080
    body_profile: List[Tuple[float, float]] = [
        (0.0180, 0.0184),
        (0.0235, 0.0196),
        (0.0295, 0.0222),
        (0.0360, 0.0242),
        (0.0440, 0.0251),
        (0.0540, 0.0255),
        (0.0680, 0.0255),
        (0.0820, 0.0252),
        (0.0950, 0.0244),
        (0.1070, 0.0233),
        (0.1180, 0.0223),
        (0.1228, 0.0218),
        (0.1240, 0.0203),  # Crisp circumferential parting groove
        (0.1256, 0.0203),
        (0.1264, 0.0212),
    ]
    body.add_lathe(
        "gunmetal_body",
        body_profile,
        origin=(0.0, 0.0, 0.0),
        axis=(0.0, 0.0, -1.0),
        segments=40,
        cap_start=True,
        cap_end=True,
        smooth_ring=True,
        uv_scale=10.0,
    )

    # Subtle raised dorsal (+Y) & ventral (-Y) longitudinal contour ribs hugging the curved sleeve
    def body_radius_at(a: float) -> float:
        for i in range(len(body_profile) - 1):
            a0, r0 = body_profile[i]
            a1, r1 = body_profile[i + 1]
            if a0 <= a <= a1:
                t = (a - a0) / max(1e-6, a1 - a0)
                return r0 + (r1 - r0) * t
        return 0.022

    for sy in (-1.0, 1.0):
        rib_stations: List[List[Vec3]] = []
        for k in range(10):
            a = 0.028 + k * (0.091 / 9.0)
            rr = body_radius_at(a) - 0.0012
            z = -a
            hw = 0.0046 if (0 < k < 9) else 0.0032
            y_in = sy * (rr - 0.0020)
            y_out = sy * (rr + 0.0024)
            y0, y1 = (y_in, y_out) if sy > 0.0 else (y_out, y_in)
            rib_stations.append([
                (hw, y0, z),
                (-hw, y0, z),
                (-hw * 0.72, y1, z),
                (hw * 0.72, y1, z),
            ])
        body.add_loft("gunmetal_body", rib_stations, closed=True, cap_start=True, cap_end=True)

    # Small recessed fastener dimples on left & right flanks forward of circular pockets (z = -0.088)
    for sx in (-1.0, 1.0):
        body.add_lathe(
            "soot",
            [(0.0, 0.0019), (0.0012, 0.0015), (0.0012, 0.0001)],
            origin=(sx * 0.0244, 0.0, -0.088),
            axis=(sx, 0.0, 0.0),
            segments=12,
        )
    nodes.append(body)

    # --- Node 3: Signature Circular Side Baffle Pockets with 3-Vane Rotor Hub (z = -0.048) ---
    pockets = MeshNodeBuilder("SideBafflePockets")
    for sx in (-1.0, 1.0):
        pocket_origin = (sx * 0.0212, 0.0, -0.048)
        pocket_axis = (sx, 0.0, 0.0)
        # Flared circular outer bezel dish emerging smoothly from the shoulder (Ø 0.029 m)
        pockets.add_lathe(
            "gunmetal_body",
            [
                (-0.0028, 0.0156),
                (0.0020, 0.0150),
                (0.0044, 0.0142),
                (0.0048, 0.0128),
                (0.0032, 0.0124),
            ],
            origin=pocket_origin,
            axis=pocket_axis,
            segments=32,
            cap_start=False,
            cap_end=False,
        )
        # Deep dark satin-black recessed circular cavity (Ø 0.025 m)
        pockets.add_lathe(
            "soot",
            [
                (0.0032, 0.0124),
                (-0.0028, 0.0124),
                (-0.0028, 0.0001),
            ],
            origin=pocket_origin,
            axis=pocket_axis,
            segments=32,
            cap_start=False,
            cap_end=False,
        )
        # Smooth domed central hub (Ø 0.010 m)
        pockets.add_lathe(
            "charcoal_cap",
            [
                (-0.0022, 0.0052),
                (0.0008, 0.0050),
                (0.0028, 0.0042),
                (0.0040, 0.0024),
                (0.0044, 0.0001),
            ],
            origin=pocket_origin,
            axis=pocket_axis,
            segments=24,
            cap_start=False,
            cap_end=False,
        )
        # 3 sculpted radial rotor-like baffle vanes spaced 120 deg apart inside the circular dish
        for vk in range(3):
            ang = math.radians(vk * 120.0 + 18.0)
            cy = math.sin(ang)
            cz = math.cos(ang)
            # Swept slight twist gives authentic turbine/baffle look from 3/4 view
            def vane_xform(p: Vec3, a: float = ang, s_dir: float = sx, orig: Vec3 = pocket_origin) -> Vec3:
                rp = rot_x(p, a)
                return (orig[0] + rp[0] * s_dir, orig[1] + rp[1], orig[2] + rp[2])

            pockets.add_chamfered_box(
                "charcoal_cap",
                (0.0010, 0.0, 0.0076),
                (0.0048, 0.0048, 0.0102),
                bevel=0.0008,
                transform=vane_xform,
            )
    nodes.append(pockets)

    # --- Node 4: Slotted Rounded-Nose Satin-Charcoal Muzzle Cap (z: -0.125 .. -0.172) ---
    cap = MeshNodeBuilder("SlottedMuzzleCap")
    # Dark recessed inner core under the 10 longitudinal vents so slots look deep and open!
    cap.add_lathe(
        "soot",
        [
            (0.1255, 0.0200),
            (0.1320, 0.0200),
            (0.1340, 0.0176),
            (0.1580, 0.0172),
            (0.1660, 0.0142),
            (0.1708, 0.0108),
            (0.1708, 0.0062),
        ],
        origin=(0.0, 0.0, 0.0),
        axis=(0.0, 0.0, -1.0),
        segments=36,
        cap_start=False,
        cap_end=False,
    )
    # Rear solid collar flange of the front cap (z: -0.1255 .. -0.1335)
    cap.add_lathe(
        "charcoal_cap",
        [
            (0.1255, 0.0202),
            (0.1268, 0.0216),
            (0.1335, 0.0216),
            (0.1345, 0.0196),
        ],
        origin=(0.0, 0.0, 0.0),
        axis=(0.0, 0.0, -1.0),
        segments=36,
        cap_start=False,
        cap_end=False,
    )
    # Rounded front muzzle crown lip + deep chamfered Ø 0.012 m central bore
    cap.add_lathe(
        "charcoal_cap",
        [
            (0.1668, 0.0148),
            (0.1695, 0.0132),
            (0.1720, 0.0112),
            (0.1720, 0.0074),
            (0.1704, 0.0060),
        ],
        origin=(0.0, 0.0, 0.0),
        axis=(0.0, 0.0, -1.0),
        segments=32,
        cap_start=False,
        cap_end=False,
    )
    # Deep carbon-soot central bore (Ø 0.012 m, R = 0.0060 m, 35 mm deep)
    cap.add_lathe(
        "soot",
        [
            (0.1704, 0.0060),
            (0.1354, 0.0060),
            (0.1354, 0.0001),
        ],
        origin=(0.0, 0.0, 0.0),
        axis=(0.0, 0.0, -1.0),
        segments=24,
    )
    # 10 raised sculpted longitudinal fluted ribs ringing the muzzle cap (forming 10 deep pill-shaped vents!)
    n_ribs = 10
    rib_profile = [
        # (a, r_in, r_out, half_arc_width)
        (0.1325, 0.0170, 0.0216, 0.0033),
        (0.1400, 0.0168, 0.0218, 0.0032),
        (0.1510, 0.0165, 0.0212, 0.0030),
        (0.1605, 0.0148, 0.0188, 0.0026),
        (0.1670, 0.0120, 0.0154, 0.0022),
        (0.1700, 0.0102, 0.0128, 0.0018),
    ]
    for rk in range(n_ribs):
        ang = math.pi * 2.0 * rk / n_ribs
        ca, sa = math.cos(ang), math.sin(ang)
        rx_dir = (ca, sa, 0.0)
        tx_dir = (-sa, ca, 0.0)
        stations: List[List[Vec3]] = []
        for a, r_in, r_out, hw in rib_profile:
            z = -a
            hw_top = hw * 0.72
            stations.append([
                (rx_dir[0] * r_in + tx_dir[0] * hw, rx_dir[1] * r_in + tx_dir[1] * hw, z),
                (rx_dir[0] * r_in - tx_dir[0] * hw, rx_dir[1] * r_in - tx_dir[1] * hw, z),
                (rx_dir[0] * r_out - tx_dir[0] * hw_top, rx_dir[1] * r_out - tx_dir[1] * hw_top, z),
                (rx_dir[0] * r_out + tx_dir[0] * hw_top, rx_dir[1] * r_out + tx_dir[1] * hw_top, z),
            ])
        cap.add_loft("charcoal_cap", stations, closed=True, cap_start=True, cap_end=True, uv_scale=14.0)
    nodes.append(cap)

    out_path = ROOT_DIR / "Attachments" / "quartermaster_suppressor" / "quartermaster_suppressor.glb"
    stats = write_glb(out_path, "QuartermasterSuppressor", nodes, materials)
    validate_glb(out_path)
    return stats


def main() -> None:
    print("Building JAK high-detail glTF 2.0 (.glb) weapon attachments...")
    results = [
        ("JAK Glassless Optic", build_jak_glassless_optic()),
        ("Paracord Grip", build_paracord_grip()),
        ("Quartermaster Suppressor", build_quartermaster_suppressor()),
    ]
    print("\nBuild & glTF 2.0 Validation Summary:")
    for name, info in results:
        print(f"  [{name}]")
        print(f"    file      : {info['path']}")
        print(f"    size_bytes: {info['bytes']:,}")
        print(f"    mesh      : {info['triangles']:,} tris / {info['vertices']:,} verts")
        print(f"    bbox_min  : {info['bbox_min']}")
        print(f"    bbox_max  : {info['bbox_max']}")
        print(f"    extents   : {info['size']}")


if __name__ == "__main__":
    main()
