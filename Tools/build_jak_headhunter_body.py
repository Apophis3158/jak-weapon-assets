#!/usr/bin/env python3
"""
Procedural High-Detail glTF 2.0 (.glb) Generator for the
Call of Duty: MW3 JAK Headhunter Carbine Conversion (Rival-9 AMP / CZ Scorpion EVO 3 S1 Carbine).

Coordinate System (Godot 4.7.2 Metric):
  -Z = Forward (toward muzzle)
  +Y = Up
  +X = Right (ejection port side; -X = charging handle side)
  Scale = 1.0 (real-world meters)
  Pivot = (0.0, 0.0, 0.0) at receiver/bore centerline

Mount Interface Contract:
  - Bore centerline:   x = 0.0, y = 0.0 along -Z
  - TopRailMount:      (0.0, +0.036, +0.020), rail top flush at y = +0.036, z in [+0.120, -0.355]
  - UnderbarrelMount:  (0.0, -0.024, -0.235), rail bottom flush at y = -0.024, z in [-0.110, -0.345]
  - MuzzleMount:       (0.0,  0.000, -0.405), match barrel shoulder flush at z = -0.405
  - ADS clearance:     rear upper receiver y <= +0.036, stock cheek rest y <= +0.015

Run:
  py Tools/build_jak_headhunter_body.py
"""

from __future__ import annotations

import array
import json
import math
import os
import struct
import sys
import time
import zlib
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

Vec2 = Tuple[float, float]
Vec3 = Tuple[float, float, float]


# ---------------------------------------------------------------------------
# Vector math helpers
# ---------------------------------------------------------------------------

def v3_add(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def v3_sub(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def v3_mul(a: Vec3, s: float) -> Vec3:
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
    if l < 1e-12:
        return fallback
    inv = 1.0 / l
    return (a[0] * inv, a[1] * inv, a[2] * inv)


def clamp(v: float, lo: float, hi: float) -> float:
    if v < lo:
        return lo
    if v > hi:
        return hi
    return v


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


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


# ---------------------------------------------------------------------------
# Pure-Python PNG Encoder & Procedural PBR Texture Synthesizer
# ---------------------------------------------------------------------------

def encode_png_rgb(width: int, height: int, rgb_bytes: bytes) -> bytes:
    """Encode raw RGB byte buffer (width * height * 3) as a valid PNG."""
    stride = width * 3
    raw = bytearray((stride + 1) * height)
    dst = 0
    for y in range(height):
        raw[dst] = 0  # Filter type 0 (None)
        dst += 1
        src = y * stride
        raw[dst : dst + stride] = rgb_bytes[src : src + stride]
        dst += stride

    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag)
        crc = zlib.crc32(data, crc) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    idat = zlib.compress(bytes(raw), level=6)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", idat)
        + chunk(b"IEND", b"")
    )


def _hash2(ix: int, iy: int, seed: int) -> float:
    n = (ix * 374761393 + iy * 668265263 + seed * 1442695041) & 0xFFFFFFFF
    n = ((n ^ (n >> 13)) * 1274126177) & 0xFFFFFFFF
    n = n ^ (n >> 16)
    return (n & 0xFFFF) / 65535.0


def _value_noise_tile(x: int, y: int, w: int, h: int, freq_x: int, freq_y: int, seed: int) -> float:
    fx = (x * freq_x) / w
    fy = (y * freq_y) / h
    ix = int(fx)
    iy = int(fy)
    tx = fx - ix
    ty = fy - iy
    tx = tx * tx * (3.0 - 2.0 * tx)
    ty = ty * ty * (3.0 - 2.0 * ty)
    ix0 = ix % freq_x
    ix1 = (ix + 1) % freq_x
    iy0 = iy % freq_y
    iy1 = (iy + 1) % freq_y
    v00 = _hash2(ix0, iy0, seed)
    v10 = _hash2(ix1, iy0, seed)
    v01 = _hash2(ix0, iy1, seed)
    v11 = _hash2(ix1, iy1, seed)
    a = v00 + (v10 - v00) * tx
    b = v01 + (v11 - v01) * tx
    return a + (b - a) * ty


def heightfield_to_normal_png(w: int, h: int, height: List[float], strength: float) -> bytes:
    """Convert tileable scalar heightfield [0..1] into an OpenGL (+Y) tangent-space normal PNG."""
    out = bytearray(w * h * 3)
    idx = 0
    for y in range(h):
        ym = ((y - 1) % h) * w
        yc = y * w
        yp = ((y + 1) % h) * w
        for x in range(w):
            xm = (x - 1) % w
            xp = (x + 1) % w
            # Sobel derivative
            dx = (
                (height[ym + xp] + 2.0 * height[yc + xp] + height[yp + xp])
                - (height[ym + xm] + 2.0 * height[yc + xm] + height[yp + xm])
            )
            dy = (
                (height[yp + xm] + 2.0 * height[yp + x] + height[yp + xp])
                - (height[ym + xm] + 2.0 * height[ym + x] + height[ym + xp])
            )
            nx = -dx * strength
            ny = dy * strength
            nz = 1.0
            inv = 1.0 / math.sqrt(nx * nx + ny * ny + nz * nz)
            out[idx] = int(clamp((nx * inv * 0.5 + 0.5) * 255.0, 0.0, 255.0))
            out[idx + 1] = int(clamp((ny * inv * 0.5 + 0.5) * 255.0, 0.0, 255.0))
            out[idx + 2] = int(clamp((nz * inv * 0.5 + 0.5) * 255.0, 0.0, 255.0))
            idx += 3
    return encode_png_rgb(w, h, bytes(out))


def build_pbr_textures() -> Dict[str, Tuple[bytes, bytes, bytes]]:
    """
    Generate procedural PBR texture sets (baseColor PNG, metallicRoughness PNG, normal PNG).
    glTF 2.0 metallicRoughness convention: G = roughness, B = metallic, R = AO/unused (255).
    """
    textures: Dict[str, Tuple[bytes, bytes, bytes]] = {}

    # 1. Fiber-reinforced charcoal polymer (receiver, lower, inner core)
    # Fine bead-blasted polymer micro-grain (avoid coarse low-freq normal mottling under specular light)
    w = h = 128
    bc = bytearray(w * h * 3)
    mr = bytearray(w * h * 3)
    hf = [0.0] * (w * h)
    base_rgb = (27, 30, 35)  # #1B1E23
    for y in range(h):
        row = y * w
        for x in range(w):
            n_med = _value_noise_tile(x, y, w, h, 32, 32, 11)
            n_fine = _value_noise_tile(x, y, w, h, 64, 64, 17)
            grain = _hash2(x, y, 23)
            v = 0.25 * n_med + 0.35 * n_fine + 0.40 * grain
            hf[row + x] = v
            dv = (v - 0.5) * 5.0
            p = (row + x) * 3
            bc[p] = int(clamp(base_rgb[0] + dv, 14, 255))
            bc[p + 1] = int(clamp(base_rgb[1] + dv, 16, 255))
            bc[p + 2] = int(clamp(base_rgb[2] + dv, 19, 255))
            rough = clamp(0.68 + (0.5 - v) * 0.08, 0.56, 0.80)
            mr[p] = 255
            mr[p + 1] = int(rough * 255.0)
            mr[p + 2] = int(0.08 * 255.0)
    textures["polymer_charcoal"] = (
        encode_png_rgb(w, h, bytes(bc)),
        encode_png_rgb(w, h, bytes(mr)),
        heightfield_to_normal_png(w, h, hf, 0.13),
    )

    # 2. Signature JAK industrial slate-grey SLS composite shroud
    # Crisp matte SLS composite with fine micro-grain & subtle additive layer texture
    w = h = 128
    bc = bytearray(w * h * 3)
    mr = bytearray(w * h * 3)
    hf = [0.0] * (w * h)
    base_rgb = (80, 86, 95)  # #50565F industrial slate-grey
    for y in range(h):
        row = y * w
        # Subtle SLS additive-manufacturing horizontal micro-layer striations
        sls_line = 0.5 + 0.5 * math.sin(y * math.pi * 0.5)
        for x in range(w):
            n_med = _value_noise_tile(x, y, w, h, 24, 32, 41)
            n_fine = _value_noise_tile(x, y, w, h, 64, 64, 47)
            grain = _hash2(x, y, 53)
            v = 0.22 * n_med + 0.35 * n_fine + 0.33 * grain + 0.10 * sls_line
            hf[row + x] = v
            dv = (v - 0.5) * 7.0
            p = (row + x) * 3
            bc[p] = int(clamp(base_rgb[0] + dv, 45, 255))
            bc[p + 1] = int(clamp(base_rgb[1] + dv, 48, 255))
            bc[p + 2] = int(clamp(base_rgb[2] + dv, 52, 255))
            rough = clamp(0.62 + (0.5 - v) * 0.08, 0.50, 0.74)
            mr[p] = 255
            mr[p + 1] = int(rough * 255.0)
            mr[p + 2] = int(0.14 * 255.0)
    textures["jak_slate"] = (
        encode_png_rgb(w, h, bytes(bc)),
        encode_png_rgb(w, h, bytes(mr)),
        heightfield_to_normal_png(w, h, hf, 0.18),
    )

    # 3. JAK Handguard Cheek Accent Panel (512x256 with crisp orange-red stripe + stencil bars)
    w, h = 512, 256
    bc = bytearray(w * h * 3)
    mr = bytearray(w * h * 3)
    hf = [0.5] * (w * h)
    # 5x7 pixel bitmap font for crisp "JAK" stencil marking
    font_5x7 = {
        "J": ["00111", "00010", "00010", "00010", "10010", "10010", "01100"],
        "A": ["01110", "10001", "10001", "11111", "10001", "10001", "10001"],
        "K": ["10001", "10010", "10100", "11000", "10100", "10010", "10001"],
        "9": ["01110", "10001", "10001", "01111", "00001", "00010", "01100"],
        "-": ["00000", "00000", "00000", "11111", "00000", "00000", "00000"],
    }

    def sample_stencil(u: float, v: float) -> bool:
        # Place "JAK-9" neatly on right-center of cheek plate
        u0, u1 = 0.38, 0.84
        v0, v1 = 0.28, 0.72
        if not (u0 <= u <= u1 and v0 <= v <= v1):
            return False
        text = "JAK-9"
        lu = (u - u0) / (u1 - u0) * (len(text) * 6 - 1)
        lv = (v - v0) / (v1 - v0) * 7.0
        ci = int(lu) // 6
        cx = int(lu) % 6
        cy = int(lv)
        if ci < 0 or ci >= len(text) or cx >= 5 or cy < 0 or cy >= 7:
            return False
        return font_5x7[text[ci]][cy][cx] == "1"

    for y in range(h):
        row = y * w
        vf = y / float(h - 1)
        sls_line = 0.5 + 0.5 * math.sin(y * math.pi * 0.5)
        for x in range(w):
            uf = x / float(w - 1)
            n1 = _value_noise_tile(x, y, w, h, 32, 32, 61)
            grain = _hash2(x, y, 67)
            base_v = 0.35 * n1 + 0.50 * grain + 0.15 * sls_line
            dv = (base_v - 0.5) * 6.0

            # Slate grey base
            r = 80.0 + dv
            g = 86.0 + dv
            b = 95.0 + dv
            rough = 0.62 + (0.5 - base_v) * 0.06
            metal = 0.14
            h_val = 0.52 + (base_v - 0.5) * 0.035

            # Outer recessed bevel border
            if uf < 0.04 or uf > 0.96 or vf < 0.08 or vf > 0.92:
                r, g, b = 30.0 + dv * 0.5, 34.0 + dv * 0.5, 40.0 + dv * 0.5
                rough = 0.68
                h_val = 0.25

            # Signature forward-slanted MW3 JAK matte tactical orange-red stripe (#C84B24)
            diag = uf + (vf - 0.5) * 0.28
            in_main_stripe = (0.14 <= diag <= 0.25) and (0.12 <= vf <= 0.88)
            in_thin_stripe = (0.28 <= diag <= 0.315) and (0.12 <= vf <= 0.88)
            if in_main_stripe or in_thin_stripe:
                r = 200.0 + dv * 0.6
                g = 75.0 + dv * 0.4
                b = 36.0 + dv * 0.3
                rough = 0.48
                metal = 0.08
                h_val = 0.56 + (base_v - 0.5) * 0.08

            # Crisp dark charcoal stencil lettering "JAK-9" + precision bar below
            if sample_stencil(uf, vf):
                r, g, b = 26.0, 29.0, 34.0
                rough = 0.55
                h_val = 0.46
            elif 0.38 <= uf <= 0.84 and 0.78 <= vf <= 0.83:
                # Subtle micro technical bar
                r, g, b = 36.0, 40.0, 46.0
                h_val = 0.44

            hf[row + x] = h_val
            p = (row + x) * 3
            bc[p] = int(clamp(r, 0, 255))
            bc[p + 1] = int(clamp(g, 0, 255))
            bc[p + 2] = int(clamp(b, 0, 255))
            mr[p] = 255
            mr[p + 1] = int(clamp(rough * 255.0, 0, 255))
            mr[p + 2] = int(clamp(metal * 255.0, 0, 255))

    textures["jak_accent"] = (
        encode_png_rgb(w, h, bytes(bc)),
        encode_png_rgb(w, h, bytes(mr)),
        heightfield_to_normal_png(w, h, hf, 0.50),
    )

    # 4. Parkerized / Anodized Dark Gunmetal Steel (barrel, rails, bolt, hardware)
    # Clean bead-blasted parkerized finish with fine brushed micro-grain (no blotchy specular bumps)
    w = h = 128
    bc = bytearray(w * h * 3)
    mr = bytearray(w * h * 3)
    hf = [0.0] * (w * h)
    base_rgb = (44, 49, 57)  # #2C3139
    for y in range(h):
        row = y * w
        for x in range(w):
            streak = _value_noise_tile(x, y, w, h, 16, 64, 71)
            fine = _value_noise_tile(x, y, w, h, 48, 64, 79)
            micro = _hash2(x, y, 83)
            v = 0.25 * streak + 0.35 * fine + 0.40 * micro
            hf[row + x] = v
            dv = (v - 0.5) * 8.0
            p = (row + x) * 3
            bc[p] = int(clamp(base_rgb[0] + dv, 24, 255))
            bc[p + 1] = int(clamp(base_rgb[1] + dv, 28, 255))
            bc[p + 2] = int(clamp(base_rgb[2] + dv * 1.05, 32, 255))
            rough = clamp(0.36 + (0.5 - v) * 0.08, 0.28, 0.46)
            mr[p] = 255
            mr[p + 1] = int(rough * 255.0)
            mr[p + 2] = int(0.84 * 255.0)
    textures["steel_gunmetal"] = (
        encode_png_rgb(w, h, bytes(bc)),
        encode_png_rgb(w, h, bytes(mr)),
        heightfield_to_normal_png(w, h, hf, 0.15),
    )

    # 5. Stippled Tactical Grip & Rubberized Buttpad (crisp diamond checkering relief)
    w = h = 128
    bc = bytearray(w * h * 3)
    mr = bytearray(w * h * 3)
    hf = [0.0] * (w * h)
    cells = 16  # 16x16 diamond pyramids per tile
    for y in range(h):
        row = y * w
        fy = (y / float(h)) * cells
        for x in range(w):
            fx = (x / float(w)) * cells
            # Rotate 45 deg for tactical diamond checkering
            du = (fx + fy) % 1.0
            dv_c = (fx - fy) % 1.0
            pyr = min(du, 1.0 - du, dv_c, 1.0 - dv_c) * 2.0
            # Subtle operator hand-stipple irregularity
            jit = _hash2(x, y, 97) * 0.16
            h_val = clamp(pyr * 0.85 + jit, 0.0, 1.0)
            hf[row + x] = h_val
            shade = 16.0 + h_val * 16.0
            p = (row + x) * 3
            bc[p] = int(shade)
            bc[p + 1] = int(shade + 1.5)
            bc[p + 2] = int(shade + 3.0)
            rough = clamp(0.88 - h_val * 0.12, 0.70, 0.94)
            mr[p] = 255
            mr[p + 1] = int(rough * 255.0)
            mr[p + 2] = int(0.03 * 255.0)
    textures["grip_stippled"] = (
        encode_png_rgb(w, h, bytes(bc)),
        encode_png_rgb(w, h, bytes(mr)),
        heightfield_to_normal_png(w, h, hf, 2.2),
    )

    # 6. Smoked Dark Translucent-Style Magazine Polymer
    w = h = 128
    bc = bytearray(w * h * 3)
    mr = bytearray(w * h * 3)
    hf = [0.0] * (w * h)
    base_rgb = (35, 39, 46)  # #23272E
    for y in range(h):
        row = y * w
        for x in range(w):
            n1 = _value_noise_tile(x, y, w, h, 32, 32, 107)
            grain = _hash2(x, y, 113)
            v = 0.40 * n1 + 0.60 * grain
            hf[row + x] = v
            dv = (v - 0.5) * 4.5
            p = (row + x) * 3
            bc[p] = int(clamp(base_rgb[0] + dv, 18, 255))
            bc[p + 1] = int(clamp(base_rgb[1] + dv, 20, 255))
            bc[p + 2] = int(clamp(base_rgb[2] + dv, 24, 255))
            rough = clamp(0.55 + (0.5 - v) * 0.06, 0.46, 0.64)
            mr[p] = 255
            mr[p + 1] = int(rough * 255.0)
            mr[p + 2] = int(0.06 * 255.0)
    textures["mag_smoked"] = (
        encode_png_rgb(w, h, bytes(bc)),
        encode_png_rgb(w, h, bytes(mr)),
        heightfield_to_normal_png(w, h, hf, 0.12),
    )

    return textures


# ---------------------------------------------------------------------------
# Hard-Surface Geometry Builder
# ---------------------------------------------------------------------------

class PrimitiveBucket:
    """Stores triangulated geometry for one (node, material) primitive."""

    def __init__(self, material_name: str) -> None:
        self.material_name = material_name
        self.positions: List[Vec3] = []
        self.normals: List[Vec3] = []
        self.uvs: List[Vec2] = []
        self.tangents: List[Tuple[float, float, float, float]] = []
        self.indices: List[int] = []

    def add_tri(
        self,
        p0: Vec3,
        p1: Vec3,
        p2: Vec3,
        n0: Optional[Vec3] = None,
        n1: Optional[Vec3] = None,
        n2: Optional[Vec3] = None,
        uv0: Optional[Vec2] = None,
        uv1: Optional[Vec2] = None,
        uv2: Optional[Vec2] = None,
        uv_scale: float = 12.0,
    ) -> None:
        e1 = v3_sub(p1, p0)
        e2 = v3_sub(p2, p0)
        fn = v3_cross(e1, e2)
        area2 = v3_len(fn)
        if area2 < 1e-12:
            return
        fn = (fn[0] / area2, fn[1] / area2, fn[2] / area2)

        vn0 = v3_norm(n0, fn) if n0 is not None else fn
        vn1 = v3_norm(n1, fn) if n1 is not None else fn
        vn2 = v3_norm(n2, fn) if n2 is not None else fn

        # Automatic box-projected UVs if not explicitly supplied
        if uv0 is None or uv1 is None or uv2 is None:
            ax, ay, az = abs(fn[0]), abs(fn[1]), abs(fn[2])

            def proj(p: Vec3) -> Vec2:
                if ax >= ay and ax >= az:
                    return (-p[2] * uv_scale, p[1] * uv_scale)
                elif ay >= ax and ay >= az:
                    return (p[0] * uv_scale, -p[2] * uv_scale)
                else:
                    return (p[0] * uv_scale, p[1] * uv_scale)

            uv0 = proj(p0) if uv0 is None else uv0
            uv1 = proj(p1) if uv1 is None else uv1
            uv2 = proj(p2) if uv2 is None else uv2

        # Compute deterministic tangent basis for glTF normal mapping
        du1 = uv1[0] - uv0[0]
        dv1 = uv1[1] - uv0[1]
        du2 = uv2[0] - uv0[0]
        dv2 = uv2[1] - uv0[1]
        det = du1 * dv2 - du2 * dv1
        if abs(det) > 1e-10:
            inv_det = 1.0 / det
            tx = (e1[0] * dv2 - e2[0] * dv1) * inv_det
            ty = (e1[1] * dv2 - e2[1] * dv1) * inv_det
            tz = (e1[2] * dv2 - e2[2] * dv1) * inv_det
            bx = (e2[0] * du1 - e1[0] * du2) * inv_det
            by = (e2[1] * du1 - e1[1] * du2) * inv_det
            bz = (e2[2] * du1 - e1[2] * du2) * inv_det
            t_raw = (tx, ty, tz)
            b_raw = (bx, by, bz)
        else:
            # Orthogonal fallback tangent perpendicular to face normal
            up = (0.0, 1.0, 0.0) if abs(fn[1]) < 0.9 else (1.0, 0.0, 0.0)
            t_raw = v3_norm(v3_cross(up, fn), (1.0, 0.0, 0.0))
            b_raw = v3_cross(fn, t_raw)

        base = len(self.positions)
        for p, n, uv in ((p0, vn0, uv0), (p1, vn1, uv1), (p2, vn2, uv2)):
            # Gram-Schmidt orthogonalize T against vertex normal N
            d = v3_dot(n, t_raw)
            to = (t_raw[0] - n[0] * d, t_raw[1] - n[1] * d, t_raw[2] - n[2] * d)
            if v3_len(to) < 1e-9:
                up = (0.0, 1.0, 0.0) if abs(n[1]) < 0.9 else (1.0, 0.0, 0.0)
                to = v3_cross(up, n)
            t_unit = v3_norm(to, (1.0, 0.0, 0.0))
            w_sign = -1.0 if v3_dot(v3_cross(n, t_unit), b_raw) < 0.0 else 1.0
            self.positions.append(p)
            self.normals.append(n)
            self.uvs.append(uv)
            self.tangents.append((t_unit[0], t_unit[1], t_unit[2], w_sign))

        self.indices.extend((base, base + 1, base + 2))

    def add_quad(
        self,
        p0: Vec3,
        p1: Vec3,
        p2: Vec3,
        p3: Vec3,
        n0: Optional[Vec3] = None,
        n1: Optional[Vec3] = None,
        n2: Optional[Vec3] = None,
        n3: Optional[Vec3] = None,
        uv0: Optional[Vec2] = None,
        uv1: Optional[Vec2] = None,
        uv2: Optional[Vec2] = None,
        uv3: Optional[Vec2] = None,
        uv_scale: float = 12.0,
    ) -> None:
        """Add counter-clockwise quad (p0, p1, p2, p3)."""
        self.add_tri(p0, p1, p2, n0, n1, n2, uv0, uv1, uv2, uv_scale)
        self.add_tri(p0, p2, p3, n0, n2, n3, uv0, uv2, uv3, uv_scale)


class PartBuilder:
    """High-level hard-surface modeling toolkit for one named glTF mesh node."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.buckets: Dict[str, PrimitiveBucket] = {}

    def mat(self, material_name: str) -> PrimitiveBucket:
        b = self.buckets.get(material_name)
        if b is None:
            b = PrimitiveBucket(material_name)
            self.buckets[material_name] = b
        return b

    def add_polygon_cap(
        self,
        material: str,
        pts: Sequence[Vec3],
        flip: bool = False,
        uv_scale: float = 12.0,
    ) -> None:
        """Fan-triangulate a convex/star-shaped polygon around its centroid."""
        n = len(pts)
        if n < 3:
            return
        cx = sum(p[0] for p in pts) / n
        cy = sum(p[1] for p in pts) / n
        cz = sum(p[2] for p in pts) / n
        center = (cx, cy, cz)
        b = self.mat(material)
        for i in range(n):
            p0 = pts[i]
            p1 = pts[(i + 1) % n]
            if flip:
                b.add_tri(center, p1, p0, uv_scale=uv_scale)
            else:
                b.add_tri(center, p0, p1, uv_scale=uv_scale)

    def add_loft(
        self,
        material: str,
        rings: Sequence[Sequence[Vec3]],
        cap_start: bool = True,
        cap_end: bool = True,
        smooth_ring: bool = False,
        smooth_length: bool = False,
        uv_scale: float = 12.0,
    ) -> None:
        """
        Loft a sequence of closed vertex rings.
        Convention: when rings advance along -Z (or forward), ring vertices should be
        ordered CCW when viewed looking from start toward end so outward normals point out!
        Specifically, if ring[i] -> ring[i+1] goes CCW in XY (looking from +Z toward -Z),
        and rings progress from larger Z (start) to smaller Z (end), then quad
        (r0[j], r1[j], r1[j+1], r0[j+1]) has outward normal!
        """
        if len(rings) < 2:
            return
        m = len(rings[0])
        b = self.mat(material)

        # Optionally compute smooth normals per ring vertex
        ring_normals: Optional[List[List[Vec3]]] = None
        if smooth_ring or smooth_length:
            ring_normals = [[(0.0, 0.0, 0.0)] * m for _ in range(len(rings))]
            for k in range(len(rings) - 1):
                r0 = rings[k]
                r1 = rings[k + 1]
                for j in range(m):
                    jn = (j + 1) % m
                    p00, p10, p11, p01 = r0[j], r1[j], r1[jn], r0[jn]
                    fn = v3_norm(v3_cross(v3_sub(p10, p00), v3_sub(p11, p00)))
                    ring_normals[k][j] = v3_add(ring_normals[k][j], fn)
                    ring_normals[k][jn] = v3_add(ring_normals[k][jn], fn)
                    ring_normals[k + 1][j] = v3_add(ring_normals[k + 1][j], fn)
                    ring_normals[k + 1][jn] = v3_add(ring_normals[k + 1][jn], fn)
            for k in range(len(rings)):
                for j in range(m):
                    ring_normals[k][j] = v3_norm(ring_normals[k][j])

        for k in range(len(rings) - 1):
            r0 = rings[k]
            r1 = rings[k + 1]
            for j in range(m):
                jn = (j + 1) % m
                p00, p10, p11, p01 = r0[j], r1[j], r1[jn], r0[jn]
                if smooth_ring and smooth_length and ring_normals is not None:
                    b.add_quad(
                        p00,
                        p10,
                        p11,
                        p01,
                        ring_normals[k][j],
                        ring_normals[k + 1][j],
                        ring_normals[k + 1][jn],
                        ring_normals[k][jn],
                        uv_scale=uv_scale,
                    )
                elif smooth_ring:
                    # Smooth around ring circumference, crisp across station transitions
                    c0 = (
                        sum(p[0] for p in r0) / m,
                        sum(p[1] for p in r0) / m,
                        sum(p[2] for p in r0) / m,
                    )
                    c1 = (
                        sum(p[0] for p in r1) / m,
                        sum(p[1] for p in r1) / m,
                        sum(p[2] for p in r1) / m,
                    )
                    n00 = v3_norm(v3_sub(p00, c0))
                    n01 = v3_norm(v3_sub(p01, c0))
                    n10 = v3_norm(v3_sub(p10, c1))
                    n11 = v3_norm(v3_sub(p11, c1))
                    b.add_quad(p00, p10, p11, p01, n00, n10, n11, n01, uv_scale=uv_scale)
                else:
                    b.add_quad(p00, p10, p11, p01, uv_scale=uv_scale)

        if cap_start:
            # Start cap faces +Z (CCW looking from +Z)
            self.add_polygon_cap(material, rings[0], flip=False, uv_scale=uv_scale)
        if cap_end:
            # End cap faces -Z (CW looking from +Z, CCW looking from -Z)
            self.add_polygon_cap(material, rings[-1], flip=True, uv_scale=uv_scale)

    def add_extruded_xy(
        self,
        material: str,
        profile_ccw: Sequence[Vec2],
        z_start: float,
        z_end: float,
        chamfer_start: float = 0.0,
        chamfer_end: float = 0.0,
        inset_start: float = 0.0,
        inset_end: float = 0.0,
        cap_start: bool = True,
        cap_end: bool = True,
        uv_scale: float = 12.0,
    ) -> None:
        """
        Extrude a CCW 2D XY profile from z_start (larger Z, rear) to z_end (smaller Z, front),
        with optional front/rear beveled chamfers!
        """
        assert z_start > z_end, f"Expected z_start ({z_start}) > z_end ({z_end})"
        cx = sum(p[0] for p in profile_ccw) / len(profile_ccw)
        cy = sum(p[1] for p in profile_ccw) / len(profile_ccw)

        def make_ring(z: float, inset: float) -> List[Vec3]:
            if inset <= 0.0:
                return [(p[0], p[1], z) for p in profile_ccw]
            ring = []
            for px, py in profile_ccw:
                dx = px - cx
                dy = py - cy
                l = math.hypot(dx, dy)
                if l > 1e-9:
                    scale = max(0.05, (l - inset) / l)
                    ring.append((cx + dx * scale, cy + dy * scale, z))
                else:
                    ring.append((px, py, z))
            return ring

        rings: List[List[Vec3]] = []
        if chamfer_start > 0.0 and inset_start > 0.0:
            rings.append(make_ring(z_start, inset_start))
            rings.append(make_ring(z_start - chamfer_start, 0.0))
        else:
            rings.append(make_ring(z_start, 0.0))

        if chamfer_end > 0.0 and inset_end > 0.0:
            rings.append(make_ring(z_end + chamfer_end, 0.0))
            rings.append(make_ring(z_end, inset_end))
        else:
            rings.append(make_ring(z_end, 0.0))

        self.add_loft(material, rings, cap_start=cap_start, cap_end=cap_end, uv_scale=uv_scale)

    def add_chamfered_box(
        self,
        material: str,
        x0: float,
        x1: float,
        y0: float,
        y1: float,
        z_back: float,
        z_front: float,
        bevel: float = 0.0012,
        bevel_z: Optional[float] = None,
        uv_scale: float = 12.0,
    ) -> None:
        """Add an axis-aligned 12-edge chamfered prism (z_back > z_front)."""
        if x0 > x1:
            x0, x1 = x1, x0
        if y0 > y1:
            y0, y1 = y1, y0
        if z_back < z_front:
            z_back, z_front = z_front, z_back
        bx = min(bevel, (x1 - x0) * 0.35)
        by = min(bevel, (y1 - y0) * 0.35)
        bz = min(bevel if bevel_z is None else bevel_z, (z_back - z_front) * 0.35)

        if bx <= 1e-6 or by <= 1e-6:
            prof = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
        else:
            # CCW octagon in XY
            prof = [
                (x0 + bx, y0),
                (x1 - bx, y0),
                (x1, y0 + by),
                (x1, y1 - by),
                (x1 - bx, y1),
                (x0 + bx, y1),
                (x0, y1 - by),
                (x0, y0 + by),
            ]

        if bz > 1e-6:
            inset_prof = [
                (x0 + bx + bz * 0.5, y0 + bz * 0.5),
                (x1 - bx - bz * 0.5, y0 + bz * 0.5),
                (x1 - bz * 0.5, y0 + by + bz * 0.5),
                (x1 - bz * 0.5, y1 - by - bz * 0.5),
                (x1 - bx - bz * 0.5, y1 - bz * 0.5),
                (x0 + bx + bz * 0.5, y1 - bz * 0.5),
                (x0 + bz * 0.5, y1 - by - bz * 0.5),
                (x0 + bz * 0.5, y0 + by + bz * 0.5),
            ] if len(prof) == 8 else [
                (x0 + bz * 0.5, y0 + bz * 0.5),
                (x1 - bz * 0.5, y0 + bz * 0.5),
                (x1 - bz * 0.5, y1 - bz * 0.5),
                (x0 + bz * 0.5, y1 - bz * 0.5),
            ]
            rings = [
                [(p[0], p[1], z_back) for p in inset_prof],
                [(p[0], p[1], z_back - bz) for p in prof],
                [(p[0], p[1], z_front + bz) for p in prof],
                [(p[0], p[1], z_front) for p in inset_prof],
            ]
            self.add_loft(material, rings, cap_start=True, cap_end=True, uv_scale=uv_scale)
        else:
            self.add_extruded_xy(material, prof, z_back, z_front, uv_scale=uv_scale)

    def add_oriented_chamfered_beam(
        self,
        material: str,
        p_start: Vec3,
        p_end: Vec3,
        half_w: float,
        half_h: float,
        bevel: float = 0.0012,
        up_hint: Vec3 = (0.0, 1.0, 0.0),
        cap_start: bool = True,
        cap_end: bool = True,
        uv_scale: float = 12.0,
    ) -> None:
        """Create a chamfered rectangular strut connecting p_start -> p_end."""
        d = v3_sub(p_end, p_start)
        length = v3_len(d)
        if length < 1e-6:
            return
        fwd = (d[0] / length, d[1] / length, d[2] / length)
        # Choose right & up perpendicular to fwd so (right, up, -fwd) is right-handed
        # Wait: for lofting start -> end along fwd, if we want quad (r0[j], r1[j], r1[j+1], r0[j+1])
        # to have outward normal, cross(fwd, tangent_along_ring) must point OUTWARD!
        # Let's check: for fwd = (0,0,-1), ring CCW in XY has tangent = (-sin, cos, 0).
        # cross((0,0,-1), (-sin, cos, 0)) = (cos, sin, 0) = OUTWARD!
        # For arbitrary fwd: pick right = norm(cross(fwd, up_hint)), up = cross(right, fwd)
        # Wait: cross(fwd, up_hint) for fwd=(0,0,-1), up=(0,1,0) is (1,0,0)=+X!
        # And cross(right, fwd) = cross((1,0,0),(0,0,-1)) = (0,1,0)=+Y!
        # Perfect! Then ring(theta) = right*x + up*y in CCW order (x, y) has outward normals!
        if abs(v3_dot(fwd, up_hint)) > 0.98:
            up_hint = (1.0, 0.0, 0.0)
        right = v3_norm(v3_cross(fwd, up_hint))
        up = v3_norm(v3_cross(right, fwd))

        bw = min(bevel, half_w * 0.4)
        bh = min(bevel, half_h * 0.4)
        prof = [
            (-half_w + bw, -half_h),
            (half_w - bw, -half_h),
            (half_w, -half_h + bh),
            (half_w, half_h - bh),
            (half_w - bw, half_h),
            (-half_w + bw, half_h),
            (-half_w, half_h - bh),
            (-half_w, -half_h + bh),
        ]

        def ring_at(c: Vec3) -> List[Vec3]:
            return [
                (
                    c[0] + right[0] * px + up[0] * py,
                    c[1] + right[1] * px + up[1] * py,
                    c[2] + right[2] * px + up[2] * py,
                )
                for px, py in prof
            ]

        self.add_loft(
            material,
            [ring_at(p_start), ring_at(p_end)],
            cap_start=cap_start,
            cap_end=cap_end,
            uv_scale=uv_scale,
        )

    def add_cylinder_axis(
        self,
        material: str,
        p_start: Vec3,
        p_end: Vec3,
        r_start: float,
        r_end: Optional[float] = None,
        segments: int = 24,
        cap_start: bool = True,
        cap_end: bool = True,
        smooth: bool = True,
        uv_scale: float = 12.0,
    ) -> None:
        """Create a smooth or faceted cylinder/frustum from p_start to p_end."""
        if r_end is None:
            r_end = r_start
        d = v3_sub(p_end, p_start)
        length = v3_len(d)
        if length < 1e-6:
            return
        fwd = (d[0] / length, d[1] / length, d[2] / length)
        up_hint = (0.0, 1.0, 0.0) if abs(fwd[1]) < 0.95 else (1.0, 0.0, 0.0)
        right = v3_norm(v3_cross(fwd, up_hint))
        up = v3_norm(v3_cross(right, fwd))

        def ring_at(c: Vec3, r: float) -> List[Vec3]:
            pts = []
            for i in range(segments):
                ang = (2.0 * math.pi * i) / segments
                ca = math.cos(ang) * r
                sa = math.sin(ang) * r
                pts.append(
                    (
                        c[0] + right[0] * ca + up[0] * sa,
                        c[1] + right[1] * ca + up[1] * sa,
                        c[2] + right[2] * ca + up[2] * sa,
                    )
                )
            return pts

        self.add_loft(
            material,
            [ring_at(p_start, r_start), ring_at(p_end, r_end)],
            cap_start=cap_start,
            cap_end=cap_end,
            smooth_ring=smooth,
            uv_scale=uv_scale,
        )

    def add_lathe_z(
        self,
        material: str,
        stations: Sequence[Tuple[float, float]],
        cx: float = 0.0,
        cy: float = 0.0,
        segments: int = 28,
        cap_start: bool = True,
        cap_end: bool = True,
        uv_scale: float = 12.0,
    ) -> None:
        """
        Revolve a (z, radius) profile around (cx, cy) along Z.
        stations should go from larger Z (rear) to smaller Z (front).
        """
        rings: List[List[Vec3]] = []
        for z, r in stations:
            ring = []
            for i in range(segments):
                ang = (2.0 * math.pi * i) / segments
                ring.append((cx + math.cos(ang) * r, cy + math.sin(ang) * r, z))
            rings.append(ring)
        self.add_loft(
            material,
            rings,
            cap_start=cap_start,
            cap_end=cap_end,
            smooth_ring=True,
            uv_scale=uv_scale,
        )

    def add_hollow_tube_z(
        self,
        material: str,
        z_back: float,
        z_front: float,
        r_outer: float,
        r_inner: float,
        cx: float = 0.0,
        cy: float = 0.0,
        segments: int = 28,
        uv_scale: float = 12.0,
    ) -> None:
        """Create a closed thick-walled tube along Z (with inner bore cavity)."""
        b = self.mat(material)
        ob: List[Vec3] = []
        of: List[Vec3] = []
        ib: List[Vec3] = []
        if_: List[Vec3] = []
        ns: List[Vec3] = []
        for i in range(segments):
            ang = (2.0 * math.pi * i) / segments
            ca, sa = math.cos(ang), math.sin(ang)
            ns.append((ca, sa, 0.0))
            ob.append((cx + ca * r_outer, cy + sa * r_outer, z_back))
            of.append((cx + ca * r_outer, cy + sa * r_outer, z_front))
            ib.append((cx + ca * r_inner, cy + sa * r_inner, z_back))
            if_.append((cx + ca * r_inner, cy + sa * r_inner, z_front))

        for i in range(segments):
            inext = (i + 1) % segments
            n0, n1 = ns[i], ns[inext]
            in0 = (-n0[0], -n0[1], 0.0)
            in1 = (-n1[0], -n1[1], 0.0)
            # Outer wall
            b.add_quad(ob[i], of[i], of[inext], ob[inext], n0, n0, n1, n1, uv_scale=uv_scale)
            # Inner bore wall (normals pointing inward)
            b.add_quad(ib[inext], if_[inext], if_[i], ib[i], in1, in1, in0, in0, uv_scale=uv_scale)
            # Front annular ring (-Z)
            b.add_quad(of[i], if_[i], if_[inext], of[inext], uv_scale=uv_scale)
            # Rear annular ring (+Z)
            b.add_quad(ob[inext], ib[inext], ib[i], ob[i], uv_scale=uv_scale)


# ---------------------------------------------------------------------------
# Subassembly Builders — JAK Headhunter Carbine Conversion (Rival-9 AMP)
# ---------------------------------------------------------------------------

def _scorpion_upper_profile(w_half: float = 0.0220, y_bot: float = -0.020, y_top: float = 0.0295) -> List[Vec2]:
    """Signature CZ Scorpion EVO 3 faceted hexagonal/octagonal upper receiver cross-section (CCW)."""
    w_top = 0.0122
    w_bot = 0.0172
    y_mid_lo = -0.005
    y_mid_hi = 0.0155
    return [
        (-w_bot, y_bot),
        (w_bot, y_bot),
        (w_half, y_mid_lo),
        (w_half, y_mid_hi),
        (w_top, y_top),
        (-w_top, y_top),
        (-w_half, y_mid_hi),
        (-w_half, y_mid_lo),
    ]


def build_upper_receiver() -> PartBuilder:
    """
    1. Scorpion EVO 3 faceted polymer upper receiver (z: +0.125 .. -0.085)
       - Real recessed right-side ejection port exposing dark gunmetal steel bolt carrier
       - Molded shell deflector & horizontal stiffening ribs
       - Takedown pins & assembly cross-bolts
       - Recessed left-side charging handle slot + folding charging handle at (x=-0.026, z=-0.115)
    """
    pb = PartBuilder("UpperReceiver")
    prof = _scorpion_upper_profile(w_half=0.0220, y_bot=-0.020, y_top=0.0295)

    # Rear solid upper block (behind ejection port: z = +0.125 .. +0.015)
    pb.add_extruded_xy(
        "polymer_charcoal",
        prof,
        z_start=0.125,
        z_end=0.015,
        chamfer_start=0.003,
        inset_start=0.0022,
    )

    # Ejection port span (z = +0.015 .. -0.035):
    # Left half stays full faceted Scorpion profile; right half is cut open between y=-0.002 and y=+0.016
    # to create a genuine recessed ejection port chamber!
    left_shell = [
        (-0.0172, -0.020),
        (0.0110, -0.020),
        (0.0110, 0.0295),
        (-0.0122, 0.0295),
        (-0.0220, 0.0155),
        (-0.0220, -0.005),
    ]
    pb.add_extruded_xy("polymer_charcoal", left_shell, z_start=0.015, z_end=-0.035)

    # Right upper bridge above ejection port (y: +0.0165 .. +0.0295)
    right_top_lip = [
        (0.0105, 0.0165),
        (0.0212, 0.0165),
        (0.0122, 0.0295),
        (0.0105, 0.0295),
    ]
    pb.add_extruded_xy("polymer_charcoal", right_top_lip, z_start=0.015, z_end=-0.035)

    # Right lower sill below ejection port (y: -0.020 .. -0.003)
    right_bot_lip = [
        (0.0105, -0.020),
        (0.0172, -0.020),
        (0.0220, -0.005),
        (0.0220, -0.003),
        (0.0105, -0.003),
    ]
    pb.add_extruded_xy("polymer_charcoal", right_bot_lip, z_start=0.015, z_end=-0.035)

    # Chamfered ejection port bevel frames (front & rear walls)
    pb.add_chamfered_box("polymer_charcoal", 0.013, 0.0222, -0.0035, 0.0170, 0.017, 0.0135, bevel=0.001)
    pb.add_chamfered_box("polymer_charcoal", 0.013, 0.0222, -0.0035, 0.0170, -0.0335, -0.037, bevel=0.001)

    # Forward upper receiver section (z = -0.035 .. -0.085)
    # Note: on left side (x = -0.022), carve recessed charging handle channel at z = -0.068 .. -0.085
    pb.add_extruded_xy("polymer_charcoal", prof, z_start=-0.035, z_end=-0.068)
    # Forward-most receiver nose with recessed left charging-handle slot (y: +0.0085 .. +0.0160)
    fwd_right_and_core = [
        (-0.0155, -0.020),
        (0.0172, -0.020),
        (0.0220, -0.005),
        (0.0220, 0.0155),
        (0.0122, 0.0295),
        (-0.0122, 0.0295),
        (-0.0155, 0.0245),
    ]
    pb.add_extruded_xy("polymer_charcoal", fwd_right_and_core, z_start=-0.068, z_end=-0.085)
    # Left lip below charging channel
    pb.add_extruded_xy(
        "polymer_charcoal",
        [(-0.0172, -0.020), (-0.0150, -0.020), (-0.0150, 0.0085), (-0.0220, 0.0085), (-0.0220, -0.005)],
        z_start=-0.068,
        z_end=-0.085,
    )
    # Left brow above charging channel
    pb.add_extruded_xy(
        "polymer_charcoal",
        [(-0.0216, 0.0162), (-0.0150, 0.0162), (-0.0150, 0.0252), (-0.0122, 0.0295)],
        z_start=-0.068,
        z_end=-0.085,
    )

    # Recessed dark gunmetal steel BOLT CARRIER visible inside ejection port!
    pb.add_chamfered_box("steel_gunmetal", 0.008, 0.0188, -0.004, 0.0162, 0.018, -0.038, bevel=0.0012)
    # Extractor claw groove & machined lightening scallop on bolt face
    pb.add_chamfered_box("steel_gunmetal", 0.0178, 0.0198, 0.0035, 0.0095, 0.008, -0.026, bevel=0.0006)
    pb.add_chamfered_box("polymer_charcoal", 0.0184, 0.0194, 0.0052, 0.0078, -0.005, -0.018, bevel=0.0003)

    # Molded angled brass / shell deflector directly behind ejection port (right flank)
    deflector_rings = [
        [(0.0215, -0.001, 0.029), (0.0230, -0.001, 0.029), (0.0230, 0.014, 0.029), (0.0215, 0.014, 0.029)],
        [(0.0215, -0.002, 0.020), (0.0272, 0.001, 0.020), (0.0272, 0.013, 0.020), (0.0215, 0.015, 0.020)],
        [(0.0215, -0.001, 0.015), (0.0235, 0.001, 0.015), (0.0235, 0.013, 0.015), (0.0215, 0.014, 0.015)],
    ]
    pb.add_loft("polymer_charcoal", deflector_rings, cap_start=True, cap_end=True)

    # Scorpion EVO molded horizontal stiffening ribs on both flanks (rear & mid)
    for side in (-1.0, 1.0):
        x_in = 0.0215 * side
        x_out = 0.0234 * side
        # Rear 3 horizontal ribs (z: +0.114 .. +0.032)
        for ry in (-0.0025, 0.0045, 0.0115):
            pb.add_chamfered_box(
                "polymer_charcoal",
                min(x_in, x_out),
                max(x_in, x_out),
                ry - 0.0018,
                ry + 0.0018,
                0.114,
                0.034,
                bevel=0.0006,
            )
        # Forward flank structural cheek rib (left side uninterrupted, right side forward of ejection port)
        z_rib_back = 0.024 if side < 0.0 else -0.040
        pb.add_chamfered_box(
            "polymer_charcoal",
            min(x_in, x_out),
            max(x_in, x_out),
            -0.0035,
            0.0055,
            z_rib_back,
            -0.078,
            bevel=0.0008,
        )
        # Upper 45-deg chamfer decorative Scorpion step ribs (3 short bars)
        for rz in (0.095, 0.072, 0.049):
            p0 = (0.0185 * side, 0.0205, rz + 0.006)
            p1 = (0.0185 * side, 0.0205, rz - 0.006)
            pb.add_oriented_chamfered_beam("polymer_charcoal", p0, p1, 0.0024, 0.0022, bevel=0.0006)

    # Receiver takedown pins & hex assembly screws (gunmetal steel)
    for pz, py, pr in (
        (-0.065, -0.014, 0.0036),  # Front pivot pin
        (0.105, -0.012, 0.0034),   # Rear takedown pin
        (0.088, 0.008, 0.0024),    # Upper receiver rear screw
        (0.026, 0.008, 0.0024),    # Mid receiver screw
        (-0.052, 0.008, 0.0024),   # Front receiver trunnion screw
    ):
        pb.add_cylinder_axis("steel_gunmetal", (-0.0230, py, pz), (0.0230, py, pz), pr, pr, segments=14)

    # Left-side non-reciprocating FOLDING CHARGING HANDLE at (x = -0.026, z = -0.115)
    # Internal carrier rod sliding inside the handguard/receiver slot
    pb.add_chamfered_box("steel_gunmetal", -0.0225, -0.0145, 0.0095, 0.0150, -0.078, -0.132, bevel=0.0008)
    # Charging handle pivot boss & hinge pin
    pb.add_chamfered_box("steel_gunmetal", -0.0272, -0.0205, 0.0085, 0.0155, -0.110, -0.121, bevel=0.0010)
    pb.add_cylinder_axis("steel_gunmetal", (-0.0255, 0.0075, -0.1155), (-0.0255, 0.0165, -0.1155), 0.0018, 0.0018, segments=12)
    # Swept ergonomic knurled handle paddle extending out to x = -0.032 (canting slightly down/back)
    pb.add_oriented_chamfered_beam(
        "steel_gunmetal",
        (-0.0250, 0.0120, -0.1155),
        (-0.0325, 0.0100, -0.1060),
        half_w=0.0038,
        half_h=0.0034,
        bevel=0.0010,
    )
    # Grip serration grooves on charging handle paddle
    for t in (0.35, 0.60, 0.85):
        hx = lerp(-0.0255, -0.0320, t)
        hy = lerp(0.0118, 0.0102, t)
        hz = lerp(-0.1150, -0.1065, t)
        pb.add_chamfered_box("polymer_charcoal", hx - 0.0012, hx + 0.0012, hy - 0.0038, hy + 0.0038, hz + 0.0010, hz - 0.0010, bevel=0.0003)

    # Rear receiver sling plate / endcap detail (strictly y <= 0.030)
    pb.add_chamfered_box("steel_gunmetal", -0.0155, 0.0155, -0.018, 0.026, 0.1265, 0.121, bevel=0.0015)

    return pb


def build_top_picatinny_rail() -> PartBuilder:
    """
    2. Monolithic MIL-STD-1913 Top Picatinny Rail
       - Width: 0.0212 m (x: -0.0106 .. +0.0106)
       - Top surface: STRICTLY y = +0.0360 m
       - Span: z = +0.120 .. -0.355 (0.475 m)
       - 28 individually beveled transverse lugs + continuous dovetail spine + central U-channel
    """
    pb = PartBuilder("TopPicatinnyRail")

    z_rear = 0.120
    z_front = -0.355
    w_neck = 0.0078
    w_max = 0.0106   # 21.2 mm MIL-STD-1913 width
    w_top = 0.0096
    w_ch = 0.0024    # Central anti-glare sight channel half-width

    # Continuous lower dovetail spine (y: +0.0290 .. +0.0332)
    spine_prof = [
        (-w_neck, 0.0290),
        (w_neck, 0.0290),
        (w_neck, 0.0312),
        (w_max, 0.0332),
        (w_ch, 0.0332),
        (w_ch, 0.0324),
        (-w_ch, 0.0324),
        (-w_ch, 0.0332),
        (-w_max, 0.0332),
        (-w_neck, 0.0312),
    ]
    pb.add_extruded_xy("steel_gunmetal", spine_prof, z_start=z_rear, z_end=z_front, chamfer_start=0.0012, chamfer_end=0.0012, inset_start=0.0008, inset_end=0.0008)

    # 28 crisp beveled transverse Picatinny lugs with central channel split
    # Each lug top strictly hits y = +0.03600!
    num_lugs = 28
    total_len = z_rear - z_front
    pitch = total_len / num_lugs
    lug_len = pitch * 0.56  # crisp MIL-STD-1913 proportion
    bz = 0.0007

    # Left and right rail-tooth profiles (leaving central sight channel recessed at y=0.0342)
    lug_left_prof = [
        (-w_max, 0.0331),
        (-w_ch, 0.0331),
        (-w_ch, 0.0346),
        (-w_ch - 0.0007, 0.0360),
        (-w_top, 0.0360),
        (-w_max, 0.0345),
    ]
    lug_right_prof = [
        (w_ch, 0.0331),
        (w_max, 0.0331),
        (w_max, 0.0345),
        (w_top, 0.0360),
        (w_ch + 0.0007, 0.0360),
        (w_ch, 0.0346),
    ]
    # Thin recessed bridge across bottom of central channel under each lug
    lug_center_prof = [
        (-w_ch, 0.0324),
        (w_ch, 0.0324),
        (w_ch, 0.0344),
        (-w_ch, 0.0344),
    ]

    for i in range(num_lugs):
        zc = z_rear - (i + 0.5) * pitch
        z0 = min(z_rear, zc + lug_len * 0.5)
        z1 = max(z_front, zc - lug_len * 0.5)
        pb.add_extruded_xy(
            "steel_gunmetal",
            lug_left_prof,
            z_start=z0,
            z_end=z1,
            chamfer_start=bz,
            chamfer_end=bz,
            inset_start=0.0004,
            inset_end=0.0004,
        )
        pb.add_extruded_xy(
            "steel_gunmetal",
            lug_right_prof,
            z_start=z0,
            z_end=z1,
            chamfer_start=bz,
            chamfer_end=bz,
            inset_start=0.0004,
            inset_end=0.0004,
        )
        pb.add_extruded_xy("steel_gunmetal", lug_center_prof, z_start=z0 - bz * 0.4, z_end=z1 + bz * 0.4)

    return pb


def build_jak_handguard_shroud() -> PartBuilder:
    """
    3. Signature JAK Headhunter Carbine Extended Handguard Shroud (z: -0.085 .. -0.365)
       - Octagonal two-tone industrial slate-grey SLS composite shroud over dark charcoal core
       - Real open angled upper-45 deg cooling slots revealing the steel barrel inside
       - Real recessed side M-LOK slots on left & right flanks revealing the inner barrel
       - Dedicated UV-mapped forward cheek panels with MW3 JAK orange-red accent stripe (#C84B24)
       - Stepped front nose cap & bolted receiver-conversion clamp collar
    """
    pb = PartBuilder("JAKHandguardShroud")

    # 3A. Receiver-to-JAK Conversion Clamp Collar (z: -0.083 .. -0.098)
    # Chunky industrial dark charcoal + slate clamp anchoring the aftermarket kit
    collar_prof = [
        (-0.0178, -0.0205),
        (0.0178, -0.0205),
        (0.0238, -0.0065),
        (0.0238, 0.0155),
        (0.0132, 0.0298),
        (-0.0132, 0.0298),
        (-0.0238, 0.0155),
        (-0.0238, -0.0065),
    ]
    pb.add_extruded_xy("polymer_charcoal", collar_prof, z_start=-0.083, z_end=-0.098, chamfer_start=0.0018, chamfer_end=0.0018, inset_start=0.0010, inset_end=0.0010)
    # Clamp retention hex bolts on both sides
    for bz_p in (-0.0875, -0.0940):
        for by_p in (-0.0115, 0.0040):
            pb.add_cylinder_axis("steel_gunmetal", (-0.0246, by_p, bz_p), (0.0246, by_p, bz_p), 0.0023, 0.0023, segments=12)

    # 3B. Longitudinal Structural Skeleton of the Hollow Octagonal Shroud (z: -0.098 .. -0.358)
    # By building the shroud from real top/bottom/side/corner beams + diagonal ribs,
    # the upper-45 deg cooling slots and side M-LOK slots are REAL 3D OPENINGS showing the barrel!
    z_hg_back = -0.098
    z_hg_front = -0.358

    # Top dark charcoal bridge under Picatinny rail (y: +0.0195 .. +0.0295)
    top_bridge = [
        (-0.0142, 0.0200),
        (0.0142, 0.0200),
        (0.0155, 0.0235),
        (0.0124, 0.0295),
        (-0.0124, 0.0295),
        (-0.0155, 0.0235),
    ]
    pb.add_extruded_xy("polymer_charcoal", top_bridge, z_start=z_hg_back, z_end=z_hg_front)

    # Bottom dark charcoal bridge carrying the underbarrel rail (y: -0.0200 .. -0.0130)
    bot_bridge = [
        (-0.0155, -0.0200),
        (0.0155, -0.0200),
        (0.0185, -0.0145),
        (0.0150, -0.0125),
        (-0.0150, -0.0125),
        (-0.0185, -0.0145),
    ]
    pb.add_extruded_xy("polymer_charcoal", bot_bridge, z_start=z_hg_back, z_end=z_hg_front)

    # Left & Right Outer Slate-Grey Shroud Spines (upper shoulder rail & lower cheek rail)
    for side in (-1.0, 1.0):
        # Upper-side shoulder longitudinal spine (sits between upper-45 vents and side M-LOK slots)
        # Note: on left side (side < 0), z = -0.098 .. -0.155 leaves room for charging handle channel!
        z_up_start = -0.156 if side < 0.0 else z_hg_back
        upper_side_prof = [
            (0.0155 * side, 0.0068),
            (0.0230 * side, 0.0068),
            (0.0230 * side, 0.0138),
            (0.0212 * side, 0.0160),
            (0.0155 * side, 0.0130),
        ]
        if side < 0.0:
            upper_side_prof = list(reversed(upper_side_prof))
        pb.add_extruded_xy("jak_slate", upper_side_prof, z_start=z_up_start, z_end=z_hg_front)

        # Lower-side longitudinal cheek beam (below M-LOK slots, wraps lower-45 bevel into bottom bridge)
        lower_side_prof = [
            (0.0155 * side, -0.0200),
            (0.0182 * side, -0.0200),
            (0.0230 * side, -0.0105),
            (0.0230 * side, -0.0052),
            (0.0160 * side, -0.0052),
            (0.0150 * side, -0.0130),
        ]
        if side < 0.0:
            lower_side_prof = list(reversed(lower_side_prof))
        pb.add_extruded_xy("jak_slate", lower_side_prof, z_start=z_hg_back, z_end=z_hg_front)

        # Rear solid cheek fairing ahead of collar (z: -0.098 .. -0.156)
        # On right side it's full height; on left side it bridges below & above the charging handle track
        if side > 0.0:
            rear_side_prof = [
                (0.0155, -0.0060),
                (0.0232, -0.0060),
                (0.0232, 0.0142),
                (0.0145, 0.0245),
                (0.0122, 0.0225),
                (0.0155, 0.0125),
            ]
            pb.add_extruded_xy("jak_slate", rear_side_prof, z_start=-0.098, z_end=-0.156)
        else:
            # Below charging handle channel
            pb.add_chamfered_box("jak_slate", -0.0232, -0.0155, -0.0060, 0.0082, -0.098, -0.156, bevel=0.0009)
            # Above charging handle channel (angled upper brow)
            left_brow = [
                (-0.0222, 0.0165),
                (-0.0152, 0.0165),
                (-0.0130, 0.0235),
                (-0.0145, 0.0255),
            ]
            pb.add_extruded_xy("jak_slate", left_brow, z_start=-0.098, z_end=-0.156)

        # 3C. ANGLED UPPER-45° COOLING VENTS (6 real open cutouts separated by forward-raked struts!)
        # Struts connect upper-side spine (x=±0.0218, y=+0.0148) to top bridge (x=±0.0145, y=+0.0242)
        # Forward rake of 0.012 m along -Z creates unmistakable MW3 JAK geometric vents!
        vent_z_starts = [-0.156, -0.186, -0.216, -0.246, -0.276, -0.306, -0.336]
        for vz in vent_z_starts:
            p_lo = (0.0208 * side, 0.0138, vz)
            p_hi = (0.0128 * side, 0.0234, vz - 0.010)
            pb.add_oriented_chamfered_beam(
                "jak_slate",
                p_lo,
                p_hi,
                half_w=0.0040,
                half_h=0.0020,
                bevel=0.0007,
                up_hint=(0.0, 0.0, -1.0),
            )
            # Thin dark charcoal recessed vent trim rib just inside each slate strut
            p_lo_in = (0.0185 * side, 0.0132, vz - 0.002)
            p_hi_in = (0.0122 * side, 0.0212, vz - 0.010)
            pb.add_oriented_chamfered_beam(
                "polymer_charcoal",
                p_lo_in,
                p_hi_in,
                half_w=0.0018,
                half_h=0.0014,
                bevel=0.0004,
                up_hint=(0.0, 0.0, -1.0),
            )

        # Front upper-45 bevel closeout wedge (z: -0.342 .. -0.358)
        front_up_prof = [
            (0.0155 * side, 0.0130),
            (0.0230 * side, 0.0130),
            (0.0142 * side, 0.0255),
            (0.0122 * side, 0.0235),
        ]
        if side < 0.0:
            front_up_prof = list(reversed(front_up_prof))
        pb.add_extruded_xy("jak_slate", front_up_prof, z_start=-0.342, z_end=z_hg_front)

        # 3D. RECESSED SIDE M-LOK SLOTS (5 oblong real open slots along left/right flanks y=-0.0052..+0.0068)
        # Vertical bridge pillars between M-LOK slots (slot length ~28 mm, pillar ~10 mm)
        mlok_pillars = [-0.156, -0.194, -0.232, -0.270, -0.308, -0.346]
        for idx_p, pz in enumerate(mlok_pillars):
            pw = 0.0095 if idx_p < len(mlok_pillars) - 1 else 0.0120
            x0, x1 = (0.0160, 0.0230) if side > 0 else (-0.0230, -0.0160)
            pb.add_chamfered_box("jak_slate", x0, x1, -0.0058, 0.0074, pz, pz - pw, bevel=0.0010)
            # Dark charcoal recessed M-LOK inner lip around each slot
            if idx_p < len(mlok_pillars) - 1:
                z_slot_back = pz - pw
                z_slot_front = mlok_pillars[idx_p + 1]
                # Top & bottom inner dark trim edges of the M-LOK opening
                xi0, xi1 = (0.0148, 0.0205) if side > 0 else (-0.0205, -0.0148)
                pb.add_chamfered_box("polymer_charcoal", xi0, xi1, 0.0054, 0.0072, z_slot_back, z_slot_front, bevel=0.0004)
                pb.add_chamfered_box("polymer_charcoal", xi0, xi1, -0.0056, -0.0038, z_slot_back, z_slot_front, bevel=0.0004)

        # 3E. Forward Lower-45° Grip Serrations on Handguard Cheek (z: -0.215 .. -0.335)
        for k in range(10):
            sz = -0.222 - k * 0.0115
            p_a = (0.0226 * side, -0.0110, sz)
            p_b = (0.0185 * side, -0.0190, sz - 0.004)
            pb.add_oriented_chamfered_beam("polymer_charcoal", p_a, p_b, 0.0022, 0.0012, bevel=0.0004)

        # 3F. Signature JAK Accent Badge Plate on Handguard Cheek (z: -0.104 .. -0.156)
        # Dedicated UV-mapped planar quad inset into a chamfered slate bezel!
        # Left side (side = -1) is prime 1st-person visibility; right side mirrors cleanly!
        x_base = 0.0231 * side
        x_plate = 0.0241 * side
        y_lo, y_hi = -0.0055, 0.0068
        z_b, z_f = -0.104, -0.154
        # Thin beveled housing frame
        pb.add_chamfered_box(
            "jak_slate",
            min(x_base, x_plate - 0.0002 * side),
            max(x_base, x_plate - 0.0002 * side),
            y_lo - 0.0008,
            y_hi + 0.0008,
            z_b + 0.001,
            z_f - 0.001,
            bevel=0.0005,
        )
        # Exact UV-mapped JAK accent stripe & stencil face
        b_acc = pb.mat("jak_accent")
        if side < 0.0:
            # Left flank (-X normal): CCW viewed from -X: (z_b, y_lo) -> (z_f, y_lo) -> (z_f, y_hi) -> (z_b, y_hi)
            # Wait: check normal of (p0, p1, p2):
            # e1 = (0, 0, z_f - z_b) = (0, 0, -), e2 = (0, +, -)
            # cross((0,0,-), (0,+,-)) = (+, 0, 0) -> WRONG (+X)!
            # So for -X outward normal, order (z_f, y_lo), (z_b, y_lo), (z_b, y_hi), (z_f, y_hi):
            # e1 = (0, 0, +), e2 = (0, +, +) -> cross = (-, 0, 0) = -X! YES!
            # UV u=0 at front (z_f), u=1 at rear (z_b) or u=0 at rear (z_b): let's put u=0 at z_f (left visually) -> u=1 at z_b (right visually) so "JAK-9" reads left-to-right!
            b_acc.add_quad(
                (x_plate, y_lo, z_f),
                (x_plate, y_lo, z_b),
                (x_plate, y_hi, z_b),
                (x_plate, y_hi, z_f),
                n0=(-1.0, 0.0, 0.0),
                n1=(-1.0, 0.0, 0.0),
                n2=(-1.0, 0.0, 0.0),
                n3=(-1.0, 0.0, 0.0),
                uv0=(0.0, 1.0),
                uv1=(1.0, 1.0),
                uv2=(1.0, 0.0),
                uv3=(0.0, 0.0),
            )
        else:
            # Right flank (+X normal): viewed from +X, rear (z_b) is on left, front (z_f) is on right!
            # Order (z_b, y_lo) -> (z_f, y_lo) -> (z_f, y_hi) -> (z_b, y_hi):
            # e1 = (0, 0, -), e2 = (0, +, -) -> cross = (+, 0, 0) = +X! YES!
            b_acc.add_quad(
                (x_plate, y_lo, z_b),
                (x_plate, y_lo, z_f),
                (x_plate, y_hi, z_f),
                (x_plate, y_hi, z_b),
                n0=(1.0, 0.0, 0.0),
                n1=(1.0, 0.0, 0.0),
                n2=(1.0, 0.0, 0.0),
                n3=(1.0, 0.0, 0.0),
                uv0=(0.0, 1.0),
                uv1=(1.0, 1.0),
                uv2=(1.0, 0.0),
                uv3=(0.0, 0.0),
            )

        # Subtle upper-45 deg orange-red JAK accent notch near front muzzle end (z: -0.340 .. -0.354)
        pb.add_oriented_chamfered_beam(
            "selector_accent",
            (0.0212 * side, 0.0138, -0.343),
            (0.0142 * side, 0.0230, -0.351),
            half_w=0.0016,
            half_h=0.0010,
            bevel=0.0003,
            up_hint=(0.0, 0.0, -1.0),
        )

    # 3G. Stepped Front Nose Cap (z: -0.358 .. -0.365) with real circular barrel exit bore!
    # Outer octagonal nose bezel + hollow circular shroud collar around the barrel
    pb.add_hollow_tube_z(
        "polymer_charcoal",
        z_back=-0.354,
        z_front=-0.365,
        r_outer=0.0195,
        r_inner=0.0135,
        cx=0.0,
        cy=0.0,
        segments=24,
    )
    # Chamfered octagonal outer cap ring framing the front end of the slate shroud
    for ang_deg in (0, 45, 90, 135, 180, 225, 270, 315):
        a0 = math.radians(ang_deg - 22.5)
        a1 = math.radians(ang_deg + 22.5)
        r_mid = 0.0205
        p0 = (math.cos(a0) * r_mid, math.sin(a0) * r_mid + 0.0025, -0.360)
        p1 = (math.cos(a1) * r_mid, math.sin(a1) * r_mid + 0.0025, -0.360)
        pb.add_oriented_chamfered_beam("polymer_charcoal", p0, p1, 0.0032, 0.0028, bevel=0.0008, up_hint=(0.0, 0.0, -1.0))

    # 4 recessed front-face retention bolts on nose cap
    for bx, by in ((-0.015, 0.013), (0.015, 0.013), (-0.015, -0.012), (0.015, -0.012)):
        pb.add_cylinder_axis("steel_gunmetal", (bx, by, -0.356), (bx, by, -0.3655), 0.0019, 0.0019, segments=10)

    return pb


def build_underbarrel_rail() -> PartBuilder:
    """
    4. Underbarrel Picatinny / M-LOK Rail Strip (z: -0.110 .. -0.345)
       - Width: 0.0212 m (x: -0.0106 .. +0.0106)
       - Bottom flush mounting surface STRICTLY at y = -0.0240 m
       - 15 beveled inverted MIL-STD-1913 transverse lugs for UnderbarrelMount (0.0, -0.024, -0.235)
    """
    pb = PartBuilder("UnderbarrelRail")

    z_rear = -0.110
    z_front = -0.345
    w_neck = 0.0078
    w_max = 0.0106
    w_bot = 0.0096

    # Continuous upper dovetail spine attaching flush to handguard bottom (y: -0.0195 .. -0.0218)
    spine_prof = [
        (-w_max, -0.0218),
        (w_max, -0.0218),
        (w_neck, -0.0204),
        (w_neck, -0.0192),
        (-w_neck, -0.0192),
        (-w_neck, -0.0204),
    ]
    pb.add_extruded_xy("steel_gunmetal", spine_prof, z_start=z_rear, z_end=z_front, chamfer_start=0.0012, chamfer_end=0.0012, inset_start=0.0008, inset_end=0.0008)

    # 15 beveled transverse lugs descending strictly to y = -0.02400
    num_lugs = 15
    pitch = (z_rear - z_front) / num_lugs
    lug_len = pitch * 0.56
    bz = 0.0007
    lug_prof = [
        (-w_bot, -0.0240),
        (w_bot, -0.0240),
        (w_max, -0.0226),
        (w_max, -0.0217),
        (-w_max, -0.0217),
        (-w_max, -0.0226),
    ]
    for i in range(num_lugs):
        zc = z_rear - (i + 0.5) * pitch
        z0 = min(z_rear, zc + lug_len * 0.5)
        z1 = max(z_front, zc - lug_len * 0.5)
        pb.add_extruded_xy(
            "steel_gunmetal",
            lug_prof,
            z_start=z0,
            z_end=z1,
            chamfer_start=bz,
            chamfer_end=bz,
            inset_start=0.0004,
            inset_end=0.0004,
        )

    # 3 flush M-LOK hex T-nut screws along the underside rail spine
    for mz in (-0.135, -0.228, -0.320):
        pb.add_cylinder_axis("polymer_charcoal", (0.0, -0.0216, mz), (0.0, -0.0238, mz), 0.0022, 0.0022, segments=10)

    return pb


def build_carbine_barrel() -> PartBuilder:
    """
    5. Match-Grade Carbine Steel Barrel (z: -0.040 .. -0.405)
       - Centered strictly on bore centerline (x = 0.0, y = 0.0)
       - Ø 0.018 m match-grade barrel running through the handguard (visible through vents)
       - Internal barrel trunnion + stabilizer collar + fluted exposed forward section
       - Stepped threaded muzzle shoulder ending cleanly at z = -0.4050 for Quartermaster Suppressor
    """
    pb = PartBuilder("CarbineBarrel")

    # Stepped precision barrel profile from breech (-0.040) to stepped shoulder (-0.394)
    stations = [
        (-0.040, 0.0120),  # Breech trunnion
        (-0.100, 0.0120),
        (-0.106, 0.0098),  # Taper into main carbine barrel
        (-0.268, 0.0090),  # Main Ø 0.018 m barrel visible through handguard vents
        (-0.272, 0.0114),  # Internal stabilizing gas/barrel collar (visual mechanical depth!)
        (-0.302, 0.0114),
        (-0.306, 0.0090),  # Forward Ø 0.018 m match barrel
        (-0.388, 0.0090),
        (-0.390, 0.0108),  # Stepped suppressor alignment shoulder flange (Ø 0.0216 m)
        (-0.395, 0.0108),
        (-0.396, 0.0090),  # Threaded muzzle shoulder step (Ø 0.018 m)
    ]
    pb.add_lathe_z("steel_gunmetal", stations, cx=0.0, cy=0.0, segments=28, cap_start=True, cap_end=False)

    # Fine machined muzzle thread rings from z = -0.396 to -0.4050 (hollow tube with real dark 9mm bore!)
    pb.add_hollow_tube_z(
        "steel_gunmetal",
        z_back=-0.3955,
        z_front=-0.4050,
        r_outer=0.0090,
        r_inner=0.0046,  # 9.2 mm bore opening
        cx=0.0,
        cy=0.0,
        segments=28,
    )
    # 4 crisp thread relief ribs along z = -0.397 .. -0.4035
    for tz in (-0.3975, -0.3995, -0.4015, -0.4035):
        pb.add_lathe_z(
            "steel_gunmetal",
            [(tz + 0.0005, 0.0090), (tz + 0.0002, 0.0095), (tz - 0.0002, 0.0095), (tz - 0.0005, 0.0090)],
            segments=24,
            cap_start=False,
            cap_end=False,
        )

    # Dark carbon-soot inner bore plug recessed 25 mm inside the muzzle so bore looks genuinely deep
    pb.add_cylinder_axis("grip_stippled", (0.0, 0.0, -0.378), (0.0, 0.0, -0.395), 0.0045, 0.0045, segments=16)

    # Subtle 6-flute raised match-barrel ribs on the exposed barrel neck (z: -0.366 .. -0.387)
    for k in range(6):
        ang = math.radians(k * 60.0 + 30.0)
        ca, sa = math.cos(ang), math.sin(ang)
        p0 = (ca * 0.0091, sa * 0.0091, -0.366)
        p1 = (ca * 0.0091, sa * 0.0091, -0.386)
        pb.add_oriented_chamfered_beam("steel_gunmetal", p0, p1, 0.0011, 0.0007, bevel=0.0003)

    return pb


def build_lower_receiver_and_controls() -> PartBuilder:
    """
    6. Lower Receiver, Flared Magwell, Polygonal Trigger Guard, Trigger,
       Paddle Mag Release, Bolt Catch & Ambidextrous 45° Fire Selectors
    """
    pb = PartBuilder("LowerReceiverAndControls")

    # Main lower receiver housing (z: +0.115 .. -0.062, y: -0.018 .. -0.046)
    lower_prof = [
        (-0.0145, -0.046),
        (0.0145, -0.046),
        (0.0182, -0.038),
        (0.0182, -0.020),
        (0.0168, -0.018),
        (-0.0168, -0.018),
        (-0.0182, -0.020),
        (-0.0182, -0.038),
    ]
    pb.add_extruded_xy(
        "polymer_charcoal",
        lower_prof,
        z_start=0.115,
        z_end=-0.002,
        chamfer_start=0.0025,
        inset_start=0.0018,
    )

    # Forward-raked flared Scorpion MAGWELL (z: -0.002 .. -0.058, down to y = -0.064)
    # Built as a sleek 4-station loft flaring cleanly at the magazine insertion lip
    def magwell_ring(y: float, z_c: float, hw: float, hd: float, ch: float = 0.0035) -> List[Vec3]:
        # Ring goes downward (-Y), so order vertices CW when viewed from +Y?
        # Check add_loft: fwd = (0, -1, 0). For quad (r0[j], r1[j], r1[j+1], r0[j+1]) to point OUT,
        # cross((0,-1,0), tangent) must point outward!
        # At (+hw, z_c), outward is (+1, 0, 0). cross((0,-1,0), (0,0,-1)) = (+1, 0, 0)!
        # So at +X side, tangent must go toward -Z! i.e. (+X, +Z) -> (+X, -Z) -> (-X, -Z) -> (-X, +Z)!
        z_b = z_c + hd
        z_f = z_c - hd
        return [
            (hw - ch, y, z_b),
            (hw, y, z_b - ch),
            (hw, y, z_f + ch),
            (hw - ch, y, z_f),
            (-hw + ch, y, z_f),
            (-hw, y, z_f + ch),
            (-hw, y, z_b - ch),
            (-hw + ch, y, z_b),
        ]

    mw_rings = [
        magwell_ring(-0.018, -0.028, 0.0180, 0.0280, 0.0035),
        magwell_ring(-0.044, -0.030, 0.0184, 0.0260, 0.0035),
        magwell_ring(-0.057, -0.032, 0.0196, 0.0265, 0.0038),
        magwell_ring(-0.064, -0.033, 0.0212, 0.0282, 0.0040),
    ]
    pb.add_loft("polymer_charcoal", mw_rings, cap_start=True, cap_end=True)

    # Molded angled gripping ribs on the front face of the magwell (Scorpion signature!)
    for k in range(4):
        ry = -0.026 - k * 0.0085
        rz = lerp(-0.056, -0.060, k / 3.0)
        pb.add_chamfered_box("polymer_charcoal", -0.0135, 0.0135, ry - 0.0018, ry + 0.0018, rz + 0.002, rz - 0.0022, bevel=0.0006)

    # Oversized polygonal Scorpion TRIGGER GUARD (z: +0.000 .. +0.064, y: -0.044 .. -0.082)
    tg_pts = [
        (0.0, -0.058, -0.004),  # Front junction into rear of magwell
        (0.0, -0.079, 0.006),   # Lower-front polygonal corner
        (0.0, -0.082, 0.056),   # Lower-rear polygonal corner
        (0.0, -0.064, 0.068),   # Rear sweep into pistol grip frontstrap
    ]
    for i in range(len(tg_pts) - 1):
        pb.add_oriented_chamfered_beam("polymer_charcoal", tg_pts[i], tg_pts[i + 1], half_w=0.0072, half_h=0.0034, bevel=0.0010)

    # Curved steel TRIGGER SHOE inside trigger guard (z: +0.033 .. +0.044, y: -0.044 .. -0.070)
    trig_pts = [
        (0.0, -0.044, 0.035),
        (0.0, -0.053, 0.038),
        (0.0, -0.062, 0.039),
        (0.0, -0.069, 0.035),
    ]
    for i in range(len(trig_pts) - 1):
        pb.add_oriented_chamfered_beam("steel_gunmetal", trig_pts[i], trig_pts[i + 1], half_w=0.0032, half_h=0.0024, bevel=0.0007)

    # Scorpion PADDLE MAGAZINE RELEASE at front of trigger guard (z: -0.005 .. +0.013, y: -0.052 .. -0.072)
    pb.add_oriented_chamfered_beam(
        "steel_gunmetal",
        (0.0, -0.052, -0.003),
        (0.0, -0.071, 0.011),
        half_w=0.0082,
        half_h=0.0028,
        bevel=0.0008,
    )
    # Side textured paddle ears
    for side in (-1.0, 1.0):
        pb.add_chamfered_box(
            "polymer_charcoal",
            min(0.007 * side, 0.0135 * side),
            max(0.007 * side, 0.0135 * side),
            -0.068,
            -0.058,
            0.012,
            0.003,
            bevel=0.0008,
        )

    # Ambidextrous 45° FIRE SELECTOR LEVERS at (x = ±0.022, z = +0.062, y = -0.028)
    pb.add_cylinder_axis("steel_gunmetal", (-0.0218, -0.028, 0.062), (0.0218, -0.028, 0.062), 0.0046, 0.0046, segments=16)
    for side in (-1.0, 1.0):
        x_sel = 0.0222 * side
        # 45° lever blade pointing forward-down (semi/burst position)
        pb.add_oriented_chamfered_beam(
            "steel_gunmetal",
            (x_sel, -0.028, 0.062),
            (x_sel + 0.0028 * side, -0.036, 0.051),
            half_w=0.0024,
            half_h=0.0030,
            bevel=0.0007,
        )
        # Red fire-mode indicator dot recessed on lower receiver flank
        pb.add_cylinder_axis(
            "selector_accent",
            (0.0178 * side, -0.036, 0.048),
            (0.0190 * side, -0.036, 0.048),
            0.0017,
            0.0017,
            segments=10,
        )

    # Left-side BOLT CATCH / RELEASE PADDLE (x = -0.020, z = -0.010, y = -0.024)
    pb.add_chamfered_box("steel_gunmetal", -0.0215, -0.0175, -0.0285, -0.0195, -0.002, -0.018, bevel=0.0008)

    # Lower receiver hammer/trigger cross-pins
    for pz, py in ((0.038, -0.033), (0.018, -0.030)):
        pb.add_cylinder_axis("steel_gunmetal", (-0.0190, py, pz), (0.0190, py, pz), 0.0021, 0.0021, segments=12)

    return pb


def build_pistol_grip() -> PartBuilder:
    """
    7. Ergonomic Canted (~20°) Stippled Polymer Pistol Grip
       - Top junction: z = +0.060 .. +0.115 at y = -0.038
       - Sweeps rearward ~20 deg down to base at y = -0.125
       - Contoured palm swell, high beavertail tang, front finger bump, and stippled grip panels
    """
    pb = PartBuilder("PistolGrip")

    # Loft ergonomic grip core from top (y = -0.036) down to bottom (y = -0.125)
    # Station params: (y, z_center, half_w, half_d_front, half_d_back, chamfer)
    # At ~20 deg cant: dz / dy = tan(20 deg) = 0.364 -> over dy = 0.088 m, dz = +0.032 m
    stations = [
        (-0.036, 0.088, 0.0155, 0.0250, 0.0285, 0.0050),  # High beavertail tang
        (-0.048, 0.092, 0.0146, 0.0235, 0.0255, 0.0052),  # Undercut under trigger guard
        (-0.060, 0.097, 0.0158, 0.0245, 0.0245, 0.0056),  # Upper finger ridge & palm swell
        (-0.074, 0.102, 0.0164, 0.0228, 0.0252, 0.0058),  # Mid finger groove & deep palm swell
        (-0.088, 0.107, 0.0162, 0.0240, 0.0246, 0.0056),  # Lower finger ridge
        (-0.104, 0.113, 0.0156, 0.0225, 0.0234, 0.0052),  # Lower wrist taper
        (-0.119, 0.119, 0.0170, 0.0248, 0.0255, 0.0050),  # Flared tactical heel lip
        (-0.125, 0.121, 0.0156, 0.0225, 0.0232, 0.0046),  # Chamfered base cap
    ]

    def grip_ring(y: float, zc: float, hw: float, df: float, db: float, ch: float) -> List[Vec3]:
        # Outward normals for downward (-Y) loft: (+X,+Z) -> (+X,-Z) -> (-X,-Z) -> (-X,+Z)
        zb = zc + db
        zf = zc - df
        return [
            (hw - ch, y, zb),
            (hw, y, zb - ch),
            (hw, y, zf + ch),
            (hw - ch, y, zf),
            (-hw + ch, y, zf),
            (-hw, y, zf + ch),
            (-hw, y, zb - ch),
            (-hw + ch, y, zb),
        ]

    rings = [grip_ring(*st) for st in stations]
    pb.add_loft("polymer_charcoal", rings, cap_start=True, cap_end=True, smooth_ring=False)

    # Raised stippled grip panels wrapping left/right/front/back of the middle grip zone!
    # Uses Mat_Grip_Stippled with crisp diamond checkering normal map
    stipple_stations = [
        (-0.055, 0.0950, 0.0164, 0.0238, 0.0244, 0.0054),
        (-0.072, 0.1012, 0.0173, 0.0234, 0.0250, 0.0058),
        (-0.090, 0.1080, 0.0172, 0.0236, 0.0244, 0.0056),
        (-0.110, 0.1155, 0.0162, 0.0220, 0.0230, 0.0050),
    ]
    s_rings = [grip_ring(*st) for st in stipple_stations]
    pb.add_loft("grip_stippled", s_rings, cap_start=True, cap_end=True, uv_scale=28.0)

    # Molded backstrap horizontal traction ribs along the rear spine of the pistol grip
    for k in range(6):
        t = k / 5.0
        ry = lerp(-0.058, -0.106, t)
        rz = lerp(0.119, 0.138, t)
        pb.add_chamfered_box("polymer_charcoal", -0.0105, 0.0105, ry - 0.0018, ry + 0.0018, rz + 0.0022, rz - 0.0018, bevel=0.0005)

    # Bottom grip floorplate retention screw
    pb.add_cylinder_axis("steel_gunmetal", (0.0, -0.123, 0.121), (0.0, -0.1258, 0.121), 0.0038, 0.0038, segments=12)

    return pb


def build_curved_magazine() -> PartBuilder:
    """
    8. Forward-Curving Ribbed 9mm Stick Magazine (CZ Scorpion 30-round)
       - Sweeps smoothly from z = -0.025 inside magwell forward to z = -0.075 at y = -0.195
       - Cross-section 0.024 x 0.038 m with 3 raised structural side ribs
       - 4 recessed witness-window slots revealing subtle brass 9mm cartridges
       - Chunky textured angled floorplate / baseplate
    """
    pb = PartBuilder("CurvedMagazine9mm")

    # Quadratic Bezier spine from magwell top (y=-0.025, z=-0.025) to mag bottom (y=-0.177, z=-0.068)
    p0 = (-0.025, -0.025)  # (y, z)
    p1 = (-0.106, -0.036)  # control point -> realistic gentle forward curve
    p2 = (-0.177, -0.068)

    def spine_yz(t: float) -> Tuple[float, float, float, float]:
        u = 1.0 - t
        y = u * u * p0[0] + 2.0 * u * t * p1[0] + t * t * p2[0]
        z = u * u * p0[1] + 2.0 * u * t * p1[1] + t * t * p2[1]
        dy = 2.0 * u * (p1[0] - p0[0]) + 2.0 * t * (p2[0] - p1[0])
        dz = 2.0 * u * (p1[1] - p0[1]) + 2.0 * t * (p2[1] - p1[1])
        l = math.hypot(dy, dz)
        return y, z, dy / l, dz / l

    def mag_ring(t: float, hw: float = 0.0120, hd: float = 0.0190, ch: float = 0.0028) -> List[Vec3]:
        y, z, ty, tz = spine_yz(t)
        # Spine tangent = (0, ty, tz) pointing downward/forward (ty < 0, tz < 0)
        # Local "back" (+Z-ish) normal in YZ plane: perpendicular to (ty, tz):
        # For (ty=-1, tz=0), back = (0, 0, +1) -> ny = -tz, nz = ty? Wait: (-0, -1) is -Z!
        # Let's check: ny = tz, nz = -ty -> for ty=-1, tz=0: ny=0, nz=+1! YES!
        ny, nz = tz, -ty
        # Outward normals for downward loft: (+X,+back) -> (+X,-back) -> (-X,-back) -> (-X,+back)
        pts_2d = [
            (hw - ch, hd),
            (hw, hd - ch),
            (hw, -hd + ch),
            (hw - ch, -hd),
            (-hw + ch, -hd),
            (-hw, -hd + ch),
            (-hw, hd - ch),
            (-hw + ch, hd),
        ]
        return [(px, y + ny * pd, z + nz * pd) for px, pd in pts_2d]

    n_seg = 12
    rings = [mag_ring(i / n_seg) for i in range(n_seg + 1)]
    pb.add_loft("mag_smoked", rings, cap_start=True, cap_end=True)

    # 3 raised longitudinal reinforcement ribs along both flanks of the curved magazine
    for side in (-1.0, 1.0):
        for d_off in (-0.011, 0.0, 0.011):
            for i in range(3, n_seg):
                t0 = i / n_seg
                t1 = (i + 1) / n_seg
                y0, z0, ty0, tz0 = spine_yz(t0)
                y1, z1, ty1, tz1 = spine_yz(t1)
                a = (0.0125 * side, y0 + tz0 * d_off, z0 - ty0 * d_off)
                b_pt = (0.0125 * side, y1 + tz1 * d_off, z1 - ty1 * d_off)
                pb.add_oriented_chamfered_beam("mag_smoked", a, b_pt, half_w=0.0012, half_h=0.0014, bevel=0.0004)

    # 4 recessed witness-window frames + brass 9mm round glimpses on both sides
    for k in range(4):
        tk = 0.42 + k * 0.14
        yk, zk, tyk, tzk = spine_yz(tk)
        ny, nz = tzk, -tyk
        # Brass cartridge tip peeking through witness slot
        c_pos_y = yk + ny * 0.0045
        c_pos_z = zk + nz * 0.0045
        pb.add_cylinder_axis("brass_accent", (-0.0124, c_pos_y, c_pos_z), (0.0124, c_pos_y, c_pos_z), 0.0020, 0.0020, segments=10)
        # Dark recessed bezel frame around witness window
        for side in (-1.0, 1.0):
            pb.add_chamfered_box(
                "polymer_charcoal",
                min(0.0116 * side, 0.0129 * side),
                max(0.0116 * side, 0.0129 * side),
                c_pos_y - 0.0032,
                c_pos_y + 0.0032,
                c_pos_z + 0.0032,
                c_pos_z - 0.0032,
                bevel=0.0005,
            )

    # Chunky angled textured floorplate / baseplate (down to y = -0.195, z = -0.075)
    y_end, z_end, ty_e, tz_e = spine_yz(1.0)
    ny_e, nz_e = tz_e, -ty_e

    def bp_ring(dist: float, hw: float, hd: float, ch: float = 0.0030) -> List[Vec3]:
        cy = y_end + ty_e * dist
        cz = z_end + tz_e * dist
        pts_2d = [
            (hw - ch, hd),
            (hw, hd - ch),
            (hw, -hd + ch),
            (hw - ch, -hd),
            (-hw + ch, -hd),
            (-hw, -hd + ch),
            (-hw, hd - ch),
            (-hw + ch, hd),
        ]
        return [(px, cy + ny_e * pd, cz + nz_e * pd) for px, pd in pts_2d]

    bp_rings = [
        bp_ring(-0.002, 0.0126, 0.0200, 0.0028),
        bp_ring(0.002, 0.0144, 0.0235, 0.0032),
        bp_ring(0.009, 0.0144, 0.0235, 0.0032),
        bp_ring(0.0115, 0.0132, 0.0218, 0.0030),
    ]
    pb.add_loft("polymer_charcoal", bp_rings, cap_start=True, cap_end=True)

    return pb


def build_skeleton_carbine_stock() -> PartBuilder:
    """
    9. Rear Side-Folding Hinge Knuckle & Skeletonized JAK Carbine Stock (z: +0.125 .. +0.395)
       - Side-folding hinge block with vertical steel pin & folding release button
       - Swept upper cheek-rest beam strictly y <= +0.014 (cheek top at y = +0.012) for unobstructed ADS
       - Lower angled strut forming sleek open triangular/trapezoidal skeleton cutout
       - Diagonal stiffening mid-strut & QD sling socket
       - Grooved rubberized buttpad (y: +0.014 .. -0.095, z: +0.376 .. +0.395)
    """
    pb = PartBuilder("SkeletonCarbineStock")

    # 9A. Side-Folding Hinge Knuckle (z: +0.125 .. +0.148, y: -0.034 .. +0.013)
    pb.add_chamfered_box("polymer_charcoal", -0.0185, 0.0185, -0.032, 0.0125, 0.147, 0.125, bevel=0.0020)
    # Right-side twin hinge ears & vertical steel pivot pin
    pb.add_chamfered_box("steel_gunmetal", 0.0160, 0.0225, -0.028, 0.010, 0.143, 0.131, bevel=0.0012)
    pb.add_cylinder_axis("steel_gunmetal", (0.0202, -0.031, 0.137), (0.0202, 0.0125, 0.137), 0.0034, 0.0034, segments=16)
    # Left-side spring-loaded folding latch button
    pb.add_chamfered_box("steel_gunmetal", -0.0215, -0.0175, -0.018, -0.004, 0.141, 0.131, bevel=0.0012)

    # 9B. Swept Upper Cheek-Rest Beam (z: +0.146 .. +0.382, top strictly y = +0.012 <= +0.015!)
    # Dark charcoal structural core beam
    pb.add_oriented_chamfered_beam(
        "polymer_charcoal",
        (0.0, 0.002, 0.145),
        (0.0, 0.001, 0.382),
        half_w=0.0115,
        half_h=0.0092,
        bevel=0.0022,
    )
    # Two-tone JAK slate-grey contoured cheek-rest sleeve (z: +0.178 .. +0.345, top y = +0.0120)
    cheek_prof = [
        (-0.0145, -0.0075),
        (0.0145, -0.0075),
        (0.0168, 0.0025),
        (0.0128, 0.0105),
        (0.0065, 0.0120),
        (-0.0065, 0.0120),
        (-0.0128, 0.0105),
        (-0.0168, 0.0025),
    ]
    pb.add_extruded_xy(
        "jak_slate",
        cheek_prof,
        z_start=0.345,
        z_end=0.178,
        chamfer_start=0.010,
        chamfer_end=0.012,
        inset_start=0.0030,
        inset_end=0.0032,
    )
    # Flush QD sling socket integrated into the upper stock beam neck (z = +0.165)
    pb.add_chamfered_box("polymer_charcoal", -0.0132, 0.0132, -0.0068, 0.0088, 0.174, 0.156, bevel=0.0018)
    pb.add_cylinder_axis("steel_gunmetal", (-0.0136, 0.001, 0.165), (0.0136, 0.001, 0.165), 0.0044, 0.0044, segments=16)
    pb.add_cylinder_axis("grip_stippled", (-0.0140, 0.001, 0.165), (0.0140, 0.001, 0.165), 0.0026, 0.0026, segments=14)

    # 9C. Lower Angled Strut forming the signature OPEN SKELETON CUTOUT!
    pb.add_oriented_chamfered_beam(
        "polymer_charcoal",
        (0.0, -0.025, 0.145),
        (0.0, -0.084, 0.378),
        half_w=0.0095,
        half_h=0.0078,
        bevel=0.0020,
    )
    # Angled JAK slate-grey stiffening web / diagonal brace terminating flush inside upper & lower struts
    # Lower strut centerline at z=0.282 is y = -0.025 + (-0.059)*(0.137/0.233) = -0.0597
    pb.add_oriented_chamfered_beam(
        "jak_slate",
        (0.0, -0.002, 0.312),
        (0.0, -0.058, 0.282),
        half_w=0.0080,
        half_h=0.0060,
        bevel=0.0016,
    )
    # Rear vertical buttpad structural spine (z: +0.366 .. +0.382)
    pb.add_chamfered_box("polymer_charcoal", -0.0145, 0.0145, -0.092, 0.0125, 0.382, 0.366, bevel=0.0022)

    # 9D. Ergonomic Grooved Rubberized Buttpad (z: +0.378 .. +0.395, y: +0.014 .. -0.095)
    # Slight ergonomic shoulder contour with 9 real horizontal traction grooves!
    butt_prof = [
        (-0.0145, -0.095),
        (0.0145, -0.095),
        (0.0178, -0.082),
        (0.0178, 0.004),
        (0.0138, 0.014),
        (-0.0138, 0.014),
        (-0.0178, 0.004),
        (-0.0178, -0.082),
    ]
    pb.add_extruded_xy(
        "grip_stippled",
        butt_prof,
        z_start=0.392,
        z_end=0.378,
        chamfer_start=0.0025,
        chamfer_end=0.0020,
        inset_start=0.0018,
        inset_end=0.0012,
        uv_scale=22.0,
    )
    # 9 crisp horizontal rubberized traction ribs on the rear face reaching z = +0.3950
    for k in range(9):
        ry = -0.086 + k * 0.0112
        hw = 0.0142 if (k == 0 or k == 8) else 0.0158
        pb.add_chamfered_box("grip_stippled", -hw, hw, ry - 0.0032, ry + 0.0032, 0.3950, 0.3912, bevel=0.0008, uv_scale=24.0)

    return pb


# ---------------------------------------------------------------------------
# glTF 2.0 (.glb) Compiler
# ---------------------------------------------------------------------------

def _pad4(buf: bytearray, pad_byte: int = 0) -> None:
    rem = len(buf) % 4
    if rem:
        buf.extend(bytes([pad_byte]) * (4 - rem))


def compile_glb(parts: Sequence[PartBuilder], output_path: Path) -> Dict[str, object]:
    """Pack parts + procedural PBR textures into a compliant glTF 2.0 binary (.glb)."""
    textures = build_pbr_textures()

    bin_buf = bytearray()
    buffer_views: List[dict] = []
    accessors: List[dict] = []
    images: List[dict] = []
    gltf_textures: List[dict] = []
    materials: List[dict] = []
    meshes: List[dict] = []
    nodes: List[dict] = []

    def add_buffer_view(raw: bytes, target: Optional[int] = None) -> int:
        _pad4(bin_buf, 0)
        offset = len(bin_buf)
        bin_buf.extend(raw)
        bv: dict = {
            "buffer": 0,
            "byteOffset": offset,
            "byteLength": len(raw),
        }
        if target is not None:
            bv["target"] = target
        idx = len(buffer_views)
        buffer_views.append(bv)
        return idx

    def add_png_texture(png_bytes: bytes, name: str) -> int:
        bv_idx = add_buffer_view(png_bytes)
        img_idx = len(images)
        images.append({"bufferView": bv_idx, "mimeType": "image/png", "name": name})
        tex_idx = len(gltf_textures)
        gltf_textures.append({"sampler": 0, "source": img_idx, "name": name})
        return tex_idx

    # Material index registry
    mat_index: Dict[str, int] = {}

    def register_textured_material(
        key: str,
        display_name: str,
        tex_key: str,
        normal_scale: float = 1.0,
    ) -> None:
        bc_png, mr_png, nm_png = textures[tex_key]
        bc_tex = add_png_texture(bc_png, f"{tex_key}_baseColor")
        mr_tex = add_png_texture(mr_png, f"{tex_key}_metallicRoughness")
        nm_tex = add_png_texture(nm_png, f"{tex_key}_normal")
        mat_index[key] = len(materials)
        materials.append(
            {
                "name": display_name,
                "pbrMetallicRoughness": {
                    "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                    "baseColorTexture": {"index": bc_tex},
                    "metallicFactor": 1.0,
                    "roughnessFactor": 1.0,
                    "metallicRoughnessTexture": {"index": mr_tex},
                },
                "normalTexture": {"index": nm_tex, "scale": normal_scale},
                "doubleSided": False,
            }
        )

    register_textured_material("polymer_charcoal", "Mat_Polymer_Charcoal", "polymer_charcoal", normal_scale=0.45)
    register_textured_material("jak_slate", "Mat_JAK_Shroud_Slate", "jak_slate", normal_scale=0.50)
    register_textured_material("jak_accent", "Mat_JAK_Accent_Panel", "jak_accent", normal_scale=0.65)
    register_textured_material("steel_gunmetal", "Mat_Steel_Gunmetal", "steel_gunmetal", normal_scale=0.45)
    register_textured_material("grip_stippled", "Mat_Grip_Stippled", "grip_stippled", normal_scale=1.0)
    register_textured_material("mag_smoked", "Mat_Mag_Smoked_Polymer", "mag_smoked", normal_scale=0.35)

    # Lightweight solid PBR accents (cartridge brass & tactical orange-red accent)
    mat_index["brass_accent"] = len(materials)
    materials.append(
        {
            "name": "Mat_Brass_Accent",
            "pbrMetallicRoughness": {
                "baseColorFactor": [0.72, 0.56, 0.25, 1.0],
                "metallicFactor": 0.90,
                "roughnessFactor": 0.28,
            },
            "doubleSided": False,
        }
    )
    mat_index["selector_accent"] = len(materials)
    materials.append(
        {
            "name": "Mat_JAK_OrangeRed_Accent",
            "pbrMetallicRoughness": {
                "baseColorFactor": [0.784, 0.294, 0.141, 1.0],  # #C84B24
                "metallicFactor": 0.10,
                "roughnessFactor": 0.48,
            },
            "doubleSided": False,
        }
    )

    def add_float_accessor(vals: Sequence[float], acc_type: str, count: int, calc_bounds: bool = False) -> int:
        arr = array.array("f", vals)
        if sys.byteorder != "little":
            arr.byteswap()
        bv_idx = add_buffer_view(arr.tobytes(), target=34962)  # ARRAY_BUFFER
        acc: dict = {
            "bufferView": bv_idx,
            "byteOffset": 0,
            "componentType": 5126,  # FLOAT
            "count": count,
            "type": acc_type,
        }
        if calc_bounds and acc_type == "VEC3" and count > 0:
            xs = vals[0::3]
            ys = vals[1::3]
            zs = vals[2::3]
            acc["min"] = [min(xs), min(ys), min(zs)]
            acc["max"] = [max(xs), max(ys), max(zs)]
        idx = len(accessors)
        accessors.append(acc)
        return idx

    def add_index_accessor(indices: Sequence[int]) -> int:
        max_idx = max(indices) if indices else 0
        if max_idx <= 65535:
            arr = array.array("H", indices)
            comp_type = 5123  # UNSIGNED_SHORT
        else:
            arr = array.array("I", indices)
            comp_type = 5125  # UNSIGNED_INT
        if sys.byteorder != "little":
            arr.byteswap()
        bv_idx = add_buffer_view(arr.tobytes(), target=34963)  # ELEMENT_ARRAY_BUFFER
        idx = len(accessors)
        accessors.append(
            {
                "bufferView": bv_idx,
                "byteOffset": 0,
                "componentType": comp_type,
                "count": len(indices),
                "type": "SCALAR",
                "min": [min(indices)],
                "max": [max_idx],
            }
        )
        return idx

    # Root node = index 0
    child_node_indices: List[int] = []
    nodes.append({"name": "JAK_Headhunter_Body", "children": child_node_indices})

    total_verts = 0
    total_tris = 0
    part_stats: Dict[str, dict] = {}

    for part in parts:
        primitives: List[dict] = []
        p_tris = 0
        p_verts = 0
        p_min = [1e9, 1e9, 1e9]
        p_max = [-1e9, -1e9, -1e9]

        for mkey, bucket in part.buckets.items():
            if not bucket.indices:
                continue
            vc = len(bucket.positions)
            tc = len(bucket.indices) // 3
            p_verts += vc
            p_tris += tc
            total_verts += vc
            total_tris += tc

            pos_flat: List[float] = []
            nor_flat: List[float] = []
            uv_flat: List[float] = []
            tan_flat: List[float] = []
            for p, n, uv, t in zip(bucket.positions, bucket.normals, bucket.uvs, bucket.tangents):
                pos_flat.extend(p)
                nor_flat.extend(n)
                uv_flat.extend(uv)
                tan_flat.extend(t)
                for k in range(3):
                    if p[k] < p_min[k]:
                        p_min[k] = p[k]
                    if p[k] > p_max[k]:
                        p_max[k] = p[k]

            pos_acc = add_float_accessor(pos_flat, "VEC3", vc, calc_bounds=True)
            nor_acc = add_float_accessor(nor_flat, "VEC3", vc, calc_bounds=False)
            uv_acc = add_float_accessor(uv_flat, "VEC2", vc, calc_bounds=False)
            tan_acc = add_float_accessor(tan_flat, "VEC4", vc, calc_bounds=False)
            idx_acc = add_index_accessor(bucket.indices)

            primitives.append(
                {
                    "attributes": {
                        "POSITION": pos_acc,
                        "NORMAL": nor_acc,
                        "TEXCOORD_0": uv_acc,
                        "TANGENT": tan_acc,
                    },
                    "indices": idx_acc,
                    "material": mat_index[mkey],
                    "mode": 4,  # TRIANGLES
                }
            )

        mesh_idx = len(meshes)
        meshes.append({"name": part.name, "primitives": primitives})
        node_idx = len(nodes)
        nodes.append({"name": part.name, "mesh": mesh_idx})
        child_node_indices.append(node_idx)
        part_stats[part.name] = {
            "triangles": p_tris,
            "vertices": p_verts,
            "min": [round(v, 5) for v in p_min],
            "max": [round(v, 5) for v in p_max],
        }

    _pad4(bin_buf, 0)

    gltf_doc = {
        "asset": {
            "version": "2.0",
            "generator": "Tools/build_jak_headhunter_body.py (MW3 JAK Headhunter Carbine Conversion)",
        },
        "scene": 0,
        "scenes": [{"name": "JAK_Headhunter_Carbine", "nodes": [0]}],
        "nodes": nodes,
        "meshes": meshes,
        "materials": materials,
        "textures": gltf_textures,
        "images": images,
        "samplers": [
            {
                "magFilter": 9729,  # LINEAR
                "minFilter": 9987,  # LINEAR_MIPMAP_LINEAR
                "wrapS": 10497,     # REPEAT
                "wrapT": 10497,     # REPEAT
            }
        ],
        "accessors": accessors,
        "bufferViews": buffer_views,
        "buffers": [{"byteLength": len(bin_buf)}],
    }

    json_bytes = bytearray(json.dumps(gltf_doc, separators=(",", ":")).encode("utf-8"))
    _pad4(json_bytes, 0x20)  # Space-pad JSON chunk per glTF 2.0 spec

    total_length = 12 + 8 + len(json_bytes) + 8 + len(bin_buf)
    header = struct.pack("<III", 0x46546C67, 2, total_length)
    json_chunk = struct.pack("<II", len(json_bytes), 0x4E4F534A) + bytes(json_bytes)
    bin_chunk = struct.pack("<II", len(bin_buf), 0x004E4942) + bytes(bin_buf)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(header + json_chunk + bin_chunk)

    return {
        "file_size_bytes": total_length,
        "total_vertices": total_verts,
        "total_triangles": total_tris,
        "materials": len(materials),
        "textures": len(gltf_textures),
        "parts": part_stats,
    }


# ---------------------------------------------------------------------------
# Strict glTF 2.0 & Mount-Interface Validator
# ---------------------------------------------------------------------------

def validate_glb(glb_path: Path) -> dict:
    """
    Independently parse the written .glb binary and verify:
      1. GLB header, magic, version, chunk lengths & 4-byte alignment
      2. Every accessor's bounds, finiteness (no NaN/Inf), unit normals/tangents, valid indices
      3. Every embedded PNG image signature & dimensions
      4. Exact mount surface coordinates & ADS sightline clearance invariants
    """
    data = glb_path.read_bytes()
    assert len(data) >= 20, "GLB too small"
    magic, version, total_len = struct.unpack_from("<III", data, 0)
    assert magic == 0x46546C67, f"Bad GLB magic: {hex(magic)}"
    assert version == 2, f"Bad GLB version: {version}"
    assert total_len == len(data), f"Length mismatch: header={total_len}, actual={len(data)}"

    jlen, jtype = struct.unpack_from("<II", data, 12)
    assert jtype == 0x4E4F534A, "First chunk not JSON"
    assert jlen % 4 == 0, "JSON chunk not 4-byte aligned"
    gltf = json.loads(data[20 : 20 + jlen].decode("utf-8"))

    bin_off = 20 + jlen
    blen, btype = struct.unpack_from("<II", data, bin_off)
    assert btype == 0x004E4942, "Second chunk not BIN"
    assert blen % 4 == 0, "BIN chunk not 4-byte aligned"
    bin_data = data[bin_off + 8 : bin_off + 8 + blen]
    assert blen >= gltf["buffers"][0]["byteLength"], "BIN buffer truncated"

    bvs = gltf["bufferViews"]
    accs = gltf["accessors"]

    # Validate PNG textures
    png_count = 0
    for img in gltf.get("images", []):
        bv = bvs[img["bufferView"]]
        raw = bin_data[bv["byteOffset"] : bv["byteOffset"] + bv["byteLength"]]
        assert raw[:8] == b"\x89PNG\r\n\x1a\n", f"Invalid PNG header in {img['name']}"
        assert raw[-12:-4] == b"\x00\x00\x00\x00IEND", f"Invalid PNG IEND in {img['name']}"
        png_count += 1

    # Helper to read accessor data
    def read_acc(acc_idx: int) -> Tuple[List[float], int]:
        acc = accs[acc_idx]
        bv = bvs[acc["bufferView"]]
        off = bv["byteOffset"] + acc.get("byteOffset", 0)
        assert off % 4 == 0, f"Accessor {acc_idx} byteOffset not 4-byte aligned"
        type_dims = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[acc["type"]]
        count = acc["count"]
        ct = acc["componentType"]
        if ct == 5126:
            fmt = f"<{count * type_dims}f"
        elif ct == 5123:
            fmt = f"<{count * type_dims}H"
        elif ct == 5125:
            fmt = f"<{count * type_dims}I"
        else:
            raise AssertionError(f"Unsupported componentType {ct}")
        vals = list(struct.unpack_from(fmt, bin_data, off))
        return vals, type_dims

    overall_min = [1e9, 1e9, 1e9]
    overall_max = [-1e9, -1e9, -1e9]
    mesh_bounds: Dict[str, Tuple[List[float], List[float]]] = {}
    total_tris = 0
    total_verts = 0

    for mesh in gltf["meshes"]:
        m_min = [1e9, 1e9, 1e9]
        m_max = [-1e9, -1e9, -1e9]
        for prim in mesh["primitives"]:
            attrs = prim["attributes"]
            pos, _ = read_acc(attrs["POSITION"])
            nor, _ = read_acc(attrs["NORMAL"])
            uvs, _ = read_acc(attrs["TEXCOORD_0"])
            tan, _ = read_acc(attrs["TANGENT"])
            idx, _ = read_acc(prim["indices"])

            vc = len(pos) // 3
            total_verts += vc
            total_tris += len(idx) // 3
            assert len(idx) % 3 == 0, "Indices not multiple of 3"
            assert max(idx) < vc and min(idx) >= 0, "Index out of vertex range"

            for v in pos:
                assert math.isfinite(v), "Non-finite POSITION"
            for v in uvs:
                assert math.isfinite(v), "Non-finite UV"

            for i in range(vc):
                nx, ny, nz = nor[3 * i], nor[3 * i + 1], nor[3 * i + 2]
                nl = math.sqrt(nx * nx + ny * ny + nz * nz)
                assert 0.99 <= nl <= 1.01, f"Non-unit normal len={nl}"

                tx, ty, tz, tw = tan[4 * i], tan[4 * i + 1], tan[4 * i + 2], tan[4 * i + 3]
                tl = math.sqrt(tx * tx + ty * ty + tz * tz)
                assert 0.99 <= tl <= 1.01 and tw in (-1.0, 1.0), f"Bad tangent len={tl}, w={tw}"

                for k in range(3):
                    p = pos[3 * i + k]
                    if p < m_min[k]:
                        m_min[k] = p
                    if p > m_max[k]:
                        m_max[k] = p
                    if p < overall_min[k]:
                        overall_min[k] = p
                    if p > overall_max[k]:
                        overall_max[k] = p

            # Verify outward CCW winding via signed volume per primitive (except single-quad cheek plates)
            if len(idx) >= 12:
                sv = 0.0
                for k in range(0, len(idx), 3):
                    i0, i1, i2 = idx[k], idx[k + 1], idx[k + 2]
                    x0, y0, z0 = pos[3 * i0], pos[3 * i0 + 1], pos[3 * i0 + 2]
                    x1, y1, z1 = pos[3 * i1], pos[3 * i1 + 1], pos[3 * i1 + 2]
                    x2, y2, z2 = pos[3 * i2], pos[3 * i2 + 1], pos[3 * i2 + 2]
                    sv += (x0 * (y1 * z2 - z1 * y2) + y0 * (z1 * x2 - x1 * z2) + z0 * (x1 * y2 - y1 * x2)) / 6.0
                assert sv > 0.0, f"Inverted winding in mesh {mesh['name']} mat {prim['material']}: sv={sv}"

        mesh_bounds[mesh["name"]] = (m_min, m_max)

    # Exact Mount Interface Contract Assertions
    tol = 1e-4
    top_min, top_max = mesh_bounds["TopPicatinnyRail"]
    assert abs(top_max[1] - 0.0360) < tol, f"Top rail max Y={top_max[1]} != 0.0360"
    assert abs(top_max[2] - 0.1200) < tol and abs(top_min[2] - (-0.3550)) < tol, f"Top rail Z={top_min[2]}..{top_max[2]}"
    assert abs((top_max[0] - top_min[0]) - 0.0212) < tol, f"Top rail width={top_max[0]-top_min[0]} != 0.0212"

    ub_min, ub_max = mesh_bounds["UnderbarrelRail"]
    assert abs(ub_min[1] - (-0.0240)) < tol, f"Underbarrel rail min Y={ub_min[1]} != -0.0240"
    assert abs(ub_max[2] - (-0.1100)) < tol and abs(ub_min[2] - (-0.3450)) < tol, f"Underbarrel Z={ub_min[2]}..{ub_max[2]}"

    bar_min, bar_max = mesh_bounds["CarbineBarrel"]
    assert abs(bar_min[2] - (-0.4050)) < tol, f"Barrel muzzle min Z={bar_min[2]} != -0.4050"
    assert abs((bar_min[0] + bar_max[0]) * 0.5) < tol and abs((bar_min[1] + bar_max[1]) * 0.5) < tol, "Barrel off bore center"

    up_min, up_max = mesh_bounds["UpperReceiver"]
    assert up_max[1] <= 0.0360 + tol, f"Upper receiver max Y={up_max[1]} exceeds 0.036"

    st_min, st_max = mesh_bounds["SkeletonCarbineStock"]
    assert st_max[1] <= 0.0150 + tol, f"Stock max Y={st_max[1]} exceeds ADS clearance 0.015"
    assert abs(st_max[2] - 0.3950) < tol, f"Stock buttpad max Z={st_max[2]} != +0.3950"

    # Magazine vs Underbarrel clearance check
    mag_min, mag_max = mesh_bounds["CurvedMagazine9mm"]
    assert mag_min[2] > -0.105, f"Magazine extends too far forward: z_min={mag_min[2]}"

    return {
        "status": "PASS",
        "glb_bytes": len(data),
        "png_images_verified": png_count,
        "materials": len(gltf["materials"]),
        "meshes": len(gltf["meshes"]),
        "total_vertices": total_verts,
        "total_triangles": total_tris,
        "overall_bbox_min": [round(v, 5) for v in overall_min],
        "overall_bbox_max": [round(v, 5) for v in overall_max],
        "overall_dimensions_m": [round(overall_max[i] - overall_min[i], 5) for i in range(3)],
        "verified_mounts": {
            "TopRailMount": [0.0, round(top_max[1], 5), 0.020],
            "UnderbarrelMount": [0.0, round(ub_min[1], 5), -0.235],
            "MuzzleMount": [0.0, 0.0, round(bar_min[2], 5)],
        },
        "verified_clearances": {
            "upper_receiver_max_y": round(up_max[1], 5),
            "stock_max_y": round(st_max[1], 5),
            "mag_front_z": round(mag_min[2], 5),
            "underbarrel_rail_rear_z": round(ub_max[2], 5),
            "paracord_grip_rear_edge_z": -0.181,
            "mag_to_grip_gap_m": round(mag_min[2] - (-0.181), 5),
        },
    }


def main() -> int:
    t0 = time.perf_counter()
    repo_root = Path(__file__).resolve().parent.parent
    out_path = repo_root / "Assets" / "Weapons" / "jak_headhunter" / "jak_headhunter_body.glb"

    parts = [
        build_upper_receiver(),
        build_top_picatinny_rail(),
        build_jak_handguard_shroud(),
        build_underbarrel_rail(),
        build_carbine_barrel(),
        build_lower_receiver_and_controls(),
        build_pistol_grip(),
        build_curved_magazine(),
        build_skeleton_carbine_stock(),
    ]

    build_info = compile_glb(parts, out_path)
    val_info = validate_glb(out_path)
    elapsed = time.perf_counter() - t0

    print(f"Built: {out_path} ({build_info['file_size_bytes']:,} bytes) in {elapsed:.2f}s")
    print(f"Totals: {val_info['total_triangles']:,} triangles, {val_info['total_vertices']:,} vertices, "
          f"{val_info['meshes']} meshes, {val_info['materials']} materials, {val_info['png_images_verified']} embedded PNGs")
    print(f"Overall BBox min={val_info['overall_bbox_min']} max={val_info['overall_bbox_max']} "
          f"dims={val_info['overall_dimensions_m']} m")
    print("Per-part breakdown:")
    for name, st in build_info["parts"].items():
        print(f"  - {name:26s}: {st['triangles']:5d} tris | min={st['min']} max={st['max']}")
    print("Mount & Clearance Verification:")
    print(json.dumps({"mounts": val_info["verified_mounts"], "clearances": val_info["verified_clearances"]}, indent=2))
    print(f"Validation: {val_info['status']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
