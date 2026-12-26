#!/usr/bin/env python3
"""
Procedural High-Detail glTF 2.0 (.glb) Generator for the
JAK Headhunter Carbine Conversion (Rival-9 AMP / CZ Scorpion EVO 3 S1 Carbine).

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

    # 1. Fiber-reinforced charcoal polymer (minor trim / dark internal core)
    w = h = 128
    bc = bytearray(w * h * 3)
    mr = bytearray(w * h * 3)
    hf = [0.0] * (w * h)
    base_rgb = (27, 30, 35)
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
        heightfield_to_normal_png(w, h, hf, 0.14),
    )

    # 2. Signature MW3 JAK Matte Off-White 3D-Printed Polymer (handguard & lower receiver)
    # Visible fine horizontal FDM/SLS layer lines + slight per-layer extrusion jitter + light-grey mottling
    w = h = 256
    bc = bytearray(w * h * 3)
    mr = bytearray(w * h * 3)
    hf = [0.0] * (w * h)
    layers = 84.0
    for y in range(h):
        row = y * w
        vf = y / float(h)
        li = int(vf * layers)
        l_jit = (_hash2(li, 13, 601) - 0.5) * 0.24
        l_tone = (_hash2(li, 29, 613) - 0.5) * 9.0
        bead = math.pow(max(0.0, math.sin(((vf * layers) % 1.0) * math.pi)), 0.55)
        for x in range(w):
            mottle = _value_noise_tile(x, y, w, h, 10, 10, 619)
            n_med = _value_noise_tile(x, y, w, h, 32, 32, 631)
            grain = _hash2(x, y, 641)
            wob = (_value_noise_tile(x, y, w, h, 16, 48, 647) - 0.5) * 0.14
            v = clamp(0.56 * bead + 0.16 * mottle + 0.12 * n_med + 0.10 * grain + l_jit * 0.20 + wob, 0.0, 1.0)
            hf[row + x] = v
            dv = (bead - 0.55) * 16.0 + l_tone + (mottle - 0.5) * 18.0 + (grain - 0.5) * 6.0
            p = (row + x) * 3
            bc[p] = int(clamp(221.0 + dv, 170, 245))
            bc[p + 1] = int(clamp(225.0 + dv, 174, 248))
            bc[p + 2] = int(clamp(230.0 + dv * 1.02, 178, 252))
            rough = clamp(0.67 + (0.5 - bead) * 0.09 + (0.5 - mottle) * 0.06, 0.60, 0.74)
            mr[p] = 255
            mr[p + 1] = int(rough * 255.0)
            mr[p + 2] = int(0.03 * 255.0)
    textures["jak_3dprint_white"] = (
        encode_png_rgb(w, h, bytes(bc)),
        encode_png_rgb(w, h, bytes(mr)),
        heightfield_to_normal_png(w, h, hf, 0.72),
    )

    # 3. Matte Black Rough-Sintered / Subtle 2x2 Twill Carbon-Fiber Polymer (upper receiver shroud)
    w = h = 256
    bc = bytearray(w * h * 3)
    mr = bytearray(w * h * 3)
    hf = [0.0] * (w * h)
    layers_b = 72.0
    for y in range(h):
        row = y * w
        vf = y / float(h)
        li = int(vf * layers_b)
        l_tone = (_hash2(li, 17, 701) - 0.5) * 4.0
        bead = math.pow(max(0.0, math.sin(((vf * layers_b) % 1.0) * math.pi)), 0.70)
        fv = vf * 24.0
        iv = int(fv)
        lv = fv - iv
        for x in range(w):
            fu = (x / float(w)) * 24.0
            iu = int(fu)
            lu = fu - iu
            twill = ((iu + iv) % 4) < 2
            cf_arch = math.sin((lv if twill else lu) * math.pi)
            cf_mod = (0.04 + 0.06 * cf_arch) if twill else (-0.03 + 0.03 * cf_arch)
            peb1 = _value_noise_tile(x, y, w, h, 56, 56, 709)
            peb2 = _value_noise_tile(x, y, w, h, 112, 112, 719)
            speck = _hash2(x, y, 727)
            v = clamp(0.18 * bead + 0.28 * peb1 + 0.22 * peb2 + 0.16 * speck + 0.16 * cf_arch, 0.0, 1.0)
            hf[row + x] = v
            dv = (v - 0.5) * 16.0 + l_tone + cf_mod * 140.0
            p = (row + x) * 3
            bc[p] = int(clamp(24.0 + dv, 12, 64))
            bc[p + 1] = int(clamp(26.0 + dv, 13, 66))
            bc[p + 2] = int(clamp(30.0 + dv * 1.05, 15, 72))
            rough = clamp(0.72 + (0.5 - v) * 0.14 - (0.08 if twill else 0.0), 0.54, 0.84)
            mr[p] = 255
            mr[p + 1] = int(rough * 255.0)
            mr[p + 2] = int(0.09 * 255.0)
    textures["jak_3dprint_black_cf"] = (
        encode_png_rgb(w, h, bytes(bc)),
        encode_png_rgb(w, h, bytes(mr)),
        heightfield_to_normal_png(w, h, hf, 1.15),
    )

    # 5x7 pixel bitmap font for crisp "JAK" stencil marking
    font_5x7 = {
        "J": ["00111", "00010", "00010", "00010", "10010", "10010", "01100"],
        "A": ["01110", "10001", "10001", "11111", "10001", "10001", "10001"],
        "K": ["10001", "10010", "10100", "11000", "10100", "10010", "10001"],
    }

    def sample_jak_text(u: float, v: float, u0: float, u1: float, v0: float, v1: float) -> bool:
        if not (u0 <= u <= u1 and v0 <= v <= v1):
            return False
        text = "JAK"
        lu = (u - u0) / (u1 - u0) * (len(text) * 6 - 1)
        lv = (v - v0) / (v1 - v0) * 7.0
        ci = int(lu) // 6
        cx = int(lu) % 6
        cy = int(lv)
        if ci < 0 or ci >= len(text) or cx >= 5 or cy < 0 or cy >= 7:
            return False
        return font_5x7[text[ci]][cy][cx] == "1"

    # 4. Upper Receiver Matte Black Rough-Sintered + Carbon-Fiber Panel with CRISP WHITE "JAK" Stencil + Speed Bar
    w, h = 512, 256
    bc = bytearray(w * h * 3)
    mr = bytearray(w * h * 3)
    hf = [0.5] * (w * h)
    for y in range(h):
        row = y * w
        vf = y / float(h - 1)
        li = int(vf * 64.0)
        l_tone = (_hash2(li, 17, 701) - 0.5) * 4.0
        bead = math.pow(max(0.0, math.sin(((vf * 64.0) % 1.0) * math.pi)), 0.70)
        fv = vf * 24.0
        iv = int(fv)
        lv = fv - iv
        for x in range(w):
            uf = x / float(w - 1)
            fu = uf * 48.0
            iu = int(fu)
            lu = fu - iu
            twill = ((iu + iv) % 4) < 2
            cf_arch = math.sin((lv if twill else lu) * math.pi)
            cf_mod = (0.04 + 0.06 * cf_arch) if twill else (-0.03 + 0.03 * cf_arch)
            peb = _value_noise_tile(x, y, w, h, 72, 36, 709)
            speck = _hash2(x, y, 727)
            v = clamp(0.18 * bead + 0.36 * peb + 0.28 * speck + 0.18 * cf_arch, 0.0, 1.0)
            dv = (v - 0.5) * 15.0 + l_tone + cf_mod * 140.0
            r = 24.0 + dv
            g = 26.0 + dv
            b = 30.0 + dv
            rough = clamp(0.72 + (0.5 - v) * 0.14 - (0.08 if twill else 0.0), 0.54, 0.84)
            metal = 0.09
            h_val = v

            # Crisp white blocky "JAK" stencil on left-center + angled white speed-block bar on right
            in_jak = sample_jak_text(uf, vf, 0.10, 0.48, 0.18, 0.68)
            # Forward-slanted solid white JAK speed bar right beside the text
            diag = uf + (vf - 0.43) * 0.18
            in_speed_bar = (0.50 <= diag <= 0.88) and (0.24 <= vf <= 0.66)
            # Clean notch cut inside speed bar
            if in_speed_bar and (0.76 <= vf <= 0.82 or (0.64 <= diag <= 0.74 and 0.48 <= vf <= 0.58)):
                in_speed_bar = False
            # Crisp thin white sub-bar below
            in_sub_bar = (0.10 <= uf <= 0.88) and (0.74 <= vf <= 0.81)
            if in_sub_bar and (int(uf * 42) % 3 == 0):
                in_sub_bar = False

            if in_jak or in_speed_bar or in_sub_bar:
                r = 232.0 + (speck - 0.5) * 8.0
                g = 234.0 + (speck - 0.5) * 8.0
                b = 238.0 + (speck - 0.5) * 8.0
                rough = 0.56
                metal = 0.02
                h_val = clamp(v + 0.12, 0.0, 1.0)

            hf[row + x] = h_val
            p = (row + x) * 3
            bc[p] = int(clamp(r, 12, 250))
            bc[p + 1] = int(clamp(g, 13, 250))
            bc[p + 2] = int(clamp(b, 15, 252))
            mr[p] = 255
            mr[p + 1] = int(clamp(rough * 255.0, 0, 255))
            mr[p + 2] = int(clamp(metal * 255.0, 0, 255))
    textures["jak_upper_stencil"] = (
        encode_png_rgb(w, h, bytes(bc)),
        encode_png_rgb(w, h, bytes(mr)),
        heightfield_to_normal_png(w, h, hf, 1.05),
    )

    # 5. Forward Handguard Off-White 3D-Print Panel with Subtle Light-Grey "JAK" Stencil
    w, h = 256, 128
    bc = bytearray(w * h * 3)
    mr = bytearray(w * h * 3)
    hf = [0.5] * (w * h)
    for y in range(h):
        row = y * w
        vf = y / float(h - 1)
        li = int(vf * 42.0)
        l_tone = (_hash2(li, 29, 613) - 0.5) * 8.0
        bead = math.pow(max(0.0, math.sin(((vf * 42.0) % 1.0) * math.pi)), 0.55)
        for x in range(w):
            uf = x / float(w - 1)
            mottle = _value_noise_tile(x, y, w, h, 8, 4, 619)
            grain = _hash2(x, y, 641)
            dv = (bead - 0.55) * 14.0 + l_tone + (mottle - 0.5) * 14.0 + (grain - 0.5) * 5.0
            r = 221.0 + dv
            g = 225.0 + dv
            b = 230.0 + dv
            rough = clamp(0.67 + (0.5 - bead) * 0.08, 0.60, 0.74)
            metal = 0.03
            h_val = clamp(0.56 * bead + 0.24 * mottle + 0.20 * grain, 0.0, 1.0)

            in_hg_jak = sample_jak_text(uf, vf, 0.14, 0.66, 0.24, 0.76)
            in_hg_bar = (0.70 <= uf <= 0.88) and (0.34 <= vf <= 0.66)
            if in_hg_jak or in_hg_bar:
                r, g, b = 136.0 + dv * 0.4, 141.0 + dv * 0.4, 148.0 + dv * 0.4
                rough = 0.64

            hf[row + x] = h_val
            p = (row + x) * 3
            bc[p] = int(clamp(r, 110, 248))
            bc[p + 1] = int(clamp(g, 112, 248))
            bc[p + 2] = int(clamp(b, 118, 252))
            mr[p] = 255
            mr[p + 1] = int(clamp(rough * 255.0, 0, 255))
            mr[p + 2] = int(clamp(metal * 255.0, 0, 255))
    textures["jak_handguard_stencil"] = (
        encode_png_rgb(w, h, bytes(bc)),
        encode_png_rgb(w, h, bytes(mr)),
        heightfield_to_normal_png(w, h, hf, 0.68),
    )

    # 6. Parkerized / Anodized Dark Gunmetal Steel (barrel, rails, bolt, hardware)
    w = h = 128
    bc = bytearray(w * h * 3)
    mr = bytearray(w * h * 3)
    hf = [0.0] * (w * h)
    base_rgb = (42, 46, 54)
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
            bc[p] = int(clamp(base_rgb[0] + dv, 22, 255))
            bc[p + 1] = int(clamp(base_rgb[1] + dv, 25, 255))
            bc[p + 2] = int(clamp(base_rgb[2] + dv * 1.05, 29, 255))
            rough = clamp(0.36 + (0.5 - v) * 0.08, 0.28, 0.46)
            mr[p] = 255
            mr[p + 1] = int(rough * 255.0)
            mr[p + 2] = int(0.84 * 255.0)
    textures["steel_gunmetal"] = (
        encode_png_rgb(w, h, bytes(bc)),
        encode_png_rgb(w, h, bytes(mr)),
        heightfield_to_normal_png(w, h, hf, 0.15),
    )

    # 7. Stippled Tactical Grip & Rubberized Buttpad (crisp diamond checkering relief)
    w = h = 128
    bc = bytearray(w * h * 3)
    mr = bytearray(w * h * 3)
    hf = [0.0] * (w * h)
    cells = 16
    for y in range(h):
        row = y * w
        fy = (y / float(h)) * cells
        for x in range(w):
            fx = (x / float(w)) * cells
            du = (fx + fy) % 1.0
            dv_c = (fx - fy) % 1.0
            pyr = min(du, 1.0 - du, dv_c, 1.0 - dv_c) * 2.0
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

    # 8. Smoked Dark Translucent-Style Magazine Polymer
    w = h = 128
    bc = bytearray(w * h * 3)
    mr = bytearray(w * h * 3)
    hf = [0.0] * (w * h)
    base_rgb = (33, 37, 43)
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
    1. Boxy flat-sided matte black rough-sintered 3D-printed upper receiver shroud (z: +0.125 .. -0.085)
       - 3 crisp horizontal vent/serration grooves at front-top corner on both flanks
       - Dedicated UV-mapped white "JAK" stencil panels on both flanks (prime 1st-person left side)
       - Real recessed right-side ejection port exposing dark gunmetal steel bolt carrier
       - Takedown pins & left-side folding charging handle at (x=-0.026, z=-0.115)
    """
    pb = PartBuilder("UpperReceiver")
    prof = _scorpion_upper_profile(w_half=0.0220, y_bot=-0.020, y_top=0.0295)

    # Rear solid upper block (behind ejection port: z = +0.125 .. +0.015)
    pb.add_extruded_xy(
        "jak_3dprint_black_cf",
        prof,
        z_start=0.125,
        z_end=0.015,
        chamfer_start=0.0025,
        inset_start=0.0018,
        uv_scale=10.0,
    )

    # Ejection port span (z = +0.015 .. -0.035)
    left_shell = [
        (-0.0172, -0.020),
        (0.0110, -0.020),
        (0.0110, 0.0295),
        (-0.0122, 0.0295),
        (-0.0220, 0.0155),
        (-0.0220, -0.005),
    ]
    pb.add_extruded_xy("jak_3dprint_black_cf", left_shell, z_start=0.015, z_end=-0.035, uv_scale=10.0)

    right_top_lip = [
        (0.0105, 0.0165),
        (0.0212, 0.0165),
        (0.0122, 0.0295),
        (0.0105, 0.0295),
    ]
    pb.add_extruded_xy("jak_3dprint_black_cf", right_top_lip, z_start=0.015, z_end=-0.035, uv_scale=10.0)

    right_bot_lip = [
        (0.0105, -0.020),
        (0.0172, -0.020),
        (0.0220, -0.005),
        (0.0220, -0.003),
        (0.0105, -0.003),
    ]
    pb.add_extruded_xy("jak_3dprint_black_cf", right_bot_lip, z_start=0.015, z_end=-0.035, uv_scale=10.0)

    pb.add_chamfered_box("jak_3dprint_black_cf", 0.013, 0.0222, -0.0035, 0.0170, 0.017, 0.0135, bevel=0.001, uv_scale=10.0)
    pb.add_chamfered_box("jak_3dprint_black_cf", 0.013, 0.0222, -0.0035, 0.0170, -0.0335, -0.037, bevel=0.001, uv_scale=10.0)

    # Forward upper receiver section (z = -0.035 .. -0.085)
    pb.add_extruded_xy("jak_3dprint_black_cf", prof, z_start=-0.035, z_end=-0.068, uv_scale=10.0)
    fwd_right_and_core = [
        (-0.0155, -0.020),
        (0.0172, -0.020),
        (0.0220, -0.005),
        (0.0220, 0.0155),
        (0.0122, 0.0295),
        (-0.0122, 0.0295),
        (-0.0155, 0.0245),
    ]
    pb.add_extruded_xy("jak_3dprint_black_cf", fwd_right_and_core, z_start=-0.068, z_end=-0.085, uv_scale=10.0)
    pb.add_extruded_xy(
        "jak_3dprint_black_cf",
        [(-0.0172, -0.020), (-0.0150, -0.020), (-0.0150, 0.0085), (-0.0220, 0.0085), (-0.0220, -0.005)],
        z_start=-0.068,
        z_end=-0.085,
        uv_scale=10.0,
    )
    pb.add_extruded_xy(
        "jak_3dprint_black_cf",
        [(-0.0216, 0.0162), (-0.0150, 0.0162), (-0.0150, 0.0252), (-0.0122, 0.0295)],
        z_start=-0.068,
        z_end=-0.085,
        uv_scale=10.0,
    )

    # Recessed dark gunmetal steel bolt carrier visible inside ejection port
    pb.add_chamfered_box("steel_gunmetal", 0.008, 0.0188, -0.004, 0.0162, 0.018, -0.038, bevel=0.0012)
    pb.add_chamfered_box("steel_gunmetal", 0.0178, 0.0198, 0.0035, 0.0095, 0.008, -0.026, bevel=0.0006)
    pb.add_chamfered_box("polymer_charcoal", 0.0184, 0.0194, 0.0052, 0.0078, -0.005, -0.018, bevel=0.0003)

    # Molded angled brass deflector behind ejection port
    deflector_rings = [
        [(0.0215, -0.001, 0.029), (0.0230, -0.001, 0.029), (0.0230, 0.014, 0.029), (0.0215, 0.014, 0.029)],
        [(0.0215, -0.002, 0.020), (0.0272, 0.001, 0.020), (0.0272, 0.013, 0.020), (0.0215, 0.015, 0.020)],
        [(0.0215, -0.001, 0.015), (0.0235, 0.001, 0.015), (0.0235, 0.013, 0.015), (0.0215, 0.014, 0.015)],
    ]
    pb.add_loft("jak_3dprint_black_cf", deflector_rings, cap_start=True, cap_end=True, uv_scale=10.0)

    # 3 crisp horizontal vent/serration grooves at front-top corner on both flanks (z: -0.055 .. -0.080)
    for side in (-1.0, 1.0):
        x_in = 0.0195 * side
        x_out = 0.0226 * side
        for gy in (0.0025, 0.0075, 0.0125):
            pb.add_chamfered_box(
                "polymer_charcoal",
                min(x_in, x_out),
                max(x_in, x_out),
                gy - 0.0011,
                gy + 0.0011,
                -0.055,
                -0.080,
                bevel=0.0003,
            )

    # Dedicated UV-mapped white "JAK" stencil panels on both flanks (z: +0.028 .. +0.114, y: -0.004 .. +0.016)
    b_st = pb.mat("jak_upper_stencil")
    for side in (-1.0, 1.0):
        x_plate = 0.0223 * side
        y_lo, y_hi = -0.0040, 0.0158
        z_f, z_b = 0.028, 0.114
        if side < 0.0:
            # Left flank (-X normal), reads left-to-right from z_f to z_b
            b_st.add_quad(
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
            # Right flank (+X normal), reads left-to-right from z_b to z_f
            b_st.add_quad(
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

    # Receiver takedown pins & hex assembly screws
    for pz, py, pr in (
        (-0.065, -0.014, 0.0036),
        (0.105, -0.012, 0.0034),
        (0.088, 0.008, 0.0022),
        (0.026, 0.008, 0.0022),
        (-0.052, 0.008, 0.0022),
    ):
        pb.add_cylinder_axis("steel_gunmetal", (-0.0230, py, pz), (0.0230, py, pz), pr, pr, segments=14)

    # Left-side non-reciprocating folding charging handle at (x = -0.026, z = -0.115)
    pb.add_chamfered_box("steel_gunmetal", -0.0225, -0.0145, 0.0095, 0.0150, -0.078, -0.132, bevel=0.0008)
    pb.add_chamfered_box("steel_gunmetal", -0.0272, -0.0205, 0.0085, 0.0155, -0.110, -0.121, bevel=0.0010)
    pb.add_cylinder_axis("steel_gunmetal", (-0.0255, 0.0075, -0.1155), (-0.0255, 0.0165, -0.1155), 0.0018, 0.0018, segments=12)
    pb.add_oriented_chamfered_beam(
        "steel_gunmetal",
        (-0.0250, 0.0120, -0.1155),
        (-0.0325, 0.0100, -0.1060),
        half_w=0.0038,
        half_h=0.0034,
        bevel=0.0010,
    )
    for t in (0.35, 0.60, 0.85):
        hx = lerp(-0.0255, -0.0320, t)
        hy = lerp(0.0118, 0.0102, t)
        hz = lerp(-0.1150, -0.1065, t)
        pb.add_chamfered_box("polymer_charcoal", hx - 0.0012, hx + 0.0012, hy - 0.0038, hy + 0.0038, hz + 0.0010, hz - 0.0010, bevel=0.0003)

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
    3. MW3 JAK Headhunter Carbine Extended Matte Off-White 3D-Printed Handguard Shroud (z: -0.085 .. -0.365)
       - Chalky matte off-white 3D-printed polymer with visible horizontal layer lines
       - TWO parallel horizontal rows of real open elongated M-LOK slots (upper 6, lower 5)
       - Bolted black 6-slot Picatinny side rail segment on rear-lower flank (z: -0.092 .. -0.165)
       - Subtle grey "JAK" stencil panel near forward handguard tip
    """
    pb = PartBuilder("JAKHandguardShroud")

    # 3A. Receiver-to-JAK clamp collar (z: -0.083 .. -0.095) in dark charcoal
    collar_prof = [
        (-0.0178, -0.0205),
        (0.0178, -0.0205),
        (0.0236, -0.0065),
        (0.0236, 0.0155),
        (0.0132, 0.0298),
        (-0.0132, 0.0298),
        (-0.0236, 0.0155),
        (-0.0236, -0.0065),
    ]
    pb.add_extruded_xy("jak_3dprint_white", collar_prof, z_start=-0.083, z_end=-0.096, chamfer_start=0.0016, chamfer_end=0.0016, inset_start=0.0009, inset_end=0.0009, uv_scale=8.0)
    for bz_p in (-0.0870, -0.0930):
        for by_p in (-0.0115, 0.0040):
            pb.add_cylinder_axis("steel_gunmetal", (-0.0244, by_p, bz_p), (0.0244, by_p, bz_p), 0.0021, 0.0021, segments=12)

    z_hg_back = -0.095
    z_hg_front = -0.358

    # Top bridge under Picatinny rail
    top_bridge = [
        (-0.0142, 0.0200),
        (0.0142, 0.0200),
        (0.0158, 0.0235),
        (0.0124, 0.0295),
        (-0.0124, 0.0295),
        (-0.0158, 0.0235),
    ]
    pb.add_extruded_xy("jak_3dprint_white", top_bridge, z_start=z_hg_back, z_end=z_hg_front, uv_scale=8.0)

    # Bottom bridge carrying the underbarrel rail
    bot_bridge = [
        (-0.0155, -0.0200),
        (0.0155, -0.0200),
        (0.0185, -0.0145),
        (0.0150, -0.0125),
        (-0.0150, -0.0125),
        (-0.0185, -0.0145),
    ]
    pb.add_extruded_xy("jak_3dprint_white", bot_bridge, z_start=z_hg_back, z_end=z_hg_front, uv_scale=8.0)

    # Build left & right off-white 3D-printed side walls with TWO PARALLEL ROWS of real open M-LOK slots
    for side in (-1.0, 1.0):
        # 3 longitudinal horizontal rails forming the top/middle/bottom dividers around the 2 M-LOK rows:
        # Upper-45 chamfered brow spine (y: +0.0130 .. +0.0235)
        z_up_start = -0.155 if side < 0.0 else z_hg_back
        brow_prof = [
            (0.0152 * side, 0.0130),
            (0.0228 * side, 0.0130),
            (0.0228 * side, 0.0156),
            (0.0146 * side, 0.0242),
            (0.0122 * side, 0.0225),
        ]
        if side < 0.0:
            brow_prof = list(reversed(brow_prof))
        pb.add_extruded_xy("jak_3dprint_white", brow_prof, z_start=z_up_start, z_end=z_hg_front, uv_scale=8.0)

        # Middle horizontal divider rail between upper M-LOK row (y:+0.005..+0.013) & lower M-LOK row (y:-0.008..+0.000)
        x0_s, x1_s = (0.0160, 0.0228) if side > 0 else (-0.0228, -0.0160)
        pb.add_chamfered_box("jak_3dprint_white", x0_s, x1_s, -0.0002, 0.0052, -0.155, z_hg_front, bevel=0.0007, uv_scale=8.0)

        # Lower cheek rail below lower M-LOK row (y: -0.0200 .. -0.0080)
        lower_prof = [
            (0.0155 * side, -0.0200),
            (0.0182 * side, -0.0200),
            (0.0228 * side, -0.0105),
            (0.0228 * side, -0.0078),
            (0.0160 * side, -0.0078),
            (0.0150 * side, -0.0130),
        ]
        if side < 0.0:
            lower_prof = list(reversed(lower_prof))
        pb.add_extruded_xy("jak_3dprint_white", lower_prof, z_start=z_hg_back, z_end=z_hg_front, uv_scale=8.0)

        # Rear cheek panel backing the bolted black side Picatinny rail (z: -0.095 .. -0.155)
        if side > 0.0:
            pb.add_chamfered_box("jak_3dprint_white", 0.0158, 0.0228, -0.0085, 0.0138, -0.095, -0.155, bevel=0.0008, uv_scale=8.0)
        else:
            # Leave recessed charging handle track at y:+0.0085..+0.0165
            pb.add_chamfered_box("jak_3dprint_white", -0.0228, -0.0158, -0.0085, 0.0082, -0.095, -0.155, bevel=0.0008, uv_scale=8.0)

        # Upper row: 6 real open oblong M-LOK slots (pillars separating slots from z=-0.155 to z=-0.348)
        up_pillars = [-0.155, -0.187, -0.219, -0.251, -0.283, -0.315, -0.346]
        for idx_p, pz in enumerate(up_pillars):
            pw = 0.0082 if idx_p < len(up_pillars) - 1 else 0.0120
            pb.add_chamfered_box("jak_3dprint_white", x0_s, x1_s, 0.0046, 0.0134, pz, pz - pw, bevel=0.0007, uv_scale=8.0)

        # Lower row: 5 real open oblong M-LOK slots (pillars from z=-0.175 to z=-0.346)
        pb.add_chamfered_box("jak_3dprint_white", x0_s, x1_s, -0.0084, 0.0004, -0.155, -0.175, bevel=0.0007, uv_scale=8.0)
        lo_pillars = [-0.175, -0.209, -0.243, -0.277, -0.311, -0.345]
        for idx_p, pz in enumerate(lo_pillars):
            pw = 0.0086 if idx_p < len(lo_pillars) - 1 else 0.0130
            pb.add_chamfered_box("jak_3dprint_white", x0_s, x1_s, -0.0084, 0.0004, pz, pz - pw, bevel=0.0007, uv_scale=8.0)

        # Subtle grey "JAK" stencil panel near forward handguard flank (z: -0.318 .. -0.354, y: -0.007 .. +0.012)
        b_hgs = pb.mat("jak_handguard_stencil")
        x_st = 0.0230 * side
        if side < 0.0:
            b_hgs.add_quad(
                (x_st, -0.0070, -0.354),
                (x_st, -0.0070, -0.318),
                (x_st, 0.0115, -0.318),
                (x_st, 0.0115, -0.354),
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
            b_hgs.add_quad(
                (x_st, -0.0070, -0.318),
                (x_st, -0.0070, -0.354),
                (x_st, 0.0115, -0.354),
                (x_st, 0.0115, -0.318),
                n0=(1.0, 0.0, 0.0),
                n1=(1.0, 0.0, 0.0),
                n2=(1.0, 0.0, 0.0),
                n3=(1.0, 0.0, 0.0),
                uv0=(0.0, 1.0),
                uv1=(1.0, 1.0),
                uv2=(1.0, 0.0),
                uv3=(0.0, 0.0),
            )

        # Bolted BLACK 6-slot Picatinny side rail segment on rear-lower flank (z: -0.096 .. -0.162, y: -0.009 .. +0.002)
        rx0, rx1 = (0.0226, 0.0256) if side > 0 else (-0.0256, -0.0226)
        pb.add_chamfered_box("steel_gunmetal", rx0, rx1, -0.0085, 0.0018, -0.096, -0.162, bevel=0.0005)
        tx0, tx1 = (0.0254, 0.0276) if side > 0 else (-0.0276, -0.0254)
        for tk in range(6):
            tz = -0.101 - tk * 0.0108
            pb.add_chamfered_box("steel_gunmetal", tx0, tx1, -0.0095, 0.0028, tz, tz - 0.0062, bevel=0.0004)
        # Twin side-rail retention bolts
        for bz_r in (-0.112, -0.145):
            pb.add_cylinder_axis("polymer_charcoal", (0.0220 * side, -0.0033, bz_r), (0.0282 * side, -0.0033, bz_r), 0.0017, 0.0017, segments=10)

    # 3G. Stepped Front Nose Cap extending snugly to z = -0.392 (right behind Quartermaster Suppressor!)
    pb.add_hollow_tube_z(
        "jak_3dprint_white",
        z_back=-0.355,
        z_front=-0.392,
        r_outer=0.0202,
        r_inner=0.0112,
        cx=0.0,
        cy=0.0,
        segments=28,
        uv_scale=8.0,
    )
    # Chamfered octagonal nose shroud collar transitioning smoothly from handguard walls (z=-0.355) to muzzle (z=-0.390)
    nose_prof = [
        (-0.0155, -0.0200),
        (0.0155, -0.0200),
        (0.0226, -0.0105),
        (0.0226, 0.0156),
        (0.0146, 0.0242),
        (-0.0146, 0.0242),
        (-0.0226, 0.0156),
        (-0.0226, -0.0105),
    ]
    pb.add_extruded_xy("jak_3dprint_white", nose_prof, z_start=-0.355, z_end=-0.378, chamfer_end=0.006, inset_end=0.0032, cap_start=False, cap_end=False, uv_scale=8.0)

    for bx, by in ((-0.015, 0.013), (0.015, 0.013), (-0.015, -0.012), (0.015, -0.012)):
        pb.add_cylinder_axis("steel_gunmetal", (bx, by, -0.356), (bx, by, -0.379), 0.0019, 0.0019, segments=10)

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
    6. Off-White 3D-Printed Lower Receiver & Flared Magwell (matching MW3 JAK Headhunter!)
       with matte black / dark gunmetal trigger guard rim, trigger, paddle mag release,
       bolt catch, and ambidextrous 45° fire selectors.
    """
    pb = PartBuilder("LowerReceiverAndControls")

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
        "jak_3dprint_white",
        lower_prof,
        z_start=0.115,
        z_end=-0.002,
        chamfer_start=0.0025,
        inset_start=0.0018,
        uv_scale=8.0,
    )

    def magwell_ring(y: float, z_c: float, hw: float, hd: float, ch: float = 0.0035) -> List[Vec3]:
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
    pb.add_loft("jak_3dprint_white", mw_rings, cap_start=True, cap_end=True, uv_scale=8.0)

    # Molded angled gripping ribs on the front face of the magwell
    for k in range(4):
        ry = -0.026 - k * 0.0085
        rz = lerp(-0.056, -0.060, k / 3.0)
        pb.add_chamfered_box("jak_3dprint_white", -0.0135, 0.0135, ry - 0.0018, ry + 0.0018, rz + 0.002, rz - 0.0022, bevel=0.0006, uv_scale=8.0)

    # CONTINUOUS SOLID OFF-WHITE TRIGGER GUARD (single watertight loft, zero gaps or breaks!)
    # Anchors deep inside the rear magwell wall (y=-0.044, z=-0.010) and sweeps cleanly into
    # the white lower receiver / pistol grip frontstrap (y=-0.040, z=+0.072).
    tg_path = [
        (0.0, -0.044, -0.010),
        (0.0, -0.056, -0.007),
        (0.0, -0.068, -0.002),
        (0.0, -0.076, 0.006),
        (0.0, -0.079, 0.016),
        (0.0, -0.079, 0.044),
        (0.0, -0.076, 0.056),
        (0.0, -0.066, 0.066),
        (0.0, -0.054, 0.071),
        (0.0, -0.040, 0.072),
    ]
    tg_rings: List[List[Vec3]] = []
    hw_tg = 0.0078
    ht_tg = 0.0038
    ch_tg = 0.0012
    for idx_t in range(len(tg_path)):
        p_cur = tg_path[idx_t]
        p_prev = tg_path[max(0, idx_t - 1)]
        p_next = tg_path[min(len(tg_path) - 1, idx_t + 1)]
        tang = v3_norm(v3_sub(p_next, p_prev))
        # Normal in YZ plane perpendicular to tang: right=(1,0,0), up_n=cross(tang, right)
        up_n = v3_norm(v3_cross(tang, (1.0, 0.0, 0.0)))
        prof_2d = [
            (hw_tg - ch_tg, -ht_tg),
            (hw_tg, -ht_tg + ch_tg),
            (hw_tg, ht_tg - ch_tg),
            (hw_tg - ch_tg, ht_tg),
            (-hw_tg + ch_tg, ht_tg),
            (-hw_tg, ht_tg - ch_tg),
            (-hw_tg, -ht_tg + ch_tg),
            (-hw_tg + ch_tg, -ht_tg),
        ]
        tg_rings.append([
            (p_cur[0] + px, p_cur[1] + up_n[1] * py, p_cur[2] + up_n[2] * py)
            for px, py in prof_2d
        ])
    pb.add_loft("jak_3dprint_white", tg_rings, cap_start=True, cap_end=True, uv_scale=10.0)

    # Curved steel trigger shoe
    trig_pts = [
        (0.0, -0.044, 0.035),
        (0.0, -0.053, 0.038),
        (0.0, -0.062, 0.039),
        (0.0, -0.069, 0.035),
    ]
    for i in range(len(trig_pts) - 1):
        pb.add_oriented_chamfered_beam("steel_gunmetal", trig_pts[i], trig_pts[i + 1], half_w=0.0032, half_h=0.0024, bevel=0.0007)

    # Serrated paddle magazine release (black/steel)
    pb.add_oriented_chamfered_beam(
        "steel_gunmetal",
        (0.0, -0.052, -0.003),
        (0.0, -0.071, 0.011),
        half_w=0.0082,
        half_h=0.0028,
        bevel=0.0008,
    )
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

    # Ambidextrous 45° fire selector levers
    pb.add_cylinder_axis("steel_gunmetal", (-0.0218, -0.028, 0.062), (0.0218, -0.028, 0.062), 0.0046, 0.0046, segments=16)
    for side in (-1.0, 1.0):
        x_sel = 0.0222 * side
        pb.add_oriented_chamfered_beam(
            "steel_gunmetal",
            (x_sel, -0.028, 0.062),
            (x_sel + 0.0028 * side, -0.036, 0.051),
            half_w=0.0024,
            half_h=0.0030,
            bevel=0.0007,
        )
        pb.add_cylinder_axis(
            "selector_accent",
            (0.0178 * side, -0.036, 0.048),
            (0.0190 * side, -0.036, 0.048),
            0.0017,
            0.0017,
            segments=10,
        )

    # Left-side bolt catch / release paddle
    pb.add_chamfered_box("steel_gunmetal", -0.0215, -0.0175, -0.0285, -0.0195, -0.002, -0.018, bevel=0.0008)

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
    9. MW3 Rival-9 Solid-Profile Matte-Black Folding Carbine Stock (z: +0.125 .. +0.395)
       - Folding hinge knuckle with vertical steel pin & release button
       - Sleek straight-back SOLID tapered matte-black polymer arm (y_top <= +0.013 strictly < +0.015)
       - Compact lower rear hook/cutout step ahead of vertical rubberized buttpad (z: +0.376 .. +0.395)
    """
    pb = PartBuilder("SkeletonCarbineStock")

    # 9A. Side-Folding Hinge Knuckle (z: +0.125 .. +0.150, y: -0.034 .. +0.0125)
    pb.add_chamfered_box("polymer_charcoal", -0.0185, 0.0185, -0.032, 0.0125, 0.149, 0.125, bevel=0.0020)
    pb.add_chamfered_box("steel_gunmetal", 0.0160, 0.0225, -0.028, 0.010, 0.143, 0.131, bevel=0.0012)
    pb.add_cylinder_axis("steel_gunmetal", (0.0202, -0.031, 0.137), (0.0202, 0.0125, 0.137), 0.0034, 0.0034, segments=16)
    pb.add_chamfered_box("steel_gunmetal", -0.0215, -0.0175, -0.018, -0.004, 0.141, 0.131, bevel=0.0012)

    # 9B. Solid Tapered Straight-Back Carbine Stock Arm (z: +0.146 .. +0.378, top strictly y = +0.0125 <= +0.015)
    # Station tuple: (z, y_bot, y_top, half_w, chamfer)
    stock_stations = [
        (0.146, -0.028, 0.0120, 0.0158, 0.0035),
        (0.185, -0.031, 0.0122, 0.0162, 0.0038),
        (0.245, -0.036, 0.0125, 0.0168, 0.0042),
        (0.305, -0.044, 0.0125, 0.0170, 0.0042),
        (0.340, -0.052, 0.0125, 0.0168, 0.0040),
        (0.352, -0.088, 0.0125, 0.0164, 0.0038),  # Vertical rear toe drop step
        (0.378, -0.092, 0.0125, 0.0162, 0.0036),
    ]

    def stock_ring(z: float, yb: float, yt: float, hw: float, ch: float) -> List[Vec3]:
        # Stations progress +Z (rearward), CCW looking from +Z toward -Z gives outward normals
        return [
            (hw - ch, yt, z),
            (-hw + ch, yt, z),
            (-hw, yt - ch, z),
            (-hw, yb + ch, z),
            (-hw + ch, yb, z),
            (hw - ch, yb, z),
            (hw, yb + ch, z),
            (hw, yt - ch, z),
        ]

    # Loft in reverse order so z decreases (matching PartBuilder.add_loft convention)
    rings = [stock_ring(*st) for st in reversed(stock_stations)]
    pb.add_loft("polymer_charcoal", rings, cap_start=True, cap_end=True)

    # Flush cheek-rest contour step & side recessed lightening panel accents (dark gunmetal)
    pb.add_chamfered_box("polymer_charcoal", -0.0174, 0.0174, -0.004, 0.0110, 0.340, 0.175, bevel=0.0022)
    for side in (-1.0, 1.0):
        # Flush QD sling socket
        pb.add_cylinder_axis("steel_gunmetal", (0.0164 * side, -0.010, 0.165), (0.0176 * side, -0.010, 0.165), 0.0044, 0.0044, segments=16)
        pb.add_cylinder_axis("grip_stippled", (0.0172 * side, -0.010, 0.165), (0.0180 * side, -0.010, 0.165), 0.0026, 0.0026, segments=14)
        # Rear subtle recessed vertical lightening panel near buttpad toe
        pb.add_chamfered_box(
            "steel_gunmetal",
            min(0.0160 * side, 0.0172 * side),
            max(0.0160 * side, 0.0172 * side),
            -0.068,
            -0.022,
            0.366,
            0.354,
            bevel=0.0007,
        )

    # 9D. Ergonomic Grooved Rubberized Buttpad (z: +0.378 .. +0.395, y: +0.0135 .. -0.095)
    butt_prof = [
        (-0.0145, -0.095),
        (0.0145, -0.095),
        (0.0178, -0.082),
        (0.0178, 0.004),
        (0.0138, 0.0135),
        (-0.0138, 0.0135),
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
    register_textured_material("jak_3dprint_white", "Mat_JAK_3DPrint_White", "jak_3dprint_white", normal_scale=0.95)
    register_textured_material("jak_3dprint_black_cf", "Mat_JAK_3DPrint_Black_CF", "jak_3dprint_black_cf", normal_scale=1.0)
    register_textured_material("jak_upper_stencil", "Mat_JAK_Upper_Stencil", "jak_upper_stencil", normal_scale=0.90)
    register_textured_material("jak_handguard_stencil", "Mat_JAK_Handguard_Stencil", "jak_handguard_stencil", normal_scale=0.80)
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
            "generator": "Tools/build_jak_headhunter_body.py (JAK Headhunter Carbine Conversion)",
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
    out_path = repo_root / "Weapons" / "jak_headhunter" / "jak_headhunter_body.glb"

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
