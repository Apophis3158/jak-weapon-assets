#!/usr/bin/env python3
"""
Procedural high-detail glTF 2.0 (.glb) generator for Call of Duty: MW3 attachments:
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
  py Tools/build_mw3_attachments.py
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
    base_rgb: Vec3 = (0.23, 0.25, 0.20),
    accent_rgb: Vec3 = (0.14, 0.155, 0.125),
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
            "generator": "MW3ProceduralAttachmentBuilder (Godot 4.7.2)",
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
# 1. JAK Glassless Optic (MW3 Season 2 AMP)
# ---------------------------------------------------------------------------

def build_jak_glassless_optic() -> Dict[str, object]:
    """
    Origin (0, 0, 0): bottom center flush on MIL-STD-1913 Picatinny top rail.
    SightAimPoint / LensMesh: (0.0, 0.030, -0.002).
    Rearmost +Z <= +0.033 m (<= 0.035 m behind SightAimPoint, safely < 0.036 m limit).
    STRICTLY OPEN TOP: swept inward-canting side emitter wings with NO top bridge/ring.
    """
    # Shared procedural PBR textures (fine bead-blasted anodized aluminum for close-up 10cm ADS view)
    gunmetal_alb, gunmetal_orm, gunmetal_nrm = make_anodized_metal_textures(
        base_rgb=(0.125, 0.135, 0.155),
        metallic=0.78,
        roughness=0.40,
        grain_strength=0.032,
        aniso_stretch=2,
        seed=101,
        normal_strength=0.50,
        streak_weight=0.14,
    )
    polymer_alb, polymer_orm, polymer_nrm = make_polymer_stipple_textures(
        base_rgb=(0.068, 0.072, 0.082),
        roughness=0.68,
        metallic=0.14,
        seed=127,
        normal_strength=1.2,
    )
    steel_alb, steel_orm, steel_nrm = make_anodized_metal_textures(
        base_rgb=(0.25, 0.27, 0.31),
        metallic=0.88,
        roughness=0.33,
        grain_strength=0.04,
        aniso_stretch=2,
        seed=149,
        normal_strength=0.60,
        streak_weight=0.22,
    )

    materials = {
        "gunmetal": MaterialSpec(
            "JAK_AnodizedGunmetal",
            base_color_png=gunmetal_alb,
            orm_png=gunmetal_orm,
            normal_png=gunmetal_nrm,
            normal_scale=0.65,
        ),
        "polymer": MaterialSpec(
            "JAK_CharcoalPolymer",
            base_color_png=polymer_alb,
            orm_png=polymer_orm,
            normal_png=polymer_nrm,
            normal_scale=0.70,
        ),
        "steel": MaterialSpec(
            "JAK_ParkerizedSteel",
            base_color_png=steel_alb,
            orm_png=steel_orm,
            normal_png=steel_nrm,
            normal_scale=0.65,
        ),
        "soot": MaterialSpec(
            "JAK_OpticalRecess",
            base_color_factor=(0.03, 0.035, 0.045, 1.0),
            metallic_factor=0.1,
            roughness_factor=0.85,
        ),
        "cyan_emitter": MaterialSpec(
            "JAK_CyanEmitter",
            base_color_factor=(0.10, 0.55, 0.85, 1.0),
            metallic_factor=0.15,
            roughness_factor=0.15,
            emissive_factor=(0.16, 0.78, 1.0),
            emissive_strength=3.2,
        ),
    }

    nodes: List[MeshNodeBuilder] = []

    # --- Node 1: Picatinny Rail Clamp Base (y: 0.000 .. 0.009, z: -0.028 .. +0.028) ---
    clamp = MeshNodeBuilder("PicatinnyClamp")

    # Dovetail clamp body extruded along Z with chamfered ends
    def clamp_ring(z_val: float, shrink: float = 0.0) -> List[Vec3]:
        # Real MIL-STD-1913 dovetail jaw profile resting flush at y = 0.000
        # Width 0.026 m at jaw shoulders, undercut at y = 0.0025
        s = shrink
        return [
            (0.0112 - s, 0.000 + s * 0.3, z_val),
            (-0.0112 + s, 0.000 + s * 0.3, z_val),
            (-0.0132 + s, 0.0028, z_val),
            (-0.0132 + s, 0.0074, z_val),
            (-0.0118 + s, 0.0090, z_val),
            (0.0118 - s, 0.0090, z_val),
            (0.0132 - s, 0.0074, z_val),
            (0.0132 - s, 0.0028, z_val),
        ]

    clamp.add_loft(
        "gunmetal",
        [
            clamp_ring(-0.028, 0.0012),
            clamp_ring(-0.0265, 0.0),
            clamp_ring(0.0265, 0.0),
            clamp_ring(0.028, 0.0012),
        ],
        closed=True,
        cap_start=True,
        cap_end=True,
    )
    # Left movable locking bar plate + recoil cross-bolt / QD lug
    clamp.add_chamfered_box("polymer", (-0.0138, 0.0048, 0.000), (0.0026, 0.0056, 0.046), bevel=0.0006)
    # Twin recoil cross-bolts on left flank
    for bz in (-0.015, 0.015):
        clamp.add_hex_bolt("steel", "soot", (-0.0148, 0.0048, bz), (-1.0, 0.0, 0.0), head_r=0.0025, head_h=0.0018, socket_r=0.0013, socket_d=0.0010)
    # Central QD cam lever accent on left flank
    clamp.add_chamfered_box("steel", (-0.0156, 0.0048, 0.000), (0.0022, 0.0038, 0.015), bevel=0.0005)
    # Right side threaded nut bosses
    for bz in (-0.015, 0.015):
        clamp.add_lathe("steel", [(0.0, 0.0023), (0.0010, 0.0023), (0.0013, 0.0018)], origin=(0.0130, 0.0048, bz), axis=(1.0, 0.0, 0.0), segments=6, cap_end=True, smooth_ring=False)
    nodes.append(clamp)

    # --- Node 2: Minimalist Stepped Main Chassis Deck (y: 0.0085 .. 0.0168, z: -0.034 .. +0.031) ---
    chassis = MeshNodeBuilder("ChassisDeck")

    def deck_ring(z_val: float, half_w: float, y_bot: float, y_top: float, cham: float) -> List[Vec3]:
        return [
            (half_w - cham, y_bot, z_val),
            (-half_w + cham, y_bot, z_val),
            (-half_w, y_bot + cham, z_val),
            (-half_w, y_top - cham, z_val),
            (-half_w + cham * 1.15, y_top, z_val),
            (half_w - cham * 1.15, y_top, z_val),
            (half_w, y_top - cham, z_val),
            (half_w, y_bot + cham, z_val),
        ]

    # Tapered futuristic front nose -> wide mid deck -> tapered rear tail (max +Z <= +0.030)
    chassis.add_loft(
        "gunmetal",
        [
            deck_ring(-0.0340, 0.0110, 0.0098, 0.0148, 0.0014),
            deck_ring(-0.0300, 0.0148, 0.0086, 0.0166, 0.0016),
            deck_ring(-0.0180, 0.0166, 0.0085, 0.0168, 0.0016),
            deck_ring(0.0120, 0.0166, 0.0085, 0.0166, 0.0016),
            deck_ring(0.0265, 0.0142, 0.0088, 0.0156, 0.0015),
            deck_ring(0.0295, 0.0112, 0.0102, 0.0144, 0.0012),
        ],
        closed=True,
        cap_start=True,
        cap_end=True,
    )

    # Forward low-profile beveled nose bridge (slopes cleanly downward toward -Z, stays well below sight line!)
    chassis.add_loft(
        "gunmetal",
        [
            deck_ring(-0.0325, 0.0102, 0.0140, 0.0164, 0.0010),
            deck_ring(-0.0250, 0.0134, 0.0155, 0.0184, 0.0011),
            deck_ring(-0.0145, 0.0142, 0.0158, 0.0180, 0.0010),
            deck_ring(-0.0110, 0.0126, 0.0156, 0.0168, 0.0008),
        ],
        closed=True,
        cap_start=True,
        cap_end=True,
    )
    # Recessed dark polymer top optical trough (eliminates specular glare below the dot)
    chassis.add_chamfered_box("polymer", (0.0, 0.0167, -0.003), (0.022, 0.0014, 0.024), bevel=0.0004)
    # Twin recessed charcoal polymer flank panels with diagonal tech ribs
    for side in (-1.0, 1.0):
        chassis.add_chamfered_box("polymer", (side * 0.0166, 0.0126, -0.004), (0.0014, 0.0046, 0.038), bevel=0.0004)
        for rz in (-0.016, -0.010, -0.004, 0.002):
            chassis.add_chamfered_box("gunmetal", (side * 0.0172, 0.0126, rz), (0.0008, 0.0036, 0.0016), bevel=0.0002)
    # Miniature top deck Torx retention screws at four corners
    for sx in (-0.0105, 0.0105):
        for sz in (-0.023, 0.021):
            chassis.add_hex_bolt("steel", "soot", (sx, 0.0162, sz), (0.0, 1.0, 0.0), head_r=0.0013, head_h=0.0007, socket_r=0.0007, socket_d=0.0005)
    nodes.append(chassis)

    # --- Node 3: Rear Emitter Shroud & Micro-Projector (z: +0.008 .. +0.030, y <= 0.0224) ---
    # Max rear +Z = +0.0300 -> 0.0320 m behind SightAimPoint (-0.002), clearing near=0.01 even under max ADS kickback!
    emitter = MeshNodeBuilder("RearEmitterShroud")

    def shroud_ring(z_val: float, half_w: float, y_bot: float, y_top: float, cham: float) -> List[Vec3]:
        return [
            (half_w - cham, y_bot, z_val),
            (-half_w + cham, y_bot, z_val),
            (-half_w, y_bot + cham, z_val),
            (-half_w, y_top - cham, z_val),
            (-half_w + cham * 1.4, y_top, z_val),
            (half_w - cham * 1.4, y_top, z_val),
            (half_w, y_top - cham, z_val),
            (half_w, y_bot + cham, z_val),
        ]

    # Sloped ~22 deg forward housing
    emitter.add_loft(
        "gunmetal",
        [
            shroud_ring(0.0080, 0.0095, 0.0154, 0.0176, 0.0010),
            shroud_ring(0.0125, 0.0114, 0.0152, 0.0198, 0.0012),
            shroud_ring(0.0205, 0.0124, 0.0150, 0.0224, 0.0015),
            shroud_ring(0.0275, 0.0116, 0.0148, 0.0218, 0.0015),
            shroud_ring(0.0298, 0.0092, 0.0146, 0.0196, 0.0012),
        ],
        closed=True,
        cap_start=True,
        cap_end=True,
    )
    # Recessed angled circular micro-projector barrel pointing forward-upward toward (0, 0.030, -0.002)
    proj_axis = v3_norm((0.0, 0.030 - 0.0185, -0.002 - 0.0150))
    proj_origin = (0.0, 0.0178, 0.0160)
    emitter.add_lathe(
        "polymer",
        [
            (0.0, 0.0044),
            (0.0042, 0.0044),
            (0.0052, 0.0038),
            (0.0052, 0.0029),
            (0.0022, 0.0029),
        ],
        origin=proj_origin,
        axis=proj_axis,
        segments=24,
        cap_start=False,
        cap_end=False,
        smooth_ring=True,
    )
    # Deep recessed optical lens face (glowing cyan micro-projector glint)
    emitter.add_lathe(
        "cyan_emitter",
        [
            (0.0024, 0.0026),
            (0.0028, 0.0022),
            (0.0031, 0.0001),
        ],
        origin=proj_origin,
        axis=proj_axis,
        segments=20,
        cap_start=False,
        cap_end=False,
        smooth_ring=True,
    )
    # Rear armor cheek accents + subtle rear status indicator slit (visible to shooter!)
    emitter.add_chamfered_box("polymer", (0.0, 0.0186, 0.0292), (0.011, 0.0026, 0.0014), bevel=0.0003)
    emitter.add_chamfered_box("cyan_emitter", (0.0, 0.0188, 0.0297), (0.0052, 0.0009, 0.0006), bevel=0.00015)
    # Recessed elevation adjustment drum on rear deck top
    emitter.add_lathe(
        "steel",
        [(0.0, 0.0027), (0.0010, 0.0027), (0.0013, 0.0022)],
        origin=(0.0, 0.0218, 0.0235),
        axis=(0.0, 1.0, 0.0),
        segments=20,
        cap_end=True,
    )
    emitter.add_box("soot", (0.0, 0.0231, 0.0235), (0.0034, 0.0004, 0.0006))
    nodes.append(emitter)

    # --- Node 4 & 5: Open Swept Side Emitter Wings (CRITICAL: STRICTLY NO TOP BRIDGE!) ---
    def build_emitter_wing(side: float, node_name: str) -> MeshNodeBuilder:
        wing = MeshNodeBuilder(node_name)
        # Lofted multi-station swept futuristic wing rising from y = 0.0155 to y = 0.0438
        # Sweeps inward ~13 deg as it rises, leaving a ~25 mm completely open top field!
        # Station tuple: (y, x_inner, x_outer, z_front, z_back, front_cham, back_cham)
        wing_specs = [
            (0.0150, 0.0136, 0.0172, -0.0175, 0.0095, 0.0010, 0.0010),
            (0.0185, 0.0148, 0.0186, -0.0170, 0.0092, 0.0011, 0.0011),
            (0.0245, 0.0152, 0.0190, -0.0155, 0.0084, 0.0012, 0.0012),
            (0.0315, 0.0144, 0.0182, -0.0135, 0.0070, 0.0012, 0.0012),
            (0.0385, 0.0132, 0.0168, -0.0112, 0.0052, 0.0011, 0.0011),
            (0.0428, 0.0124, 0.0154, -0.0095, 0.0038, 0.0009, 0.0009),
            (0.0440, 0.0127, 0.0144, -0.0080, 0.0026, 0.0006, 0.0006),
        ]

        stations: List[List[Vec3]] = []
        for y, xi, xo, zf, zb, cf, cb in wing_specs:
            # 8-vertex chamfered airfoil/blade cross-section in XZ plane
            t_in = min(0.0008, (xo - xi) * 0.25)
            ring_2d = [
                (xi + t_in, zf),
                (xo - t_in, zf),
                (xo, zf + cf),
                (xo, zb - cb),
                (xo - t_in, zb),
                (xi + t_in, zb),
                (xi, zb - cb),
                (xi, zf + cf),
            ]
            if side < 0.0:
                ring = [(-px, y, pz) for (px, pz) in reversed(ring_2d)]
            else:
                ring = [(px, y, pz) for (px, pz) in ring_2d]
            stations.append(ring)

        wing.add_loft(
            "gunmetal",
            stations,
            closed=True,
            cap_start=True,
            cap_end=True,
            smooth_ring=False,
        )

        # Outer skeletonized recessed polymer pocket + diagonal armor rib
        # Follows the inward ~13 deg cant angle
        cant_rad = side * math.radians(12.5)

        def wing_local_to_world(p: Vec3, anchor: Vec3) -> Vec3:
            rp = rot_z(p, cant_rad)
            return v3_add(rp, anchor)

        pocket_anchor = (side * 0.0176, 0.0305, -0.0032)
        wing.add_chamfered_box(
            "polymer",
            (0.0, 0.0, 0.0),
            (0.0012, 0.0145, 0.0125),
            bevel=0.0003,
            transform=lambda p: wing_local_to_world(p, pocket_anchor),
        )
        # Outer skeletonized diagonal strut across pocket
        wing.add_chamfered_box(
            "gunmetal",
            (0.0, 0.0, 0.0),
            (0.0016, 0.0140, 0.0022),
            bevel=0.0003,
            transform=lambda p: wing_local_to_world(rot_x(p, math.radians(22.0)), pocket_anchor),
        )
        # Inner holographic micro-emitter diode bezel & glowing cyan slits (facing reticle center!)
        diode_anchor = (side * 0.0142, 0.0302, -0.0026)
        wing.add_chamfered_box(
            "polymer",
            (0.0, 0.0, 0.0),
            (0.0010, 0.0095, 0.0105),
            bevel=0.00025,
            transform=lambda p: wing_local_to_world(p, diode_anchor),
        )
        # Twin crisp horizontal cyan diode emitter slits inside the wing
        for dy in (-0.0018, 0.0018):
            slit_anchor = (side * 0.0138, 0.0302 + dy, -0.0026)
            wing.add_chamfered_box(
                "cyan_emitter",
                (0.0, 0.0, 0.0),
                (0.0007, 0.0011, 0.0076),
                bevel=0.00015,
                transform=lambda p, a=slit_anchor: wing_local_to_world(p, a),
            )
        # Root mounting boss pin
        wing.add_hex_bolt(
            "steel",
            "soot",
            (side * 0.0178, 0.0195, 0.0025),
            (side, 0.0, 0.0),
            head_r=0.0016,
            head_h=0.0009,
            socket_r=0.0008,
            socket_d=0.0006,
        )
        return wing

    nodes.append(build_emitter_wing(-1.0, "LeftEmitterWing"))
    nodes.append(build_emitter_wing(1.0, "RightEmitterWing"))

    # --- Node 6: Turrets, Battery Cap & Tactile Controls ---
    controls = MeshNodeBuilder("TurretsAndControls")
    # Right-flank knurled windage dial (Ø 0.0074 m)
    controls.add_knurled_band(
        "polymer",
        origin=(0.0158, 0.0128, 0.0140),
        axis=(1.0, 0.0, 0.0),
        a0=0.0,
        a1=0.0032,
        r_inner=0.0031,
        r_outer=0.0037,
        teeth=18,
        bevel=0.0004,
    )
    controls.add_lathe(
        "steel",
        [(0.0030, 0.0025), (0.0035, 0.0025), (0.0037, 0.0021)],
        origin=(0.0158, 0.0128, 0.0140),
        axis=(1.0, 0.0, 0.0),
        segments=20,
        cap_end=True,
    )
    controls.add_box("soot", (0.0195, 0.0128, 0.0140), (0.0005, 0.0034, 0.0007))

    # Front-right slotted circular battery compartment cap (Ø 0.0098 m)
    controls.add_knurled_band(
        "gunmetal",
        origin=(0.0145, 0.0130, -0.0205),
        axis=(1.0, 0.0, 0.0),
        a0=0.0,
        a1=0.0030,
        r_inner=0.0044,
        r_outer=0.0049,
        teeth=24,
        bevel=0.0004,
    )
    controls.add_box("soot", (0.0176, 0.0130, -0.0205), (0.0006, 0.0058, 0.0010))

    # Left-flank tactile brightness + / - button bezel
    controls.add_chamfered_box("polymer", (-0.0168, 0.0130, -0.0185), (0.0018, 0.0048, 0.0135), bevel=0.0004)
    for bz in (-0.0218, -0.0152):
        controls.add_chamfered_box("steel", (-0.0176, 0.0130, bz), (0.0010, 0.0028, 0.0042), bevel=0.0003)
    nodes.append(controls)

    out_path = ROOT_DIR / "Assets" / "Attachments" / "jak_glassless_optic" / "jak_glassless_optic.glb"
    stats = write_glb(out_path, "JAKGlasslessOptic", nodes, materials)
    validate_glb(out_path)
    return stats


# ---------------------------------------------------------------------------
# 2. Paracord Grip (MW3 Season 5 Underbarrel)
# ---------------------------------------------------------------------------

def build_paracord_grip() -> Dict[str, object]:
    """
    Origin (0, 0, 0): top center flush against bottom underbarrel rail (y = 0.000),
    extending downward along -Y to y = -0.078 m.
    Features:
      - Chamfered Picatinny/M-LOK clamp with twin recessed Allen cross-bolts
      - Skeletonized 16-deg forward-canted dark metal core + flared ergonomic front handstop lip
      - 11 sculpted helical 3D 550 paracord coils + rear braided cobra-weave spine + tucked tails
      - Woven 550 paracord herringbone PBR baseColor, ORM, and normal map
      - Beveled matte polymer bottom pommel endcap with hex retention screw
    """
    core_alb, core_orm, core_nrm = make_anodized_metal_textures(
        base_rgb=(0.095, 0.102, 0.115),
        metallic=0.72,
        roughness=0.44,
        grain_strength=0.055,
        seed=201,
    )
    polymer_alb, polymer_orm, polymer_nrm = make_polymer_stipple_textures(
        base_rgb=(0.075, 0.078, 0.086),
        roughness=0.72,
        metallic=0.08,
        seed=223,
    )
    steel_alb, steel_orm, steel_nrm = make_anodized_metal_textures(
        base_rgb=(0.24, 0.26, 0.29),
        metallic=0.88,
        roughness=0.34,
        grain_strength=0.06,
        seed=241,
    )
    cord_alb, cord_orm, cord_nrm = make_paracord_weave_textures(
        base_rgb=(0.255, 0.275, 0.220),    # tactical dark olive-drab / charcoal contrast
        accent_rgb=(0.135, 0.148, 0.120),
    )

    materials = {
        "core_metal": MaterialSpec(
            "Paracord_AnodizedCore",
            base_color_png=core_alb,
            orm_png=core_orm,
            normal_png=core_nrm,
            normal_scale=0.85,
        ),
        "polymer": MaterialSpec(
            "Paracord_MattePolymer",
            base_color_png=polymer_alb,
            orm_png=polymer_orm,
            normal_png=polymer_nrm,
            normal_scale=0.9,
        ),
        "steel": MaterialSpec(
            "Paracord_SteelHardware",
            base_color_png=steel_alb,
            orm_png=steel_orm,
            normal_png=steel_nrm,
            normal_scale=0.8,
        ),
        "soot": MaterialSpec(
            "Paracord_Recess",
            base_color_factor=(0.025, 0.028, 0.032, 1.0),
            metallic_factor=0.1,
            roughness_factor=0.90,
        ),
        "paracord": MaterialSpec(
            "Paracord_550NylonWeave",
            base_color_png=cord_alb,
            orm_png=cord_orm,
            normal_png=cord_nrm,
            normal_scale=1.35,
        ),
    }

    cant_tan = math.tan(math.radians(16.0))

    def grip_center_z(y: float) -> float:
        # Grip body tilts 16 deg forward (-Z) as it descends from y = -0.012
        drop = max(0.0, -y - 0.012)
        return -0.002 - drop * cant_tan

    nodes: List[MeshNodeBuilder] = []

    # --- Node 1: Top Rail Mount Clamp (y: 0.000 .. -0.012, z: -0.034 .. +0.034, w: 0.027 m) ---
    mount = MeshNodeBuilder("RailMountClamp")

    def saddle_ring(z_val: float, shrink: float = 0.0) -> List[Vec3]:
        s = shrink
        # Flat top flush at y = 0.000; chamfered Picatinny/M-LOK saddle down to y = -0.012
        return [
            (0.0112 - s, 0.000, z_val),
            (-0.0112 + s, 0.000, z_val),
            (-0.0135 + s, -0.0026, z_val),
            (-0.0135 + s, -0.0094, z_val),
            (-0.0114 + s, -0.0120 + s * 0.3, z_val),
            (0.0114 - s, -0.0120 + s * 0.3, z_val),
            (0.0135 - s, -0.0094, z_val),
            (0.0135 - s, -0.0026, z_val),
        ]

    mount.add_loft(
        "core_metal",
        [
            saddle_ring(-0.0340, 0.0014),
            saddle_ring(-0.0320, 0.0),
            saddle_ring(0.0320, 0.0),
            saddle_ring(0.0340, 0.0014),
        ],
        closed=True,
        cap_start=True,
        cap_end=True,
    )
    # Left clamp plate relief seam + twin Allen cross-bolts
    mount.add_chamfered_box("polymer", (-0.0136, -0.0060, 0.0), (0.0016, 0.0058, 0.056), bevel=0.0004)
    for bz in (-0.018, 0.018):
        mount.add_hex_bolt("steel", "soot", (-0.0142, -0.0060, bz), (-1.0, 0.0, 0.0), head_r=0.0026, head_h=0.0017, socket_r=0.0014, socket_d=0.0010)
        mount.add_lathe("steel", [(0.0, 0.0024), (0.0009, 0.0024), (0.0012, 0.0019)], origin=(0.0133, -0.0060, bz), axis=(1.0, 0.0, 0.0), segments=6, cap_end=True, smooth_ring=False)

    # Rear subtle ergonomic beavertail tang extending smoothly to z = +0.044
    def tang_ring(z_val: float, hw: float, y_top: float, y_bot: float, ch: float) -> List[Vec3]:
        return [
            (hw - ch, y_top, z_val),
            (-hw + ch, y_top, z_val),
            (-hw, y_top - ch, z_val),
            (-hw, y_bot + ch, z_val),
            (-hw + ch, y_bot, z_val),
            (hw - ch, y_bot, z_val),
            (hw, y_bot + ch, z_val),
            (hw, y_top - ch, z_val),
        ]

    mount.add_loft(
        "core_metal",
        [
            tang_ring(0.028, 0.0118, -0.0015, -0.0125, 0.0014),
            tang_ring(0.038, 0.0102, -0.0018, -0.0110, 0.0014),
            tang_ring(0.045, 0.0072, -0.0024, -0.0078, 0.0012),
        ],
        closed=True,
        cap_start=True,
        cap_end=True,
    )
    nodes.append(mount)

    # --- Node 2: Skeletonized Angled Metal Core + Flared Front Handstop Lip ---
    core = MeshNodeBuilder("SkeletonizedCore")

    # Lofted octagonal skeletonized core descending at 16 deg forward cant (y: -0.010 .. -0.070)
    def core_ring(y: float, rx: float, rz_front: float, rz_back: float, cham: float) -> List[Vec3]:
        zc = grip_center_z(y)
        zf = zc - rz_front
        zb = zc + rz_back
        return [
            (rx - cham, y, zf),
            (-rx + cham, y, zf),
            (-rx, y, zf + cham),
            (-rx, y, zb - cham),
            (-rx + cham, y, zb),
            (rx - cham, y, zb),
            (rx, y, zb - cham),
            (rx, y, zf + cham),
        ]

    core.add_loft(
        "core_metal",
        [
            core_ring(-0.010, 0.0124, 0.024, 0.022, 0.0026),
            core_ring(-0.017, 0.0128, 0.021, 0.019, 0.0028),
            core_ring(-0.022, 0.0112, 0.0155, 0.0150, 0.0024),
            core_ring(-0.044, 0.0120, 0.0165, 0.0158, 0.0026),
            core_ring(-0.064, 0.0114, 0.0156, 0.0150, 0.0024),
            core_ring(-0.070, 0.0124, 0.0168, 0.0160, 0.0026),
        ],
        closed=True,
        cap_start=True,
        cap_end=True,
    )

    # Exposed skeletonized top collar lightening pockets (dark recessed slots on left & right flanks)
    for side in (-1.0, 1.0):
        core.add_chamfered_box("soot", (side * 0.0126, -0.0148, -0.004), (0.0014, 0.0038, 0.018), bevel=0.0004)
        # Front vertical skeletonized spine rib peeking cleanly at the front collar
        core.add_chamfered_box(
            "core_metal",
            (side * 0.0075, -0.0175, -0.0235),
            (0.0026, 0.0075, 0.0045),
            bevel=0.0005,
        )

    # Flared Ergonomic Front Handstop Lip (sweeping forward-downward to z = -0.056, y = -0.026)
    def handstop_ring(t: float) -> List[Vec3]:
        # t in [0..1] from clamp underside forward-downward to curved handstop index tip
        z_center = -0.022 - t * 0.032
        y_top = -0.004 - (t ** 1.4) * 0.015
        y_bot = -0.017 - math.sin(t * math.pi * 0.72) * 0.0125
        hw = 0.0126 - t * 0.0038
        ch = 0.0020 * (1.0 - 0.3 * t)
        return [
            (hw - ch, y_top, z_center),
            (-hw + ch, y_top, z_center),
            (-hw, y_top - ch, z_center),
            (-hw, y_bot + ch, z_center),
            (-hw + ch, y_bot, z_center),
            (hw - ch, y_bot, z_center),
            (hw, y_bot + ch, z_center),
            (hw, y_top - ch, z_center),
        ]

    hs_stations = [handstop_ring(i / 6.0) for i in range(7)]
    core.add_loft("core_metal", hs_stations, closed=True, cap_start=True, cap_end=True)
    # Textured front grip serrations on handstop face
    for k in range(3):
        frac = 0.35 + k * 0.22
        zz = -0.022 - frac * 0.032
        yy = -0.017 - math.sin(frac * math.pi * 0.72) * 0.0125
        core.add_chamfered_box("polymer", (0.0, yy - 0.0004, zz), (0.014, 0.0014, 0.0022), bevel=0.0003)
    nodes.append(core)

    # --- Node 3: Sculpted 3D 550 Paracord Helical Wrap + Rear Cobra-Weave Seam ---
    wrap = MeshNodeBuilder("ParacordWrap550")

    # Continuous 11-turn tightly wound 3D helical paracord coil around the canted core
    # y spans -0.0185 .. -0.0645 (height 0.046 m, 11 turns => pitch 0.00418 m, cord diam ~0.0045 m)
    turns = 11.0
    steps_per_turn = 34
    total_steps = int(turns * steps_per_turn)
    y_top_wrap = -0.0188
    y_bot_wrap = -0.0642

    helix_pts: List[Vec3] = []
    for i in range(total_steps + 1):
        t = i / total_steps
        theta = t * turns * math.pi * 2.0
        y = y_top_wrap + (y_bot_wrap - y_top_wrap) * t
        zc = grip_center_z(y)
        # Subtle ergonomic palm swell in the middle of the grip + realistic cord tension profile
        swell = 1.0 + 0.085 * math.sin(t * math.pi)
        # Oval cross-section: outer wrap width ~0.034 m (rx_center = 0.0146 + cord_r 0.0024 = 0.0170)
        # Outer wrap depth ~0.040 m (rz_center = 0.0176 + cord_r 0.0024 = 0.0200)
        # Slight squircle shaping so cord hugs the chamfered core snugly
        c_th = math.cos(theta)
        s_th = math.sin(theta)
        sq = 1.0 + 0.04 * (c_th * c_th * s_th * s_th * 4.0)
        rx_wrap = 0.0145 * swell * sq
        rz_wrap = 0.0174 * swell * sq
        # Tiny organic hand-wrapped irregularity (+/- 0.15 mm)
        organic = 1.0 + 0.009 * math.sin(theta * 3.0 + t * 17.0)
        px = rx_wrap * c_th * organic
        pz = zc + rz_wrap * s_th * organic
        helix_pts.append((px, y, pz))

    def radial_out_hint(idx: int, pt: Vec3, _tan: Vec3) -> Vec3:
        zc = grip_center_z(pt[1])
        return v3_norm((pt[0], 0.0, pt[2] - zc), (1.0, 0.0, 0.0))

    wrap.add_swept_tube(
        "paracord",
        helix_pts,
        rx=0.00235,
        ry=0.00225,
        radial_segments=10,
        uv_u_per_meter=42.0,
        uv_v_repeats=1.0,
        cap_start=True,
        cap_end=True,
        up_hint=radial_out_hint,
    )

    # Rear vertical cobra-weave / whipping seam along +Z spine (9 interlocking braided crossover bights)
    num_knots = 9
    for k in range(num_knots):
        tk = (k + 0.5) / num_knots
        yk = y_top_wrap + (y_bot_wrap - y_top_wrap) * tk
        zc = grip_center_z(yk)
        swell = 1.0 + 0.085 * math.sin(tk * math.pi)
        z_back = zc + 0.0178 * swell
        sgn = 1.0 if (k % 2 == 0) else -1.0
        # Sculpted knotted S-bight crossing over the rear spine
        bight: List[Vec3] = []
        for j in range(13):
            u = j / 12.0  # 0..1 from left side over rear spine to right side
            ang = (u - 0.5) * math.pi
            bx = math.sin(ang) * 0.0068 * sgn
            bz = z_back + math.cos(ang) * 0.0026 + 0.0005
            by = yk + (u - 0.5) * 0.0026 + 0.0008 * math.sin(u * math.pi)
            bight.append((bx, by, bz))
        wrap.add_swept_tube(
            "paracord",
            bight,
            rx=0.00205,
            ry=0.00185,
            radial_segments=8,
            uv_u_per_meter=44.0,
            uv_v_repeats=1.0,
            cap_start=True,
            cap_end=True,
        )

    # Top & bottom tucked cord tail ends feeding cleanly into the skeletonized frame tie-off slots
    top_tail = [
        (0.0095, -0.0188, grip_center_z(-0.0188) + 0.0145),
        (0.0075, -0.0172, grip_center_z(-0.0172) + 0.0162),
        (0.0030, -0.0155, grip_center_z(-0.0155) + 0.0158),
        (0.0000, -0.0142, grip_center_z(-0.0142) + 0.0120),
    ]
    wrap.add_swept_tube("paracord", top_tail, rx=0.0021, ry=0.0020, radial_segments=8, uv_u_per_meter=42.0)

    bot_tail = [
        (-0.0085, -0.0642, grip_center_z(-0.0642) + 0.0145),
        (-0.0060, -0.0658, grip_center_z(-0.0658) + 0.0158),
        (-0.0015, -0.0672, grip_center_z(-0.0672) + 0.0145),
        (0.0000, -0.0680, grip_center_z(-0.0680) + 0.0105),
    ]
    wrap.add_swept_tube("paracord", bot_tail, rx=0.0021, ry=0.0020, radial_segments=8, uv_u_per_meter=42.0)
    nodes.append(wrap)

    # --- Node 4: Bottom Pommel Endcap (y: -0.066 .. -0.078) ---
    pommel = MeshNodeBuilder("BottomPommelCap")

    def cap_ring(y: float, rx: float, rz: float, cham: float) -> List[Vec3]:
        zc = grip_center_z(y)
        return [
            (rx - cham, y, zc - rz),
            (-rx + cham, y, zc - rz),
            (-rx, y, zc - rz + cham),
            (-rx, y, zc + rz - cham),
            (-rx + cham, y, zc + rz),
            (rx - cham, y, zc + rz),
            (rx, y, zc + rz - cham),
            (rx, y, zc - rz + cham),
        ]

    pommel.add_loft(
        "polymer",
        [
            cap_ring(-0.0660, 0.0142, 0.0176, 0.0032),
            cap_ring(-0.0685, 0.0152, 0.0188, 0.0034),
            cap_ring(-0.0745, 0.0146, 0.0180, 0.0034),
            cap_ring(-0.0780, 0.0114, 0.0144, 0.0028),
        ],
        closed=True,
        cap_start=True,
        cap_end=True,
    )
    # Recessed hex retention screw centered on the underside of the pommel
    zc_bot = grip_center_z(-0.0780)
    pommel.add_hex_bolt(
        "steel",
        "soot",
        (0.0, -0.0772, zc_bot),
        (0.0, -1.0, 0.0),
        head_r=0.0036,
        head_h=0.0011,
        socket_r=0.0018,
        socket_d=0.0010,
    )
    nodes.append(pommel)

    out_path = ROOT_DIR / "Assets" / "Attachments" / "paracord_grip" / "paracord_grip.glb"
    stats = write_glb(out_path, "ParacordGrip", nodes, materials)
    validate_glb(out_path)
    return stats


# ---------------------------------------------------------------------------
# 3. Quartermaster Suppressor (MW3 Season 5 Muzzle)
# ---------------------------------------------------------------------------

def build_quartermaster_suppressor() -> Dict[str, object]:
    """
    Origin (0, 0, 0): rear QD collar barrel shoulder; extends forward along -Z to z = -0.172 m.
    MuzzlePoint in .tscn: (0.0, 0.0, -0.175).
    Signature MW3 chunky hybrid flow-through suppressor + ported compensator:
      - Rear QD collar (Ø 0.038 m) with steel ratchet ring, knurled grip band & wrench flats
      - Rear stepped blast expansion sleeve transitioning to chunky 0.048 x 0.050 m boxy-octagonal body
      - Mid-body with REAL physically open lateral recoil ports (3 bays x 2 sides) & 2 top compensator slots
        exposing the gleaming brushed raw-steel lathed inner baffle core cylinder!
      - Heavy tapered front flow-through endcap with 8 radial forward exhaust vents + deep Ø 0.011 m bore
    """
    cerakote_alb, cerakote_orm, cerakote_nrm = make_anodized_metal_textures(
        base_rgb=(0.105, 0.112, 0.125),
        metallic=0.64,
        roughness=0.48,
        grain_strength=0.055,
        aniso_stretch=2,
        seed=307,
    )
    steel_alb, steel_orm, steel_nrm = make_heat_tinted_steel_textures()
    soot_alb, soot_orm, soot_nrm = make_polymer_stipple_textures(
        base_rgb=(0.035, 0.038, 0.042),
        roughness=0.92,
        metallic=0.10,
        seed=337,
    )

    materials = {
        "cerakote": MaterialSpec(
            "QM_CerakoteShroud",
            base_color_png=cerakote_alb,
            orm_png=cerakote_orm,
            normal_png=cerakote_nrm,
            normal_scale=0.9,
        ),
        "raw_steel": MaterialSpec(
            "QM_BrushedRawSteelCore",
            base_color_png=steel_alb,
            orm_png=steel_orm,
            normal_png=steel_nrm,
            normal_scale=1.05,
        ),
        "soot": MaterialSpec(
            "QM_CarbonSootInterior",
            base_color_png=soot_alb,
            orm_png=soot_orm,
            normal_png=soot_nrm,
            normal_scale=0.7,
        ),
    }

    nodes: List[MeshNodeBuilder] = []

    # Shared boxy-octagonal shroud dimensions: 0.048 m (X) x 0.050 m (Y)
    HW = 0.0240
    HH = 0.0250
    CHAM = 0.0076

    def oct_profile(hw: float, hh: float, ch: float, z_val: float) -> List[Vec3]:
        # 8 vertices CCW looking from +Z toward -Z
        return [
            (hw - ch, hh, z_val),      # 0 top-right
            (-hw + ch, hh, z_val),     # 1 top-left
            (-hw, hh - ch, z_val),     # 2 left-top
            (-hw, -hh + ch, z_val),    # 3 left-bot
            (-hw + ch, -hh, z_val),    # 4 bot-left
            (hw - ch, -hh, z_val),     # 5 bot-right
            (hw, -hh + ch, z_val),     # 6 right-bot
            (hw, hh - ch, z_val),      # 7 right-top
        ]

    # --- Node 1: Rear QD Mounting Collar (z: 0.000 .. -0.026, Ø 0.038 m) ---
    # Note: axis = (0, 0, -1) so positive axial coordinates a = -z increase forward,
    # giving exact outward normals for exterior profiles and inward normals when a decreases!
    qd = MeshNodeBuilder("QDMountCollar")
    # Rear shoulder & barrel socket sleeve (continuous outer + inner bore profile)
    qd.add_lathe(
        "cerakote",
        [
            (0.0000, 0.0110),
            (0.0000, 0.0165),
            (0.0018, 0.0185),
            (0.0036, 0.0185),
        ],
        origin=(0.0, 0.0, 0.0),
        axis=(0.0, 0.0, -1.0),
        segments=32,
        cap_start=False,
        cap_end=False,
    )
    # Dark inner barrel mounting socket recess at rear face (a: 0.012 -> 0.000, inner cavity)
    qd.add_lathe(
        "soot",
        [
            (0.0120, 0.0001),
            (0.0120, 0.0110),
            (0.0000, 0.0110),
        ],
        origin=(0.0, 0.0, 0.0),
        axis=(0.0, 0.0, -1.0),
        segments=24,
    )
    # Brushed-steel QD ratchet locking teeth ring (signature silver accent at rear collar!)
    qd.add_knurled_band(
        "raw_steel",
        origin=(0.0, 0.0, 0.0),
        axis=(0.0, 0.0, -1.0),
        a0=0.0032,
        a1=0.0108,
        r_inner=0.0176,
        r_outer=0.0193,
        teeth=24,
        bevel=0.0006,
    )
    # Dark Cerakote knurled tactical grip collar
    qd.add_knurled_band(
        "cerakote",
        origin=(0.0, 0.0, 0.0),
        axis=(0.0, 0.0, -1.0),
        a0=0.0108,
        a1=0.0205,
        r_inner=0.0180,
        r_outer=0.0192,
        teeth=30,
        bevel=0.0005,
    )
    # Wrench flat hub & transition ring (z: -0.0205 .. -0.0265)
    qd.add_loft(
        "cerakote",
        [
            oct_profile(0.0188, 0.0194, 0.0068, -0.0205),
            oct_profile(0.0192, 0.0198, 0.0070, -0.0255),
            oct_profile(0.0186, 0.0192, 0.0068, -0.0265),
        ],
        closed=True,
        cap_start=True,
        cap_end=True,
    )
    # QD locking lever latch on right-bottom flank
    qd.add_chamfered_box("raw_steel", (0.0188, -0.0055, -0.0135), (0.0036, 0.0064, 0.0145), bevel=0.0006)
    nodes.append(qd)

    # --- Node 2: Rear Blast Expansion Section (z: -0.026 .. -0.068) ---
    blast = MeshNodeBuilder("RearBlastSection")
    # Exposed brushed-steel expansion flange ring (gives sharp silver contrast ring behind the shroud)
    blast.add_lathe(
        "raw_steel",
        [
            (0.0260, 0.0192),
            (0.0278, 0.0218),
            (0.0325, 0.0218),
            (0.0340, 0.0206),
        ],
        origin=(0.0, 0.0, 0.0),
        axis=(0.0, 0.0, -1.0),
        segments=32,
        cap_start=False,
        cap_end=False,
    )
    # Stepped transition into chunky 0.048 x 0.050 m boxy-octagonal blast shroud
    blast.add_loft(
        "cerakote",
        [
            oct_profile(0.0206, 0.0214, 0.0074, -0.0330),
            oct_profile(0.0238, 0.0248, 0.0078, -0.0365),
            oct_profile(HW, HH, CHAM, -0.0665),
            oct_profile(HW - 0.0008, HH - 0.0008, CHAM, -0.0680),
        ],
        closed=True,
        cap_start=True,
        cap_end=True,
    )
    # Longitudinal machined cooling flutes / relief ribs on all 4 cardinal faces
    for side in (-1.0, 1.0):
        # Recessed dark flute channels + raised twin guide rails on left/right
        blast.add_chamfered_box("soot", (side * (HW - 0.0003), 0.0, -0.051), (0.0012, 0.014, 0.022), bevel=0.0004)
        for dy in (-0.0105, 0.0105):
            blast.add_chamfered_box("cerakote", (side * (HW + 0.0005), dy, -0.051), (0.0014, 0.0040, 0.024), bevel=0.0004)
        # Retention Allen pins on sides
        blast.add_hex_bolt("raw_steel", "soot", (side * HW, 0.0, -0.0385), (side, 0.0, 0.0), head_r=0.0019, head_h=0.0009, socket_r=0.0010, socket_d=0.0007)
    # Top & bottom flutes
    for sy in (-1.0, 1.0):
        blast.add_chamfered_box("soot", (0.0, sy * (HH - 0.0003), -0.051), (0.012, 0.0012, 0.022), bevel=0.0004)
        for dx in (-0.0095, 0.0095):
            blast.add_chamfered_box("cerakote", (dx, sy * (HH + 0.0005), -0.051), (0.0038, 0.0014, 0.024), bevel=0.0004)
    nodes.append(blast)

    # --- Node 3: Brushed Raw-Steel Inner Baffle Core (VISIBLE THROUGH OPEN PORTS!) ---
    core = MeshNodeBuilder("InnerBaffleCore")
    # Cylindrical raw-steel/heat-tinted core (Ø 0.0388 m max) running a = 0.062 .. 0.146 (z = -0.062 .. -0.146)
    # Sculpted with aggressive circumferential baffle collars & gas-expansion grooves aligned to the 3 port bays!
    baffle_profile: List[Tuple[float, float]] = [(0.062, 0.0186)]
    bay_centers_a = (0.081, 0.105, 0.129)
    for ac in bay_centers_a:
        # Increasing a = moving forward along -Z
        baffle_profile.extend([
            (ac - 0.0105, 0.0193),
            (ac - 0.0085, 0.0193),
            (ac - 0.0070, 0.0160),
            (ac - 0.0032, 0.0160),
            (ac - 0.0018, 0.0192),
            (ac + 0.0018, 0.0192),
            (ac + 0.0032, 0.0160),
            (ac + 0.0070, 0.0160),
            (ac + 0.0085, 0.0193),
            (ac + 0.0105, 0.0193),
        ])
    baffle_profile.append((0.146, 0.0186))
    core.add_lathe(
        "raw_steel",
        baffle_profile,
        origin=(0.0, 0.0, 0.0),
        axis=(0.0, 0.0, -1.0),
        segments=36,
        cap_start=True,
        cap_end=True,
        smooth_ring=True,
        uv_scale=16.0,
    )
    # Dark carbon-soot inner gas-bleed slot accents recessed into the baffle groove walls (lateral & top)
    for ac in bay_centers_a:
        zc = -ac
        for dz in (-0.0051, 0.0051):
            for side in (-1.0, 1.0):
                core.add_chamfered_box("soot", (side * 0.0161, 0.0, zc + dz), (0.0010, 0.0105, 0.0030), bevel=0.00025)
            core.add_chamfered_box("soot", (0.0, 0.0161, zc + dz), (0.0095, 0.0010, 0.0030), bevel=0.00025)
    nodes.append(core)

    # --- Node 4: Outer Ported Boxy-Octagonal Shroud Skeleton (z: -0.066 .. -0.144) ---
    shroud = MeshNodeBuilder("PortedOuterShroud")

    def add_hollow_oct_rib(z0: float, z1: float, hw_out: float, hh_out: float, ch_out: float, r_in: float = 0.0198) -> None:
        """Build a chunky circumferential octagonal bulkhead rib with a real circular/octagonal inner bore."""
        buf = shroud.mat("cerakote")
        b = 0.0008
        # 8-vertex outer profile & 8-vertex inner octagon clearing the R=0.0193 steel core
        out_f = oct_profile(hw_out - b, hh_out - b, ch_out, z0)
        out_m0 = oct_profile(hw_out, hh_out, ch_out, z0 - b)
        out_m1 = oct_profile(hw_out, hh_out, ch_out, z1 + b)
        out_b = oct_profile(hw_out - b, hh_out - b, ch_out, z1)

        # Inner ring matches angular order of oct_profile (indices 0..7)
        in_angles = [
            math.radians(67.5),
            math.radians(112.5),
            math.radians(157.5),
            math.radians(202.5),
            math.radians(247.5),
            math.radians(292.5),
            math.radians(337.5),
            math.radians(22.5),
        ]
        in_f = [(math.cos(a) * r_in, math.sin(a) * r_in, z0) for a in in_angles]
        in_b = [(math.cos(a) * r_in, math.sin(a) * r_in, z1) for a in in_angles]

        # Outer chamfered band
        shroud.add_loft("cerakote", [out_f, out_m0, out_m1, out_b], closed=True, cap_start=False, cap_end=False)
        # Inner bore wall facing inward
        shroud.add_loft("cerakote", [in_f, in_b], closed=True, cap_start=False, cap_end=False, flip=True)
        # Annular rear (+Z = z0) and front (-Z = z1) faces
        for i in range(8):
            ii = (i + 1) % 8
            # z0 face points +Z
            p0, p1, p2, p3 = out_f[i], out_f[ii], in_f[ii], in_f[i]
            if v3_cross(v3_sub(p1, p0), v3_sub(p2, p0))[2] < 0.0:
                buf.add_flat_quad(p0, p3, p2, p1, uv_scale=12.0)
            else:
                buf.add_flat_quad(p0, p1, p2, p3, uv_scale=12.0)
            # z1 face points -Z
            q0, q1, q2, q3 = out_b[i], out_b[ii], in_b[ii], in_b[i]
            if v3_cross(v3_sub(q1, q0), v3_sub(q2, q0))[2] > 0.0:
                buf.add_flat_quad(q0, q3, q2, q1, uv_scale=12.0)
            else:
                buf.add_flat_quad(q0, q1, q2, q3, uv_scale=12.0)

    # 4 heavy raised circumferential reinforcing bulkhead ribs framing the 3 port bays
    rib_spans = (
        (-0.0660, -0.0725),
        (-0.0895, -0.0965),
        (-0.1135, -0.1205),
        (-0.1375, -0.1440),
    )
    for rz0, rz1 in rib_spans:
        add_hollow_oct_rib(rz0, rz1, HW + 0.0009, HH + 0.0009, CHAM + 0.0003, r_in=0.0198)

    # 3 Port Bays: REAL physically open lateral recoil ports (left & right) + 2 open top compensator slots!
    bay_spans = (
        (-0.0720, -0.0900, True),   # Bay 0: open sides + open top vent slot
        (-0.0960, -0.1140, True),   # Bay 1: open sides + open top vent slot
        (-0.1200, -0.1380, False),  # Bay 2: open sides + bridged top armor plate
    )

    for bz0, bz1, open_top in bay_spans:
        # 4 longitudinal chamfered corner armor beams (leaving X=±0.024 lateral ports wide open from y=-0.0145..+0.0155!)
        # Top-right & top-left corner beams
        for sx in (-1.0, 1.0):
            # Upper corner armor beam (spans x: sx*(0.0108..0.0240), y: +0.0155..+0.0250)
            beam_top_2d = [
                (sx * 0.0108, 0.0250),
                (sx * (HW - CHAM), 0.0250),
                (sx * HW, HH - CHAM),
                (sx * HW, 0.0152),
                (sx * 0.0195, 0.0152),
                (sx * 0.0160, 0.0195),
                (sx * 0.0108, 0.0212),
            ]
            if sx < 0.0:
                beam_top_2d = list(reversed(beam_top_2d))
            shroud.add_loft(
                "cerakote",
                [
                    [(px, py, bz0) for (px, py) in beam_top_2d],
                    [(px, py, bz1) for (px, py) in beam_top_2d],
                ],
                closed=True,
                cap_start=True,
                cap_end=True,
            )

            # Lower corner armor beam (spans x: sx*(0.0110..0.0240), y: -0.0250..-0.0148)
            beam_bot_2d = [
                (sx * 0.0110, -0.0250),
                (sx * (HW - CHAM), -0.0250),
                (sx * HW, -(HH - CHAM)),
                (sx * HW, -0.0148),
                (sx * 0.0195, -0.0148),
                (sx * 0.0158, -0.0195),
                (sx * 0.0110, -0.0210),
            ]
            if sx > 0.0:
                beam_bot_2d = list(reversed(beam_bot_2d))
            shroud.add_loft(
                "cerakote",
                [
                    [(px, py, bz0) for (px, py) in beam_bot_2d],
                    [(px, py, bz1) for (px, py) in beam_bot_2d],
                ],
                closed=True,
                cap_start=True,
                cap_end=True,
            )

        # Solid bottom structural spine bridging lower corner beams across every bay
        z_mid = (bz0 + bz1) * 0.5
        z_len = abs(bz1 - bz0) + 0.001
        shroud.add_chamfered_box("cerakote", (0.0, -0.0230, z_mid), (0.024, 0.0040, z_len), bevel=0.0005)
        # Raised bottom heat-sink spine rib
        shroud.add_chamfered_box("cerakote", (0.0, -0.0250, z_mid), (0.010, 0.0016, z_len - 0.003), bevel=0.0004)

        if not open_top:
            # Bay 2 top armor bridge with chamfered gas-vent accents
            shroud.add_chamfered_box("cerakote", (0.0, 0.0231, z_mid), (0.0235, 0.0038, z_len), bevel=0.0005)
            shroud.add_chamfered_box("soot", (0.0, 0.0249, z_mid), (0.010, 0.0008, z_len - 0.006), bevel=0.0002)

    # Small recessed structural bolts on the 45-degree chamfered corner facets at front & rear bulkheads
    for rz in (-0.0692, -0.1408):
        for sx in (-1.0, 1.0):
            for sy in (-1.0, 1.0):
                n_dir = v3_norm((sx, sy, 0.0))
                bx = sx * (HW - CHAM * 0.5)
                by = sy * (HH - CHAM * 0.5)
                shroud.add_hex_bolt("raw_steel", "soot", (bx, by, rz), n_dir, head_r=0.0016, head_h=0.0007, socket_r=0.0008, socket_d=0.0005)
    nodes.append(shroud)

    # --- Node 5: Front Flow-Through Endcap (z: -0.142 .. -0.172, deep Ø 0.011 m bore + 8 radial exhaust vents) ---
    front = MeshNodeBuilder("FrontFlowThroughEndcap")

    # Tapered boxy-octagonal outer front shell (hollow around Ø 0.0336 m front crown recess)
    front_ring_outer = [
        oct_profile(HW, HH, CHAM, -0.1420),
        oct_profile(HW - 0.0006, HH - 0.0006, CHAM, -0.1550),
        oct_profile(0.0218, 0.0226, 0.0074, -0.1680),
        oct_profile(0.0204, 0.0212, 0.0070, -0.1720),
    ]
    front.add_loft("cerakote", front_ring_outer, closed=True, cap_start=True, cap_end=False)

    # Watertight annular front face connecting 8-vertex outer octagonal rim (z = -0.172)
    # to exact 32-segment circular crown recess (R = 0.0168)
    outer_rim = front_ring_outer[-1]
    buf_f = front.mat("cerakote")
    crown_r = 0.0168
    u_f, v_f, _ = basis_from_axis((0.0, 0.0, -1.0))
    circ_32: List[Tuple[float, Vec3]] = []
    for i in range(32):
        ang_l = math.pi * 2.0 * i / 32.0
        px = (u_f[0] * math.cos(ang_l) + v_f[0] * math.sin(ang_l)) * crown_r
        py = (u_f[1] * math.cos(ang_l) + v_f[1] * math.sin(ang_l)) * crown_r
        circ_32.append((math.atan2(py, px) % (math.pi * 2.0), (px, py, -0.1720)))
    circ_32.sort(key=lambda item: item[0])
    circ_pts = [pt for _, pt in circ_32]

    # Pair each octagonal vertex with its nearest circular vertex index, then bridge every arc cleanly
    oct_angles = [math.atan2(p[1], p[0]) % (math.pi * 2.0) for p in outer_rim]
    oct_sorted = sorted(zip(oct_angles, outer_rim), key=lambda item: item[0])
    oct_pts = [pt for _, pt in oct_sorted]
    anchor_ci: List[int] = []
    for ang_o, _ in oct_sorted:
        best_i = min(
            range(32),
            key=lambda ci: min(abs(circ_32[ci][0] - ang_o), math.pi * 2.0 - abs(circ_32[ci][0] - ang_o)),
        )
        anchor_ci.append(best_i)

    def add_front_tri_nz(a: Vec3, b: Vec3, c: Vec3) -> None:
        if v3_cross(v3_sub(b, a), v3_sub(c, a))[2] > 0.0:
            buf_f.add_flat_tri(a, c, b, uv_scale=14.0)
        else:
            buf_f.add_flat_tri(a, b, c, uv_scale=14.0)

    for k in range(8):
        kn = (k + 1) % 8
        ci0 = anchor_ci[k]
        ci1 = anchor_ci[kn]
        o0 = oct_pts[k]
        o1 = oct_pts[kn]
        # Walk CCW circular vertices from ci0 to ci1
        steps = (ci1 - ci0) % 32
        if steps == 0:
            steps = 4
        # Bridge edge o0 -> o1 across circular arc circ_pts[ci0..ci1]
        mid_step = steps // 2
        for s in range(steps):
            c_a = circ_pts[(ci0 + s) % 32]
            c_b = circ_pts[(ci0 + s + 1) % 32]
            if s < mid_step:
                add_front_tri_nz(o0, c_b, c_a)
            elif s == mid_step:
                add_front_tri_nz(o0, o1, c_a)
                add_front_tri_nz(o1, c_b, c_a)
            else:
                add_front_tri_nz(o1, c_b, c_a)

    # Inner recessed flow-through crown bezel (brushed raw steel) + deep central Ø 0.011 m bore!
    # Using axis = (0, 0, -1), positive a = -z so decreasing a faces inward and decreasing r faces -Z (forward)!
    front.add_lathe(
        "raw_steel",
        [
            (0.1720, crown_r),
            (0.1696, crown_r - 0.0012),
            (0.1696, 0.0072),
            (0.1712, 0.0066),
            (0.1712, 0.0057),
            (0.1698, 0.0055),
        ],
        origin=(0.0, 0.0, 0.0),
        axis=(0.0, 0.0, -1.0),
        segments=32,
        cap_start=False,
        cap_end=False,
    )
    # Deep carbon-soot central bore (Ø 0.011 m, R = 0.0055 m, 38 mm deep!)
    front.add_lathe(
        "soot",
        [
            (0.1698, 0.0055),
            (0.1320, 0.0055),
            (0.1320, 0.0001),
        ],
        origin=(0.0, 0.0, 0.0),
        axis=(0.0, 0.0, -1.0),
        segments=24,
    )
    # 8 radial forward flow-through exhaust vents ringing the bore at R = 0.0122 m
    for k in range(8):
        ang = math.pi * 2.0 * k / 8.0 + math.pi / 8.0
        vx = math.cos(ang) * 0.0122
        vy = math.sin(ang) * 0.0122
        # Raised chamfered steel vent nozzle collar + deep dark carbon-soot vent cavity
        front.add_lathe(
            "raw_steel",
            [
                (0.1695, 0.0029),
                (0.1714, 0.0026),
                (0.1714, 0.0021),
                (0.1698, 0.0020),
            ],
            origin=(vx, vy, 0.0),
            axis=(0.0, 0.0, -1.0),
            segments=12,
        )
        front.add_lathe(
            "soot",
            [
                (0.1698, 0.0020),
                (0.1610, 0.0019),
                (0.1610, 0.0001),
            ],
            origin=(vx, vy, 0.0),
            axis=(0.0, 0.0, -1.0),
            segments=12,
        )

    # 4 perimeter spanner-wrench notches around the tapered endcap rim
    for k in range(4):
        ang = math.pi * 0.5 * k
        wx = math.cos(ang) * 0.0196
        wy = math.sin(ang) * 0.0202
        front.add_chamfered_box("soot", (wx, wy, -0.1710), (0.0030, 0.0030, 0.0024), bevel=0.0004)
    nodes.append(front)

    out_path = ROOT_DIR / "Assets" / "Attachments" / "quartermaster_suppressor" / "quartermaster_suppressor.glb"
    stats = write_glb(out_path, "QuartermasterSuppressor", nodes, materials)
    validate_glb(out_path)
    return stats


def main() -> None:
    print("Building CoD: MW3 high-detail glTF 2.0 (.glb) weapon attachments...")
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
