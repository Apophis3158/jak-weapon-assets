#!/usr/bin/env python3
"""
Pure-Python 3 stdlib studio preview sheet generator for JAK glTF 2.0 (.glb) assets.
Renders smooth-shaded multi-view orthographic PNG sheets with embedded albedo textures
and subtle 3-point lighting into Assets/JAK/Previews/.

Usage:
  py Tools/render_jak_previews.py
"""
from __future__ import annotations

import json
import math
import struct
import zlib
from pathlib import Path
from typing import Dict, List, Optional, Tuple

Vec3 = Tuple[float, float, float]
RGB = Tuple[int, int, int]

ROOT_DIR = Path(__file__).resolve().parent.parent
PREVIEWS_DIR = ROOT_DIR / "Previews"

# Minimal 5x7 uppercase bitmap font for clean panel labels
FONT_5X7: Dict[str, List[str]] = {
    "A": ["01110", "10001", "10001", "11111", "10001", "10001", "10001"],
    "B": ["11110", "10001", "10001", "11110", "10001", "10001", "11110"],
    "C": ["01111", "10000", "10000", "10000", "10000", "10000", "01111"],
    "D": ["11110", "10001", "10001", "10001", "10001", "10001", "11110"],
    "E": ["11111", "10000", "10000", "11110", "10000", "10000", "11111"],
    "F": ["11111", "10000", "10000", "11110", "10000", "10000", "10000"],
    "G": ["01111", "10000", "10000", "10111", "10001", "10001", "01110"],
    "H": ["10001", "10001", "10001", "11111", "10001", "10001", "10001"],
    "I": ["11111", "00100", "00100", "00100", "00100", "00100", "11111"],
    "J": ["00111", "00010", "00010", "00010", "10010", "10010", "01100"],
    "K": ["10001", "10010", "10100", "11000", "10100", "10010", "10001"],
    "L": ["10000", "10000", "10000", "10000", "10000", "10000", "11111"],
    "M": ["10001", "11011", "10101", "10101", "10001", "10001", "10001"],
    "N": ["10001", "11001", "10101", "10011", "10001", "10001", "10001"],
    "O": ["01110", "10001", "10001", "10001", "10001", "10001", "01110"],
    "P": ["11110", "10001", "10001", "11110", "10000", "10000", "10000"],
    "Q": ["01110", "10001", "10001", "10001", "10101", "10010", "01101"],
    "R": ["11110", "10001", "10001", "11110", "10100", "10010", "10001"],
    "S": ["01111", "10000", "10000", "01110", "00001", "00001", "11110"],
    "T": ["11111", "00100", "00100", "00100", "00100", "00100", "00100"],
    "U": ["10001", "10001", "10001", "10001", "10001", "10001", "01110"],
    "V": ["10001", "10001", "10001", "10001", "10001", "01010", "00100"],
    "W": ["10001", "10001", "10001", "10101", "10101", "11011", "10001"],
    "X": ["10001", "10001", "01010", "00100", "01010", "10001", "10001"],
    "Y": ["10001", "10001", "01010", "00100", "00100", "00100", "00100"],
    "Z": ["11111", "00001", "00010", "00100", "01000", "10000", "11111"],
    "0": ["01110", "10011", "10101", "10101", "11001", "10001", "01110"],
    "1": ["00100", "01100", "00100", "00100", "00100", "00100", "01110"],
    "2": ["01110", "10001", "00001", "00110", "01000", "10000", "11111"],
    "3": ["11110", "00001", "00001", "01110", "00001", "00001", "11110"],
    "4": ["00010", "00110", "01010", "10010", "11111", "00010", "00010"],
    "5": ["11111", "10000", "11110", "00001", "00001", "10001", "01110"],
    "6": ["01110", "10000", "11110", "10001", "10001", "10001", "01110"],
    "7": ["11111", "00001", "00010", "00100", "01000", "01000", "01000"],
    "8": ["01110", "10001", "10001", "01110", "10001", "10001", "01110"],
    "9": ["01110", "10001", "10001", "01111", "00001", "00010", "01100"],
    "-": ["00000", "00000", "00000", "11111", "00000", "00000", "00000"],
    "/": ["00001", "00010", "00010", "00100", "01000", "01000", "10000"],
    ".": ["00000", "00000", "00000", "00000", "00000", "01100", "01100"],
    "(": ["00010", "00100", "01000", "01000", "01000", "00100", "00010"],
    ")": ["01000", "00100", "00010", "00010", "00010", "00100", "01000"],
    ",": ["00000", "00000", "00000", "00000", "00110", "00100", "01000"],
    " ": ["00000", "00000", "00000", "00000", "00000", "00000", "00000"],
}


def decode_png_rgb(data: bytes) -> Tuple[int, int, bytes]:
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    pos = 8
    w = h = 0
    idat = bytearray()
    while pos < len(data):
        length, tag = struct.unpack_from(">I4s", data, pos)
        payload = data[pos + 8 : pos + 8 + length]
        pos += 12 + length
        if tag == b"IHDR":
            w, h, bit_depth, color_type, _, _, _ = struct.unpack_from(">IIBBBBB", payload, 0)
            assert bit_depth == 8 and color_type == 2, f"Unsupported PNG format: {bit_depth}/{color_type}"
        elif tag == b"IDAT":
            idat.extend(payload)
        elif tag == b"IEND":
            break
    raw = zlib.decompress(bytes(idat))
    stride = w * 3
    out = bytearray(w * h * 3)
    src = 0
    for y in range(h):
        ftype = raw[src]
        src += 1
        assert ftype == 0, f"PNG filter {ftype} unsupported"
        out[y * stride : (y + 1) * stride] = raw[src : src + stride]
        src += stride
    return w, h, bytes(out)


def encode_png_rgb(w: int, h: int, rgb: bytearray) -> bytes:
    stride = w * 3
    raw = bytearray((stride + 1) * h)
    for y in range(h):
        raw[y * (stride + 1)] = 0
        raw[y * (stride + 1) + 1 : (y + 1) * (stride + 1)] = rgb[y * stride : (y + 1) * stride]

    def chunk(tag: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(bytes(raw), 6))
        + chunk(b"IEND", b"")
    )


def load_glb(path: Path) -> Tuple[List[dict], int]:
    data = path.read_bytes()
    magic, ver, _ = struct.unpack_from("<III", data, 0)
    assert magic == 0x46546C67 and ver == 2
    jlen, _ = struct.unpack_from("<II", data, 12)
    gltf = json.loads(data[20 : 20 + jlen].decode("utf-8"))
    blen, _ = struct.unpack_from("<II", data, 20 + jlen)
    bdata = data[28 + jlen : 28 + jlen + blen]
    bvs = gltf["bufferViews"]
    accs = gltf["accessors"]

    mats: List[Tuple[Vec3, Vec3, float, float, Optional[Tuple[int, int, bytes]]]] = []
    imgs = gltf.get("images", [])
    texs = gltf.get("textures", [])
    img_cache: Dict[int, Tuple[int, int, bytes]] = {}
    for m in gltf["materials"]:
        pbr = m.get("pbrMetallicRoughness", {})
        bcf = pbr.get("baseColorFactor", [1.0, 1.0, 1.0, 1.0])
        col = (float(bcf[0]), float(bcf[1]), float(bcf[2]))
        em = m.get("emissiveFactor", [0.0, 0.0, 0.0])
        emissive = (float(em[0]), float(em[1]), float(em[2]))
        metallic = float(pbr.get("metallicFactor", 1.0))
        roughness = float(pbr.get("roughnessFactor", 1.0))
        tex_img = None
        bct = pbr.get("baseColorTexture")
        if bct is not None:
            ti = bct["index"]
            ii = texs[ti]["source"]
            if ii not in img_cache:
                bv = bvs[imgs[ii]["bufferView"]]
                img_cache[ii] = decode_png_rgb(bdata[bv["byteOffset"] : bv["byteOffset"] + bv["byteLength"]])
            tex_img = img_cache[ii]
        mats.append((col, emissive, metallic, roughness, tex_img))

    def read_acc(ai: int):
        a = accs[ai]
        bv = bvs[a["bufferView"]]
        off = bv["byteOffset"] + a.get("byteOffset", 0)
        n = a["count"]
        d = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[a["type"]]
        ct = a["componentType"]
        if ct == 5126:
            return struct.unpack_from(f"<{n * d}f", bdata, off)
        if ct == 5123:
            return struct.unpack_from(f"<{n * d}H", bdata, off)
        return struct.unpack_from(f"<{n * d}I", bdata, off)

    prims: List[dict] = []
    total_tris = 0
    for mesh in gltf["meshes"]:
        for pr in mesh["primitives"]:
            pos = read_acc(pr["attributes"]["POSITION"])
            nor = read_acc(pr["attributes"]["NORMAL"])
            uvs = read_acc(pr["attributes"]["TEXCOORD_0"])
            idx = read_acc(pr["indices"])
            total_tris += len(idx) // 3
            col, emissive, metallic, roughness, tex = mats[pr["material"]]
            prims.append({
                "pos": pos,
                "nor": nor,
                "uvs": uvs,
                "idx": idx,
                "col": col,
                "emissive": emissive,
                "metallic": metallic,
                "roughness": roughness,
                "tex": tex,
            })
    return prims, total_tris


def _norm3(v: Vec3) -> Vec3:
    l = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    return (v[0] / l, v[1] / l, v[2] / l) if l > 1e-10 else (0.0, 0.0, 1.0)


def draw_text(canvas: bytearray, cw: int, ch: int, x: int, y: int, text: str, color: RGB, scale: int = 2) -> None:
    cx = x
    for raw_ch in text.upper():
        glyph = FONT_5X7.get(raw_ch, FONT_5X7[" "])
        for gy, row_str in enumerate(glyph):
            for gx, bit in enumerate(row_str):
                if bit == "1":
                    for sy in range(scale):
                        py = y + gy * scale + sy
                        if 0 <= py < ch:
                            for sx in range(scale):
                                px = cx + gx * scale + sx
                                if 0 <= px < cw:
                                    pi = (py * cw + px) * 3
                                    canvas[pi] = color[0]
                                    canvas[pi + 1] = color[1]
                                    canvas[pi + 2] = color[2]
        cx += 6 * scale


def render_panel(
    items: List[Tuple[List[dict], Vec3]],
    yaw_deg: float,
    pitch_deg: float,
    width: int,
    height: int,
    label: str,
    bg_top: RGB = (38, 43, 52),
    bg_bot: RGB = (24, 27, 34),
) -> bytearray:
    cy, sy = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    cp, sp = math.cos(math.radians(pitch_deg)), math.sin(math.radians(pitch_deg))

    def xform(p: Vec3) -> Vec3:
        x1 = p[0] * cy + p[2] * sy
        z1 = -p[0] * sy + p[2] * cy
        y2 = p[1] * cp - z1 * sp
        z2 = p[1] * sp + z1 * cp
        return (x1, y2, z2)

    mnx = mny = 1e9
    mxx = mxy = -1e9
    for prims, off in items:
        ox, oy, oz = off
        for pr in prims:
            pos = pr["pos"]
            for i in range(0, len(pos), 3):
                rx, ry, _ = xform((pos[i] + ox, pos[i + 1] + oy, pos[i + 2] + oz))
                if rx < mnx:
                    mnx = rx
                if ry < mny:
                    mny = ry
                if rx > mxx:
                    mxx = rx
                if ry > mxy:
                    mxy = ry

    cx_b = (mnx + mxx) * 0.5
    cy_b = (mny + mxy) * 0.5
    span_x = max(1e-5, mxx - mnx)
    span_y = max(1e-5, mxy - mny)
    pad_top = 34
    avail_h = max(32, height - pad_top - 14)
    avail_w = max(32, width - 32)
    scale = min(avail_w / span_x, avail_h / span_y) * 0.90
    center_y_px = pad_top + avail_h * 0.5

    rgb = bytearray(width * height * 3)
    for py in range(height):
        t = py / max(1, height - 1)
        br = int(bg_top[0] * (1.0 - t) + bg_bot[0] * t)
        bg_c = int(bg_top[1] * (1.0 - t) + bg_bot[1] * t)
        bb = int(bg_top[2] * (1.0 - t) + bg_bot[2] * t)
        row_start = py * width * 3
        for px in range(width):
            pi = row_start + px * 3
            rgb[pi] = br
            rgb[pi + 1] = bg_c
            rgb[pi + 2] = bb

    zbuf = [-1e9] * (width * height)

    # Studio 3-point lighting in view space
    key_l = _norm3((-0.42, 0.72, 0.55))
    fill_l = _norm3((0.65, 0.18, 0.74))
    rim_l = _norm3((0.15, 0.68, -0.72))
    key_h = _norm3((key_l[0], key_l[1], key_l[2] + 1.0))

    def to_byte(c: float) -> int:
        if c <= 0.0:
            return 0
        if c >= 1.0:
            return 255
        return int(round(c * 255.0))

    for prims, off in items:
        ox, oy, oz = off
        for pr in prims:
            pos, nor, uvs, idx = pr["pos"], pr["nor"], pr["uvs"], pr["idx"]
            col = pr["col"]
            em = pr["emissive"]
            tex = pr["tex"]
            tw = th = 0
            tb = b""
            if tex is not None:
                tw, th, tb = tex
            for t in range(0, len(idx), 3):
                i0, i1, i2 = idx[t], idx[t + 1], idx[t + 2]
                v0 = xform((pos[3 * i0] + ox, pos[3 * i0 + 1] + oy, pos[3 * i0 + 2] + oz))
                v1 = xform((pos[3 * i1] + ox, pos[3 * i1 + 1] + oy, pos[3 * i1 + 2] + oz))
                v2 = xform((pos[3 * i2] + ox, pos[3 * i2 + 1] + oy, pos[3 * i2 + 2] + oz))

                x0 = (v0[0] - cx_b) * scale + width * 0.5
                y0 = -(v0[1] - cy_b) * scale + center_y_px
                x1 = (v1[0] - cx_b) * scale + width * 0.5
                y1 = -(v1[1] - cy_b) * scale + center_y_px
                x2 = (v2[0] - cx_b) * scale + width * 0.5
                y2 = -(v2[1] - cy_b) * scale + center_y_px

                area = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)
                if abs(area) < 1e-4:
                    continue
                inv_area = 1.0 / area

                # Backface cull using geometric winding normal in view space
                ex1, ey1, ez1 = v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2]
                ex2, ey2, ez2 = v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2]
                fnz = ex1 * ey2 - ey1 * ex2
                if fnz <= 0.0:
                    continue

                n0 = xform((nor[3 * i0], nor[3 * i0 + 1], nor[3 * i0 + 2]))
                n1 = xform((nor[3 * i1], nor[3 * i1 + 1], nor[3 * i1 + 2]))
                n2 = xform((nor[3 * i2], nor[3 * i2 + 1], nor[3 * i2 + 2]))

                bx0 = max(0, int(math.floor(min(x0, x1, x2))))
                bx1 = min(width - 1, int(math.ceil(max(x0, x1, x2))))
                by0 = max(0, int(math.floor(min(y0, y1, y2))))
                by1 = min(height - 1, int(math.ceil(max(y0, y1, y2))))
                if bx0 > bx1 or by0 > by1:
                    continue

                u0, w0 = uvs[2 * i0], uvs[2 * i0 + 1]
                u1, w1 = uvs[2 * i1], uvs[2 * i1 + 1]
                u2, w2 = uvs[2 * i2], uvs[2 * i2 + 1]
                z0, z1, z2 = v0[2], v1[2], v2[2]

                for py in range(by0, by1 + 1):
                    fy = py + 0.5
                    row_off = py * width
                    for px in range(bx0, bx1 + 1):
                        fx = px + 0.5
                        b0 = ((x1 - fx) * (y2 - fy) - (y1 - fy) * (x2 - fx)) * inv_area
                        b1 = ((x2 - fx) * (y0 - fy) - (y2 - fy) * (x0 - fx)) * inv_area
                        b2 = 1.0 - b0 - b1
                        if b0 >= 0.0 and b1 >= 0.0 and b2 >= 0.0:
                            zz = b0 * z0 + b1 * z1 + b2 * z2
                            pi = row_off + px
                            if zz > zbuf[pi]:
                                zbuf[pi] = zz
                                # Smooth interpolated normal
                                nx = b0 * n0[0] + b1 * n1[0] + b2 * n2[0]
                                ny = b0 * n0[1] + b1 * n1[1] + b2 * n2[1]
                                nz = b0 * n0[2] + b1 * n1[2] + b2 * n2[2]
                                nl = math.sqrt(nx * nx + ny * ny + nz * nz)
                                if nl > 1e-8:
                                    nx, ny, nz = nx / nl, ny / nl, nz / nl

                                ndotk = max(0.0, nx * key_l[0] + ny * key_l[1] + nz * key_l[2])
                                ndotf = max(0.0, nx * fill_l[0] + ny * fill_l[1] + nz * fill_l[2])
                                rim = max(0.0, 1.0 - abs(nz)) ** 2.2 * max(0.0, nx * rim_l[0] + ny * rim_l[1] + 0.45)
                                diff = 0.24 + 0.72 * ndotk + 0.24 * ndotf
                                ndoth = max(0.0, nx * key_h[0] + ny * key_h[1] + nz * key_h[2])
                                spec = (ndoth ** 26) * 0.20 + rim * 0.14

                                if tex is not None:
                                    uu = (b0 * u0 + b1 * u1 + b2 * u2) % 1.0
                                    vv = (b0 * w0 + b1 * w1 + b2 * w2) % 1.0
                                    tx = int(uu * (tw - 1))
                                    ty = int(vv * (th - 1))
                                    ti = (ty * tw + tx) * 3
                                    cr = (tb[ti] / 255.0) * col[0]
                                    cg = (tb[ti + 1] / 255.0) * col[1]
                                    cb = (tb[ti + 2] / 255.0) * col[2]
                                else:
                                    cr, cg, cb = col

                                ri = pi * 3
                                rgb[ri] = to_byte(cr * diff + spec + em[0])
                                rgb[ri + 1] = to_byte(cg * diff + spec + em[1])
                                rgb[ri + 2] = to_byte(cb * diff + spec + em[2])

    # Subtle panel label in top-left corner
    draw_text(rgb, width, height, 14, 12, label, (186, 198, 214), scale=2)
    return rgb


def blit(dst: bytearray, dw: int, dh: int, src: bytearray, sw: int, sh: int, ox: int, oy: int) -> None:
    stride = sw * 3
    for y in range(sh):
        dy = oy + y
        if 0 <= dy < dh:
            di = (dy * dw + ox) * 3
            si = y * stride
            dst[di : di + stride] = src[si : si + stride]


def make_sheet(
    cw: int,
    ch: int,
    title: str,
    panels: List[Tuple[bytearray, int, int, int, int]],
) -> bytearray:
    canvas = bytearray(cw * ch * 3)
    bg: RGB = (18, 20, 26)
    for i in range(0, len(canvas), 3):
        canvas[i] = bg[0]
        canvas[i + 1] = bg[1]
        canvas[i + 2] = bg[2]
    # Header divider bar
    for x in range(16, cw - 16):
        pi = (42 * cw + x) * 3
        canvas[pi] = 56
        canvas[pi + 1] = 66
        canvas[pi + 2] = 82
    draw_text(canvas, cw, ch, 18, 16, title, (232, 238, 246), scale=2)
    for img, pw, ph, ox, oy in panels:
        blit(canvas, cw, ch, img, pw, ph, ox, oy)
        # Crisp 1px border around each panel
        border: RGB = (58, 66, 80)
        for bx in range(ox, ox + pw):
            for by in (oy, oy + ph - 1):
                if 0 <= bx < cw and 0 <= by < ch:
                    pi = (by * cw + bx) * 3
                    canvas[pi], canvas[pi + 1], canvas[pi + 2] = border
        for by in range(oy, oy + ph):
            for bx in (ox, ox + pw - 1):
                if 0 <= bx < cw and 0 <= by < ch:
                    pi = (by * cw + bx) * 3
                    canvas[pi], canvas[pi + 1], canvas[pi + 2] = border
    return canvas


def main() -> None:
    PREVIEWS_DIR.mkdir(parents=True, exist_ok=True)
    body, body_tris = load_glb(ROOT_DIR / "Weapons/jak_headhunter/jak_headhunter_body.glb")
    optic, optic_tris = load_glb(ROOT_DIR / "Attachments/jak_glassless_optic/jak_glassless_optic.glb")
    grip, grip_tris = load_glb(ROOT_DIR / "Attachments/paracord_grip/paracord_grip.glb")
    supp, supp_tris = load_glb(ROOT_DIR / "Attachments/quartermaster_suppressor/quartermaster_suppressor.glb")

    assembled = [
        (body, (0.0, 0.0, 0.0)),
        (optic, (0.0, 0.036, 0.020)),
        (grip, (0.0, -0.024, -0.235)),
        (supp, (0.0, 0.0, -0.405)),
    ]
    total_tris = body_tris + optic_tris + grip_tris + supp_tris

    # 1. Assembled full rifle (1200x760)
    p1 = render_panel(assembled, -90.0, 0.0, 1168, 336, "SIDE PROFILE (-X)")
    p2 = render_panel(assembled, -128.0, 15.0, 1168, 352, "3/4 STUDIO VIEW")
    sheet = make_sheet(
        1200,
        760,
        f"JAK HEADHUNTER ASSEMBLED ({total_tris} TRIS)",
        [(p1, 1168, 336, 16, 54), (p2, 1168, 352, 16, 398)],
    )
    out = PREVIEWS_DIR / "jak_headhunter_assembled.png"
    out.write_bytes(encode_png_rgb(1200, 760, sheet))
    print("Wrote", out)

    # 2. Bare JAK Headhunter body (1200x720)
    b1 = render_panel(body_items := [(body, (0.0, 0.0, 0.0))], -90.0, 0.0, 1168, 316, "SIDE PROFILE (-X)")
    b2 = render_panel(body_items, -128.0, 15.0, 1168, 332, "3/4 VIEW")
    sheet_b = make_sheet(
        1200,
        720,
        f"JAK HEADHUNTER BODY ({body_tris} TRIS)",
        [(b1, 1168, 316, 16, 54), (b2, 1168, 332, 16, 378)],
    )
    out_b = PREVIEWS_DIR / "jak_headhunter_body.png"
    out_b.write_bytes(encode_png_rgb(1200, 720, sheet_b))
    print("Wrote", out_b)

    # 3. JAK Glassless Optic (1200x460, 3 panels: Side | ADS Rear | 3/4)
    o1 = render_panel([(optic, (0.0, 0.0, 0.0))], -90.0, 0.0, 380, 390, "SIDE (-X)")
    o2 = render_panel([(optic, (0.0, 0.0, 0.0))], 0.0, 0.0, 380, 390, "ADS REAR")
    o3 = render_panel([(optic, (0.0, 0.0, 0.0))], -42.0, 22.0, 384, 390, "3/4 VIEW")
    sheet_o = make_sheet(
        1200,
        460,
        f"JAK GLASSLESS OPTIC ({optic_tris} TRIS)",
        [(o1, 380, 390, 16, 54), (o2, 380, 390, 408, 54), (o3, 384, 390, 800, 54)],
    )
    out_o = PREVIEWS_DIR / "jak_glassless_optic.png"
    out_o.write_bytes(encode_png_rgb(1200, 460, sheet_o))
    print("Wrote", out_o)

    # 4. Paracord Grip (1024x460, 2 panels: Side | 3/4)
    g1 = render_panel([(grip, (0.0, 0.0, 0.0))], -90.0, 0.0, 490, 390, "SIDE (-X)")
    g2 = render_panel([(grip, (0.0, 0.0, 0.0))], -50.0, -18.0, 490, 390, "3/4 VIEW")
    sheet_g = make_sheet(
        1024,
        460,
        f"PARACORD GRIP ({grip_tris} TRIS)",
        [(g1, 490, 390, 16, 54), (g2, 490, 390, 518, 54)],
    )
    out_g = PREVIEWS_DIR / "paracord_grip.png"
    out_g.write_bytes(encode_png_rgb(1024, 460, sheet_g))
    print("Wrote", out_g)

    # 5. Quartermaster Suppressor (1024x460, 2 panels: Side | 3/4 Front)
    s1 = render_panel([(supp, (0.0, 0.0, 0.0))], -90.0, 0.0, 490, 390, "SIDE (-X)")
    s2 = render_panel([(supp, (0.0, 0.0, 0.0))], -138.0, 16.0, 490, 390, "3/4 FRONT")
    sheet_s = make_sheet(
        1024,
        460,
        f"QUARTERMASTER SUPPRESSOR ({supp_tris} TRIS)",
        [(s1, 490, 390, 16, 54), (s2, 490, 390, 518, 54)],
    )
    out_s = PREVIEWS_DIR / "quartermaster_suppressor.png"
    out_s.write_bytes(encode_png_rgb(1024, 460, sheet_s))
    print("Wrote", out_s)


if __name__ == "__main__":
    main()
