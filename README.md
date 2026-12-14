# MW3 Weapon Assets (`mw3-weapon-assets`)

Standalone 3D weapon & attachment asset repository (glTF 2.0 `.glb` + reproducible zero-dependency Python procedural generators) built for Godot 4.x FPS ViewModel integration.

## Coordinate Convention
- Right-handed metric Godot space: **`-Z` forward**, **`+Y` up**, **`+X` right**, scale **`1.0`** (meters).
- Embedded procedural PBR textures (BaseColor, ORM Metallic/Roughness, Tangent-Space Normal Maps with explicit `TANGENT` VEC4s).

## Directory Structure
```text
mw3-weapon-assets/
├── Weapons/
│   └── jak_headhunter/
│       └── jak_headhunter_body.glb         # 18,348 tris — JAK Headhunter Carbine Conversion (Rival-9 AMP)
├── Attachments/
│   ├── jak_glassless_optic/
│   │   └── jak_glassless_optic.glb         #  5,272 tris — JAK Glassless Optic (frameless open-top)
│   ├── paracord_grip/
│   │   └── paracord_grip.glb               # 10,846 tris — Paracord Grip (11 helical 550 paracord coils)
│   └── quartermaster_suppressor/
│       └── quartermaster_suppressor.glb    # 10,868 tris — Quartermaster Suppressor (vented shroud + steel core)
└── Tools/
    ├── build_jak_headhunter_body.py        # Pure Python 3 stdlib generator + glTF 2.0 validator
    └── build_mw3_attachments.py            # Pure Python 3 stdlib generator + glTF 2.0 validator
```

## Exact Mount Coordinates (Relative to `jak_headhunter_body.glb`)
| Mount Point | Position `(X, Y, Z)` (m) | Attachment |
|---|---|---|
| `TopRailMount` | `(0.0, +0.036, +0.020)` | `jak_glassless_optic.glb` (`SightAimPoint` at local `(0, +0.030, -0.002)`) |
| `UnderbarrelMount` | `(0.0, -0.024, -0.235)` | `paracord_grip.glb` |
| `MuzzleMount` | `(0.0, 0.000, -0.405)` | `quartermaster_suppressor.glb` (`MuzzlePoint` at local `(0, 0, -0.175)`) |
