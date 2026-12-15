# JAK weapon assets

This repository holds 3D weapon and attachment models in glTF 2.0 `.glb` format for Godot 4.x FPS viewmodels, along with zero-dependency Python scripts that generate them.

## Disclaimer

- Use this repository only for personal study, technical research, and FPS recoil or ballistics prototyping. Do not use or redistribute these assets in commercial products.
- This is an unofficial fan project. It has no affiliation with, endorsement from, or sponsorship by Activision Publishing, Inc., or any other game publisher or firearm manufacturer. All trademarks belong to their respective owners.
- The Python scripts in `Tools/` generate every `.glb` mesh and PBR texture from scratch. This repository contains no game files, ripped meshes, textures, or proprietary binary assets.

## Coordinate convention

- Models use Godot's right-handed metric space: `-Z` is forward, `+Y` is up, `+X` is right, and scale `1.0` equals 1 meter.
- Each `.glb` file embeds procedural PBR textures for base color, ORM metallic/roughness, and tangent-space normal maps with explicit `TANGENT` VEC4 attributes.

## Directory structure

```text
jak-weapon-assets/
├── Weapons/
│   └── jak_headhunter_body.glb      # 18,348 tris
├── Attachments/
│   ├── jak_glassless_optic.glb      #  5,272 tris
│   ├── paracord_grip.glb            # 10,846 tris
│   └── quartermaster_suppressor.glb # 10,868 tris
└── Tools/build_jak_*.py             # Python 3 stdlib generators and glTF 2.0 validator
```

## Mount coordinates

Positions are in meters relative to `jak_headhunter_body.glb`.

| Mount point        | Position `(X, Y, Z)` (m) | Attachment                                                                |
| ------------------ | ------------------------ | ------------------------------------------------------------------------- |
| `TopRailMount`     | `(0.0, +0.036, +0.020)`  | `jak_glassless_optic.glb`, `SightAimPoint` at local `(0, +0.030, -0.002)` |
| `UnderbarrelMount` | `(0.0, -0.024, -0.235)`  | `paracord_grip.glb`                                                       |
| `MuzzleMount`      | `(0.0, 0.000, -0.405)`   | `quartermaster_suppressor.glb`, `MuzzlePoint` at local `(0, 0, -0.175)`   |
