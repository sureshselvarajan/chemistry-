"""Draws a SceneSpec JSON in Blender and renders it frame by frame.

Runs INSIDE Blender (needs bpy), e.g.:
    blender -b -P scripts/render_scene.py -- --scene scene.json --out frames/ --quality draft

Design notes
- Frame-driven: for every frame we move the objects to the pre-computed
  positions and render a PNG. No Blender keyframes are needed, and a frame that
  already exists on disk is skipped, so an interrupted run resumes cleanly.
- Written for Blender 4.x (Python 3.11). It has NOT been run by the author of
  this file; expect to fix small API differences on first use (see docs/KAGGLE.md).
- Only the Python standard library plus bpy/mathutils are used here, so the
  module imports fine (without rendering) in a normal Python for testing.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

try:  # pragma: no cover - only available inside Blender
    import bpy
    from mathutils import Vector
except ImportError:  # normal Python (tests, development VM)
    bpy = None
    Vector = None

from chemistry_studio.rendering.render_config import QUALITY_PRESETS, get_quality
from chemistry_studio.rendering.video_export import frame_path

CAM_LENS_MM = 50.0
CAM_SENSOR_MM = 36.0
CAPTION_DISTANCE = 10.0  # captions live in a plane this far in front of the camera
# slot -> (y position as fraction of half frame height, text height as fraction of frame height)
SLOT_LAYOUT = {
    "title": (-0.70, 0.070),
    "note": (-0.89, 0.030),
    "info": (0.86, 0.040),
    "status": (0.72, 0.045),
}


def log(msg: str) -> None:
    print(f"[chemistry_studio] {msg}", flush=True)


def fit_text_size(text: str, base_size: float, max_width: float) -> float:
    """Shrink `base_size` so roughly-measured `text` fits within `max_width`."""
    est_width = 0.6 * base_size * max(len(text), 1)
    return base_size if est_width <= max_width else base_size * max_width / est_width


def script_args(argv: list[str] | None = None) -> list[str]:
    argv = list(sys.argv if argv is None else argv)
    return argv[argv.index("--") + 1:] if "--" in argv else []


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="render_scene", description="Render a chemistry_studio scene JSON in Blender")
    p.add_argument("--scene", required=True, help="scene JSON written by scripts/build_scene.py")
    p.add_argument("--out", required=True, help="directory for frame_00000.png ...")
    p.add_argument("--quality", default="draft", choices=sorted(QUALITY_PRESETS))
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "gpu"])
    p.add_argument("--all-gpus", action="store_true", help="use every GPU (default: first only)")
    p.add_argument("--start", type=int, default=0, help="first frame index (inclusive)")
    p.add_argument("--end", type=int, default=None, help="last frame index (exclusive)")
    p.add_argument("--still", type=int, default=None, help="render only this one frame")
    p.add_argument("--samples", type=int, default=None, help="override quality-preset samples")
    return p


# --------------------------------------------------------------------------- Blender helpers
def _require_bpy() -> None:
    if bpy is None:
        raise RuntimeError("bpy not found: run this through Blender "
                           "(blender -b -P scripts/render_scene.py -- ...)")


def _principled(name, color, metallic, roughness):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = tuple(color)
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    return mat


def _emission(name, color, strength=1.0):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (color[0], color[1], color[2], 1.0)
    em.inputs["Strength"].default_value = strength
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return mat


def _unit_mesh(kind: str):
    if kind == "sphere":
        bpy.ops.mesh.primitive_uv_sphere_add(segments=48, ring_count=24, radius=1.0)
    else:
        bpy.ops.mesh.primitive_cylinder_add(vertices=32, radius=1.0, depth=1.0)
    obj = bpy.context.active_object
    mesh = obj.data
    for poly in mesh.polygons:
        poly.use_smooth = True
    bpy.data.objects.remove(obj, do_unlink=True)
    return mesh


def configure_device(scene, preference: str = "auto", all_gpus: bool = False) -> str:
    """Pick Cycles compute device. Returns a description. Falls back to CPU."""
    scene.cycles.device = "CPU"
    if preference == "cpu":
        return "CPU (requested)"
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
    except KeyError:
        return "CPU (cycles add-on unavailable)"
    for dev_type in ("OPTIX", "CUDA", "HIP", "ONEAPI", "METAL"):
        try:
            prefs.compute_device_type = dev_type
            prefs.get_devices()
        except Exception:
            continue
        gpus = [d for d in prefs.devices if d.type != "CPU"]
        if not gpus:
            continue
        for d in prefs.devices:
            d.use = False
        for d in (gpus if all_gpus else gpus[:1]):
            d.use = True
        scene.cycles.device = "GPU"
        return f"GPU via {dev_type}: " + ", ".join(d.name for d in gpus if d.use)
    return "CPU (no usable GPU found)"


class SceneContext:
    """Builds the Blender scene from JSON data and updates it per frame."""

    def __init__(self, data: dict, quality, device_pref: str, all_gpus: bool):
        self.data = data
        self.n_frames = data["n_frames"]
        bpy.ops.wm.read_factory_settings(use_empty=True)
        self.scene = bpy.context.scene
        self.col = self.scene.collection
        self.radius = float(data["scene_radius"])
        self._setup_render(quality, device_pref, all_gpus)
        self._setup_world_and_lights()
        self._setup_camera()
        self._setup_atoms_and_bonds()
        self._setup_polylines()
        self._setup_labels()
        self._setup_captions(quality)

    # -- setup ---------------------------------------------------------------
    def _link(self, obj):
        self.col.objects.link(obj)
        return obj

    def _setup_render(self, quality, device_pref, all_gpus):
        sc, r = self.scene, self.scene.render
        r.engine = "CYCLES"
        r.resolution_x, r.resolution_y, r.resolution_percentage = quality.width, quality.height, 100
        r.fps = int(self.data["fps"])
        r.image_settings.file_format = "PNG"
        r.image_settings.color_mode = "RGB"
        r.use_file_extension = False
        sc.cycles.samples = quality.samples
        sc.cycles.use_adaptive_sampling = True
        sc.cycles.use_denoising = quality.denoise
        for transform in ("AgX", "Filmic", "Standard"):
            try:
                sc.view_settings.view_transform = transform
                break
            except TypeError:
                continue
        self.device_info = configure_device(sc, device_pref, all_gpus)

    def _setup_world_and_lights(self):
        pre = self.data["lighting"]
        world = bpy.data.worlds.new("World")
        world.use_nodes = True
        bg = world.node_tree.nodes["Background"]
        c = pre["background"]
        bg.inputs["Color"].default_value = (c[0], c[1], c[2], 1.0)
        bg.inputs["Strength"].default_value = pre["background_strength"]
        self.scene.world = world
        center = self._link(bpy.data.objects.new("LightTarget", None))
        R = self.radius
        for spec in pre["lights"]:
            ld = bpy.data.lights.new(spec["name"], spec["kind"])
            ld.color = tuple(spec["color"])
            ld.energy = spec["energy_per_r2"] * R * R
            if spec["kind"] == "AREA":
                ld.shape = "DISK"
                ld.size = spec["size_factor"] * R
            obj = self._link(bpy.data.objects.new(spec["name"], ld))
            d = Vector(spec["direction"]).normalized()
            obj.location = d * 2.0 * R
            con = obj.constraints.new("TRACK_TO")
            con.target = center
            con.track_axis = "TRACK_NEGATIVE_Z"
            con.up_axis = "UP_Y"

    def _setup_camera(self):
        cd = bpy.data.cameras.new("Camera")
        cd.lens, cd.sensor_width = CAM_LENS_MM, CAM_SENSOR_MM
        cd.clip_start, cd.clip_end = 0.01, 10000.0
        self.cam = self._link(bpy.data.objects.new("Camera", cd))
        self.scene.camera = self.cam
        self.focus = self._link(bpy.data.objects.new("Focus", None))
        con = self.cam.constraints.new("TRACK_TO")
        con.target = self.focus
        con.track_axis = "TRACK_NEGATIVE_Z"
        con.up_axis = "UP_Y"
        cd.dof.use_dof = True
        cd.dof.focus_object = self.focus
        cd.dof.aperture_fstop = float(self.data["camera"]["fstop"])

    def _setup_atoms_and_bonds(self):
        sphere = _unit_mesh("sphere")
        cyl = _unit_mesh("cylinder")
        bs = self.data["bond_style"]
        cyl.materials.append(_principled("bond", bs["color"], bs["metallic"], bs["roughness"]))
        meshes = {}
        self.atoms = []
        for i, a in enumerate(self.data["atoms"]):
            if a["symbol"] not in meshes:
                m = sphere.copy()
                m.materials.append(_principled(a["symbol"], a["color"], a["metallic"], a["roughness"]))
                meshes[a["symbol"]] = m
            obj = self._link(bpy.data.objects.new(f"atom_{i}_{a['symbol']}", meshes[a["symbol"]]))
            obj.scale = (a["radius"],) * 3
            self.atoms.append(obj)
        self.bond_radius = float(bs["radius"])
        self.bonds = []
        for k, (a, b, order) in enumerate(self.data["bonds"]):
            objs = [self._link(bpy.data.objects.new(f"bond_{k}_{j}", cyl)) for j in range(order)]
            self.bonds.append((a, b, order, objs))

    def _setup_polylines(self):
        self.polylines = []
        for pl in self.data["polylines"]:
            n_pts = len(pl["points"][0])
            curve = bpy.data.curves.new(pl["name"], "CURVE")
            curve.dimensions = "3D"
            curve.bevel_depth = pl["radius"]
            curve.bevel_resolution = 3
            spline = curve.splines.new("POLY")
            spline.points.add(n_pts - 1)
            curve.materials.append(_emission(pl["name"], pl["color"], 2.0))
            obj = self._link(bpy.data.objects.new(pl["name"], curve))
            self.polylines.append((pl, spline, obj))

    def _text_object(self, name, text, size, color, strength=2.0):
        cu = bpy.data.curves.new(name, "FONT")
        cu.body, cu.size = text, size
        cu.align_x, cu.align_y = "CENTER", "CENTER"
        cu.materials.append(_emission(name, color, strength))
        return self._link(bpy.data.objects.new(name, cu))

    def _setup_labels(self):
        self.labels = []
        for k, lab in enumerate(self.data["labels"]):
            obj = self._text_object(f"label_{k}", lab["text"], lab["size"], lab["color"])
            con = obj.constraints.new("COPY_ROTATION")
            con.target = self.cam
            self.labels.append((lab, obj))

    def _setup_captions(self, quality):
        hfov = 2.0 * math.atan(CAM_SENSOR_MM / (2.0 * CAM_LENS_MM))
        self.half_w = CAPTION_DISTANCE * math.tan(hfov / 2.0)
        self.half_h = self.half_w * quality.height / quality.width
        self.slot_objs = {}
        for slot, (y_frac, h_frac) in SLOT_LAYOUT.items():
            obj = self._text_object(f"caption_{slot}", " ", h_frac * 2 * self.half_h, (1, 1, 1), 1.5)
            obj.parent = self.cam
            obj.location = (0.0, y_frac * self.half_h, -CAPTION_DISTANCE)
            self.slot_objs[slot] = (obj, h_frac * 2 * self.half_h)

    # -- per frame -----------------------------------------------------------
    def update(self, f: int) -> None:
        d = self.data
        pos = [Vector(p) for p in d["atom_positions"][f]]
        for obj, p in zip(self.atoms, pos):
            obj.location = p
        scale = 1.0 if d["bond_scale"] is None else d["bond_scale"][f]
        for a, b, order, objs in self.bonds:
            self._place_bond(objs, pos[a], pos[b], order, scale)
        cam = d["camera"]
        self.cam.location = Vector(cam["positions"][f])
        self.focus.location = Vector(cam["targets"][f])
        for pl, spline, obj in self.polylines:
            on = pl["start"] <= f < pl["end"]
            obj.hide_render = not on
            if on:
                for pt, xyz in zip(spline.points, pl["points"][f]):
                    pt.co = (xyz[0], xyz[1], xyz[2], 1.0)
        for lab, obj in self.labels:
            on = lab["start"] <= f < lab["end"]
            obj.hide_render = not on
            if on:
                obj.location = Vector(lab["positions"][f])
        max_w = 1.9 * self.half_w * 0.92
        for slot, (obj, base) in self.slot_objs.items():
            text = next((c["text"] for c in d["captions"]
                         if c["slot"] == slot and c["start"] <= f < c["end"]), None)
            obj.hide_render = text is None
            if text is not None:
                obj.data.body = text
                obj.data.size = fit_text_size(text, base, max_w)

    def _place_bond(self, objs, p, q, order, scale):
        v = q - p
        length = v.length
        if scale <= 0.001 or length < 1e-6:
            for o in objs:
                o.hide_render = True
            return
        dirn = v.normalized()
        quat = Vector((0.0, 0.0, 1.0)).rotation_difference(dirn)
        ref = Vector((0.0, 0.0, 1.0)) if abs(dirn.z) < 0.9 else Vector((1.0, 0.0, 0.0))
        perp = dirn.cross(ref).normalized()
        offsets = {1: [0.0], 2: [-0.5, 0.5], 3: [-1.0, 0.0, 1.0]}[order]
        rad = self.bond_radius * (1.0 if order == 1 else 0.6) * scale
        sep = self.bond_radius * 2.4
        mid = (p + q) / 2.0
        for o, off in zip(objs, offsets):
            o.hide_render = False
            o.location = mid + perp * (off * sep)
            o.rotation_mode = "QUATERNION"
            o.rotation_quaternion = quat
            o.scale = (rad, rad, length)


def main(argv: list[str] | None = None) -> int:
    _require_bpy()
    args = build_arg_parser().parse_args(script_args(argv))
    data = json.loads(Path(args.scene).read_text(encoding="utf-8"))
    q = get_quality(args.quality)
    if args.samples:
        q = type(q)(q.name, q.width, q.height, args.samples, q.denoise)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    n = data["n_frames"]
    start, end = (args.still, args.still + 1) if args.still is not None else (args.start, args.end or n)
    ctx = SceneContext(data, q, args.device, args.all_gpus)
    log(f"scene={data['name']} frames={n} quality={q.name} {q.width}x{q.height} samples={q.samples}")
    log(f"device: {ctx.device_info}")
    todo = [f for f in range(start, min(end, n))
            if not (frame_path(out_dir, f).exists() and frame_path(out_dir, f).stat().st_size > 0)]
    log(f"frames to render: {len(todo)} (skipping {min(end, n) - start - len(todo)} already done)")
    t0 = time.time()
    for k, f in enumerate(todo):
        ctx.update(f)
        target = frame_path(out_dir, f)
        tmp = str(target) + ".part"
        ctx.scene.render.filepath = tmp
        bpy.ops.render.render(write_still=True)
        os.replace(tmp, target)
        per = (time.time() - t0) / (k + 1)
        log(f"frame {f} done ({k + 1}/{len(todo)}, {per:.1f}s/frame, ~{per * (len(todo) - k - 1) / 60:.1f} min left)")
    log("finished")
    return 0
