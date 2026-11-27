"""
blender_lowpoly.py - make a light low-poly copy of a building GLB and bake its texture onto it, in Blender.

Ways to reduce (--method):

  auto (default)   merge, unless the generated surface is too open to merge (--open-max): then vox_press, with
                   a NOTE that making the model again (other seed) may be better. --open-max is raised for big
                   buildings, where vox_press's grid cell is coarse (--fine-cell-cm; the 108 m Dom: 54 cm cells
                   melted chapels, gables and tower openings). Then the look check: original and low poly
                   rendered from 8 sides, one-sided like Unreal, compared (see-through / outline / colour, lower
                   is better) -> log + <name>_check.json; a NOTE when it looks off (> 0.06). When it does, the
                   other way (merge <-> vox_press) is made too and the one that looks better is kept; the other
                   is saved as <name>.<method>.glb beside it (--no-second-try: don't).
  merge            Keep the generated surface and repair it instead of rebuilding: seams welded, holes closed;
                   then everything nobody outside can see is deleted (inner walls, floors, stairs, layers under
                   roofs, the underside: the model rendered from 113 directions round and above with each
                   triangle's number as colour - what shows in no pixel goes; --keep-inside: don't). Then
                   MeshLab's quadric decimation (qem_worker.py + pymeshlab, see there; Blender's Decimate if it is
                   missing) to the fewest triangles with 95 % of the surface within --qem-p95 x the allowed error
                   (3 cm, at least 3x the surface ripple and --merge-error x size), lost spots weighted and made
                   again; faces turned to the side seen from outside (the same kind of render).
                   2026-11-23: Abtsbrede 54 14,254 -> 1,585 tris (look 0.017 both; 84 % of its surface was
                   inside); Dom 61k -> ~28k.
  vox_press        Voxel remesh at one grid cell first (a low-pass filter: roof-tile relief
                   and bumps are averaged away, the surface becomes clean planes), doors / garage doors /
                   windows the repair lost are rebuilt as solid panels set back into the wall (--openings),
                   then the walls are made flat, Remesh Sharp on the grid, tidy, Planar, tidy. Lightest and
                   cleanest in the 2026-11-17 comparison (remesh_compare.py, which holds the code: it must be in
                   the same folder). Abtsbrede 54: 74,883 tris with flat -> 19,983; the roof's board layer no
                   longer shows through as brown stripes.
  flat             (v6) Remesh + Planar. The big flat parts (walls, roof sides) are made really flat. Small relief
                   on them that the simplified mesh could not hold cleanly (shallow window recesses, frames,
                   sills) is pressed into the wall - it stays in the texture and normal map - and
                   everything deeper is kept. Then the model is rebuilt on a coarser grid (Remesh Sharp),
                   flat areas are merged (Decimate Planar) and jagged leftovers tidied. The shape of the
                   building stays crisp; --detail sets how small a detail may be.
  collapse         The earlier way: keep removing triangles (Decimate Collapse) until the low poly would
                   move away from the original surface by more than --error. Keeps soft/round shapes
                   closer, but walls get slightly bent triangles at low counts.

Then it makes new UVs and bakes color + normal map (optionally roughness) from the original, exactly like
doing it by hand (Cycles, Selected to Active).

Repair first (default): the original from the generator has gaps, cracks, open edges, loose flaps and
inward-facing triangles. The script rebuilds it as one clean, closed surface (Remesh Sharp closes every
gap, a voxel remesh makes it clean), reduces that, and paints the texture from the original. Where the
original had a gap, the texture gets the colour of the nearest original surface. Every triangle faces
outward, so it also works with one-sided materials (Unreal). --no-repair keeps the original's surface
(then its holes are patched instead).

Run it with Blender's own exe (no extra packages needed), from the TRELLIS.2 folder:

  "C:\\Program Files\\Blender Foundation\\Blender 5.2\\blender.exe" -b -P blender_lowpoly.py -- glb\\high\\house.glb
  ... -- glb\\high                         all .glb files in that folder
  ... -- house.glb --detail 300            finer: smaller details kept, more triangles (default 200)
  ... -- house.glb --detail 130            coarser: only the bigger shapes, fewer triangles
  ... -- house.glb --relief 0.5            press less relief flat (keeps shallower windows as geometry)
  ... -- house.glb --method collapse --error 0.001     the earlier way, stricter
  ... -- house.glb --low my_low.glb        bake only: use your own low poly (made by hand or by lowpoly.py)

Output: <input folder>\\lowpoly_blender\\<name>.glb  (textures inside the glb). Existing results are skipped
unless --overwrite, so a folder run can be restarted.

Main options, --method vox_press / flat
  --openings recess    vox_press: doors / garage doors / windows the repair lost become solid panels set back
                       into the wall (recess), on the wall (flush) or are left as holes (off). Only where the
                       sheet sits IN a wall: building behind it and wall above it (no verge boards / gable flaps)
  --vox 1              vox_press: voxel size in grid cells (2 = lighter, small dormers suffer)
  --thicken 1.5        vox_press / flat: before the rebuild, a copy of the original gets this many grid cells of
                       thickness inward on every part (never through the back of a part) and is merged into
                       the closed rebuild, so paper-thin glass / doors / thin edges are kept instead of dropped
                       (Abtsbrede 43's bay window: lost without, kept with; look 0.069 -> 0.034). 0 = off
  --detail 200         grid cells across the model's longest side; a detail smaller than about one cell is
                       gone (20 m house: 10 cm, 100 m church: 50 cm). Triangles grow roughly with its square.
                       40 - 600; above ~230 the rebuild gets 4x heavier (several GB of memory, minutes).
  --detail-cm 15       the same as a cell size in cm (only if the model is in metres)
  --relief 1.5         a detail on a flat wall/roof (window recess, frame, sill) that stays within twice this
                       many cells of it is pressed flat as a whole - it stays in the texture; deeper
                       details keep their shape. 0 = keep all relief.
  --planar 8           flat areas are merged up to this angle (degrees)
  --tidy 0.1           last pass may move the surface by this share of a cell (0 = off): removes jagged
                       outlines without bending the walls. 0.25 = clearly fewer triangles, slightly bent.

Main options, --method collapse
  --error 0.002        allowed distance from the original, as a share of the model's size (0.002 = 0.2 %,
                       e.g. 4 cm on a 20 m house). 99 % of the surface must stay within it, nothing beyond 3x.
  --error-cm 5         the same in cm (only if the model is in metres)
                       Generated models have a small ripple everywhere. The allowed error is never set below
                       3x that ripple (otherwise the low poly just copies noise); the normal map keeps the
                       ripple's look. --strict turns this off.
  --planar 5           first merge flat areas up to 5 degrees (Decimate Planar); 0 = off (default here).
                       Only kept as far as the --error check allows. Helps on clean models (hand-made,
                       LoD2); on generated ones the ripple stops it, the normal reduction does the work.

Both
  --max-faces 50000    never more triangles than this (0 = no limit; flat: only in the tidy pass)
  --min-faces 300      never fewer
  --tex 4096           texture size (default: same as the original's biggest texture, at least 2048)
  --maps color normal roughness   which textures to bake (default: color normal)
  --no-repair          don't rebuild; reduce the original surface itself (patches its holes)
  --repair-depth 10    finer rebuild (default auto: cells about the allowed error; 10 = twice as fine)
  --keep-holes         with --no-repair: don't patch the original's holes
  --smooth-angle 30    edges sharper than this stay sharp, the rest is shaded smooth
  --single-sided       one-sided material (default two-sided: generated models often have inward triangles)
  --blend              also save a .blend with original + low poly next to the glb, for checking
  --cpu                bake on the CPU (default: GPU if Cycles finds one)

Unreal: the normal map is glTF/OpenGL style. If details look lit from the wrong side, open the normal
texture and tick "Flip Green Channel".
"""
import argparse
import gc
import json
import math
import os
import sys
import time

import bpy  # noqa: I001 - bpy first (bmesh/mathutils need it when run as a module)
import bmesh
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

T0 = time.time()
LOOK_NOTE = 0.06            # look check score above which a low poly is flagged (and auto tries the other way)


def log(msg):
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


# ============================================================================ arguments

def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    p = argparse.ArgumentParser(prog="blender -b -P blender_lowpoly.py --",
                                description="Shape-adaptive low poly + texture bake for building GLBs.")
    p.add_argument("inputs", nargs="+", help=".glb files or folders with .glb files (the high poly)")
    p.add_argument("--low", help="your own low poly .glb: no reduction, only bake onto it (one input only)")
    p.add_argument("--new-uv", action="store_true", help="with --low: make new UVs even if it has some")
    p.add_argument("--error", type=float, default=0.002, help="allowed error, share of the model size")
    p.add_argument("--error-cm", type=float, default=0.0, help="allowed error in cm (model in metres)")
    p.add_argument("--strict", action="store_true",
                   help="use --error as given even if it is below the model's surface noise")
    p.add_argument("--method", choices=["auto", "merge", "vox_press", "flat", "collapse"], default="auto",
                   help="auto = merge, unless the generated surface is too open to merge (then vox_press); "
                        "merge = keep the original surface: weld, close its holes, turn faces, reduce by error "
                        "(windows, doors, roof windows stay as geometry); vox_press = rebuild on a grid "
                        "(clean but small relief is lost); flat = v6; collapse = by error on the rebuilt surface")
    p.add_argument("--open-max", type=float, default=70.0,
                   help="auto: up to this much open edge (length x size / area, after welding) the surface is "
                        "merged; above it it is rebuilt (Abtsbrede 54: 0.3, 47: 29, 43 with its holes unfilled: 160)")
    p.add_argument("--merge-error", type=float, default=0.001,
                   help="merge: allowed error is 3 cm, but at least this share of the size (0.1 %%: houses up to "
                        "30 m keep 3 cm, the 108 m Dom gets 10.8 cm instead of 76k tris at 5 cm); --error-cm wins")
    p.add_argument("--fine-cell-cm", type=float, default=15.0,
                   help="auto: vox_press rebuilds on a grid of --detail cells across the building, so its cell grows "
                        "with the building (Abtsbrede houses 7-15 cm, the 108 m Paderborn Dom 54 cm) and everything "
                        "under ~1.5 cells melts. Up to this cell size --open-max is used as it is; above it, it is "
                        "raised by cell / this (Dom: 70 x 3.6 = 252 -> merge). 0 = off")
    p.add_argument("--no-second-try", action="store_true",
                   help="auto: when the look check flags the low poly (score > 0.06), don't also make it the other "
                        "way (merge <-> vox_press) and keep the better one")
    p.add_argument("--no-look-check", action="store_true",
                   help="skip the look check (original vs low poly rendered from 8 sides, one-sided like Unreal)")
    p.add_argument("--vox", type=float, default=1.0, help="vox_press: voxel size in grid cells")
    p.add_argument("--openings", default="recess", choices=["recess", "flush", "off"],
                   help="vox_press: rebuild doors / garage doors / windows the repair lost, set back into the wall "
                        "(recess), on the wall (flush) or not at all (off)")
    p.add_argument("--recess", type=float, default=1.5, help="vox_press: depth (cells) of closed see-through holes")
    p.add_argument("--recess-max", type=float, default=4.0, help="vox_press: deepest panel recess kept (cells)")
    p.add_argument("--detail", type=float, default=200.0, help="flat: grid cells across the longest side")
    p.add_argument("--detail-cm", type=float, default=0.0, help="flat: cell size in cm (model in metres)")
    p.add_argument("--relief", type=float, default=1.5, help="flat: relief up to this many cells is pressed flat")
    p.add_argument("--tidy", type=float, default=0.1, help="flat: last pass may move the surface this share of a cell")
    p.add_argument("--planar", type=float, default=None,
                   help="merge flat areas up to this angle (deg); default 8 for flat, 0 for collapse")
    p.add_argument("--keep-holes", action="store_true", help="don't close the holes of the original")
    p.add_argument("--reducer", choices=["auto", "meshlab", "blender"], default="auto",
                   help="merge: reduce with MeshLab's quadric decimation (qem_worker.py + pymeshlab in TRELLIS.2\\"
                        "_pylibs; auto falls back to Blender's Decimate when it is missing) or with Blender's")
    p.add_argument("--qem-p95", type=float, default=0.5,
                   help="MeshLab: fewest triangles with 95 %% of the surface within this x the allowed error "
                        "(Dom, allowed 10.8 cm: 0.5 -> ~25k tris; 1.0 -> ~13k)")
    p.add_argument("--qem-python", default="",
                   help="Python that has pymeshlab (default: Blender's own, with TRELLIS.2\\_pylibs on its path)")
    p.add_argument("--keep-inside", action="store_true",
                   help="merge: keep the triangles nobody outside can see (default: deleted before reducing - "
                        "the Dom had 25 %% of its surface inside: inner walls, floors, stairs, layers under roofs)")
    p.add_argument("--no-repair", action="store_true",
                   help="don't rebuild a closed surface first (keeps the original's gaps and thin flaps)")
    p.add_argument("--thicken", type=float, default=1.5,
                   help="vox_press / flat: before the rebuild, give every paper-thin part (glass, doors, thin "
                        "edges) this many grid cells of thickness inward, so it is kept (0 = off)")
    p.add_argument("--repair-depth", type=int, default=0,
                   help="detail of the rebuilt surface: 9 = 460 cells across the model, 10 = 920 (0 = auto)")
    p.add_argument("--min-faces", type=int, default=300)
    p.add_argument("--max-faces", type=int, default=0,
                   help="most triangles of the low poly; merge takes this count even when --error would need more "
                        "(mapgen_auto.py sets it from the building's size for ordinary buildings)")
    p.add_argument("--tex", type=int, default=0, help="texture size (0 = like the original, >= 2048)")
    p.add_argument("--maps", nargs="+", default=["color", "normal", "roughness"],
                   choices=["color", "normal", "roughness"],
                   help="maps to bake (default all three: the generator marks glass as smooth - without the "
                        "roughness map the windows come out matte and dead)")
    p.add_argument("--smooth-angle", type=float, default=30.0)
    p.add_argument("--samples", type=int, default=16, help="bake samples per pixel")
    p.add_argument("--single-sided", action="store_true")
    p.add_argument("--blend", action="store_true", help="also save a .blend for checking")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--out", help="output folder (default <input folder>/lowpoly_blender)")
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args(argv)
    if a.low and len(a.inputs) != 1:
        p.error("--low works with exactly one high poly input")
    if a.method in ("flat", "vox_press") and a.no_repair:
        print(f"--no-repair: the {a.method} method needs the rebuilt closed surface, using --method collapse")
        a.method = "collapse"
    if a.method == "merge":
        a.no_repair = True                          # merge = the original's own surface, not a rebuilt one
    if a.planar is None and a.method != "auto":     # auto: set once the method is chosen (process)
        a.planar = 8.0 if a.method in ("flat", "vox_press") else 0.0
    return a


def collect_inputs(paths, out_name="lowpoly_blender"):
    files = []
    for p in paths:
        p = os.path.abspath(p)
        if os.path.isdir(p):
            files += sorted(os.path.join(p, f) for f in os.listdir(p) if f.lower().endswith(".glb"))
        elif os.path.isfile(p):
            files.append(p)
        else:
            log(f"not found, skipped: {p}")
    return [f for f in files if os.path.basename(os.path.dirname(f)) != out_name]


# ============================================================================ scene helpers

def reset_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def select_only(objs, active=None):
    for o in bpy.context.view_layer.objects:
        o.select_set(False)
    for o in objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = active or (objs[0] if objs else None)


def import_glb(path, name):
    """Import a GLB as ONE mesh object with its transform baked into the vertices."""
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=path)
    new = [o for o in bpy.data.objects if o not in before]
    meshes = [o for o in new if o.type == 'MESH']
    if not meshes:
        raise RuntimeError(f"no mesh in {path}")
    for o in meshes:
        if o.data.users > 1:
            o.data = o.data.copy()
        mw = o.matrix_world.copy()
        o.parent = None
        o.data.transform(mw)
        if mw.determinant() < 0:
            o.data.flip_normals()
        o.matrix_world = Matrix.Identity(4)
    select_only(meshes)
    if len(meshes) > 1:
        bpy.ops.object.join()
    obj = bpy.context.view_layer.objects.active
    for o in new:
        if o != obj and o.name in bpy.data.objects and o.type != 'MESH':
            bpy.data.objects.remove(o)
    obj.name = name
    return obj


def setup_cycles(args):
    sc = bpy.context.scene
    sc.render.engine = 'CYCLES'
    sc.cycles.samples = args.samples
    try:
        sc.cycles.use_denoising = False
    except AttributeError:
        pass
    sc.cycles.device = 'CPU'
    if args.cpu:
        return "CPU"
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        for kind in ("OPTIX", "CUDA", "HIP", "ONEAPI", "METAL"):
            try:
                prefs.compute_device_type = kind
            except TypeError:
                continue
            if hasattr(prefs, "refresh_devices"):
                prefs.refresh_devices()
            else:
                prefs.get_devices()
            gpus = [d for d in prefs.devices if d.type == kind]
            if gpus:
                for d in prefs.devices:
                    d.use = d.type == kind
                sc.cycles.device = 'GPU'
                return f"GPU ({kind}: {gpus[0].name})"
    except Exception as e:  # noqa: BLE001
        log(f"no GPU for Cycles ({e}), using the CPU")
    return "CPU"


# ============================================================================ geometry

FILL = 1   # material index that marks hole patches the script added (not part of the original surface)


def mesh_arrays(obj, evaluated=False, with_fill=False):
    """(vertices Nx3, triangles Mx3[, fill mask M]) of the object, with modifiers if evaluated."""
    src = obj.evaluated_get(bpy.context.evaluated_depsgraph_get()) if evaluated else obj
    me = src.to_mesh()
    me.calc_loop_triangles()
    V = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("co", V)
    T = np.empty(len(me.loop_triangles) * 3, np.int32)
    me.loop_triangles.foreach_get("vertices", T)
    if with_fill:
        M = np.empty(len(me.loop_triangles), np.int32)
        me.loop_triangles.foreach_get("material_index", M)
    src.to_mesh_clear()
    V, T = V.reshape(-1, 3).astype(np.float64), T.reshape(-1, 3)
    return (V, T, M == FILL) if with_fill else (V, T)


def sample_surface(V, T, n, rng):
    """n points spread evenly (by area) over the triangles."""
    a = V[T[:, 1]] - V[T[:, 0]]
    b = V[T[:, 2]] - V[T[:, 0]]
    area = 0.5 * np.linalg.norm(np.cross(a, b), axis=1)
    if area.sum() <= 0:
        return V[:1].copy()
    idx = rng.choice(len(T), n, p=area / area.sum())
    r1, r2 = rng.random(n), rng.random(n)
    flip = r1 + r2 > 1
    r1[flip], r2[flip] = 1 - r1[flip], 1 - r2[flip]
    return V[T[idx, 0]] + r1[:, None] * a[idx] + r2[:, None] * b[idx]


def bvh(V, T):
    return BVHTree.FromPolygons(V.tolist(), T.tolist(), all_triangles=True)


def distances(tree, P):
    out = np.empty(len(P))
    nearest = tree.find_nearest
    for i, p in enumerate(P.tolist()):
        hit = nearest(p)
        out[i] = hit[3] if hit[0] is not None else np.inf
    return out


class ErrorMeter:
    """Distance between the original and a candidate low poly, both ways, on evenly spread samples."""

    def __init__(self, high, n=60000, seed=0):
        V, T = mesh_arrays(high)
        self.n = n
        self.rng = np.random.default_rng(seed)
        self.tree = bvh(V, T)
        self.high_pts = sample_surface(V, T, n, self.rng)
        k = 200000                                    # vertices follow detail: thin parts have many
        self.high_verts = V[self.rng.choice(len(V), k, replace=False)] if len(V) > k else V

    def measure(self, V, T, fill=None):
        """fill: triangles that close holes - they have no original surface to compare with"""
        d1 = distances(bvh(V, T), self.high_pts)                                # original -> low (lost detail)
        own = T if fill is None or fill.all() else T[~fill]
        d2 = distances(self.tree, sample_surface(V, own, self.n, self.rng))     # low -> original (bulges)
        d = np.concatenate([d1, d2])
        return float(np.percentile(d, 99)), float(np.percentile(d, 99.9)), float(d.mean())

    def percentiles(self, V, T, qs=(95, 99, 99.9)):
        """Error percentiles (both ways) and the original's sample points the low poly lost by more than
        each distance asked for later: returns (percentiles, distances original -> low)."""
        d1 = distances(bvh(V, T), self.high_pts)
        d2 = distances(self.tree, sample_surface(V, T, self.n, self.rng))
        return np.percentile(np.concatenate([d1, d2]), qs), d1

    def lost_spots(self, V, T, fill, limit):
        """Places where the low poly is more than `limit` off: parts of the original it lost (thin parts,
        junctions, fins) and low-poly surface sticking out."""
        d1 = distances(bvh(V, T), self.high_verts)
        own = T if fill is None or fill.all() else T[~fill]
        S = sample_surface(V, own, self.n, self.rng)
        d2 = distances(self.tree, S)
        return np.concatenate([self.high_verts[d1 > limit], S[d2 > limit]])


def surface_noise(V, T, iterations=10):
    """Typical size of the generator's small ripple: how far vertices sit from a lightly smoothed copy
    (robust spread, so real edges and corners don't count)."""
    E = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])
    E = np.unique(np.sort(E, axis=1), axis=0)
    n = len(V)
    deg = np.bincount(E.ravel(), minlength=n).astype(np.float64)
    deg[deg == 0] = 1
    S = V.copy()
    for _ in range(iterations):
        acc = np.zeros_like(S)
        for k in range(3):
            acc[:, k] = np.bincount(E[:, 0], S[E[:, 1], k], n) + np.bincount(E[:, 1], S[E[:, 0], k], n)
        S = 0.5 * S + 0.5 * acc / deg[:, None]
    fn = np.cross(S[T[:, 1]] - S[T[:, 0]], S[T[:, 2]] - S[T[:, 0]])
    N = np.zeros_like(S)
    for k in range(3):
        for j in range(3):
            N[:, k] += np.bincount(T[:, j], fn[:, k], n)
    N /= np.maximum(np.linalg.norm(N, axis=1), 1e-30)[:, None]
    d = np.abs(((V - S) * N).sum(1))
    return float(1.4826 * np.median(d))


def smooth_by_angle(obj, angle):
    """Smooth shading, edges sharper than angle (and open/odd edges) stay sharp."""
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    thr = math.radians(angle)
    for f in bm.faces:
        f.smooth = True
    for e in bm.edges:
        e.smooth = len(e.link_faces) == 2 and e.calc_face_angle(math.pi) <= thr
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()


def split_sharp_edges(obj):
    """Cut the mesh along its sharp edges. Blender's bake shoots its rays along the vertex normals,
    which are averaged across sharp edges: on window reveals and corners the rays then run diagonally
    and pick up the wall's colour (white bands beside windows). Split, every face bakes straight on.
    The shading stays the same (those edges were sharp anyway), the glb has these splits anyway."""
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    sharp = [e for e in bm.edges if not e.smooth and len(e.link_faces) == 2]
    if sharp:
        bmesh.ops.split_edges(bm, edges=sharp)
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()
    return len(sharp)


def prepare_high(high, size, smooth_angle):
    """The original as bake source: generated models have patches of inward-facing triangles, whose
    normals would bake as black spots. Weld, turn all faces outward, fresh normals. (Only in memory.)"""
    me = high.data
    bm = bmesh.new()
    bm.from_mesh(me)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=size * 1e-6)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(me)
    bm.free()
    clear_custom_normals(high)
    smooth_by_angle(high, smooth_angle)


def openness(obj, size):
    """How open the generated surface is: total length of open edges after welding seams (0.5 cm), x size,
    / surface area - the same for a house and a cathedral. A few window sheets: ~30; a mesh whose hole filling
    was skipped by the generator (Abtsbrede 43, 2026-11-20): 160."""
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=0.005 if size > 1.5 else size * 2e-4)
    area = sum(f.calc_area() for f in bm.faces)
    open_len = sum(e.calc_length() for e in bm.edges if e.is_boundary)
    bm.free()
    return open_len * size / max(area, 1e-12)


def clean_copy(high, name, size):
    """Copy of the original for reducing: welded, no loose bits, faces turned outward, no old UVs."""
    me = high.data.copy()
    me.name = name
    low = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(low)
    bm = bmesh.new()
    bm.from_mesh(me)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=size * 1e-5)
    bmesh.ops.dissolve_degenerate(bm, edges=bm.edges, dist=size * 1e-6)
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context='VERTS')
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(me)
    bm.free()
    while me.uv_layers:
        me.uv_layers.remove(me.uv_layers[0])
    me.materials.clear()
    clear_custom_normals(low)
    return low


def thicken_inward(obj, size, t, n_dirs=24):
    """Give every part of the surface at least thickness t, inward, so the rebuild can't drop it: the
    generator often makes glass, doors and thin roof edges as paper (one sheet, no volume), and Remesh Sharp
    / the voxel remesh keep only what has an inside (Abtsbrede 43's bay window, 2026-11-20). Faces are first
    turned to the side they are seen from; then each vertex is pushed inward by t, but never further than the
    back of its own part (a ray inward): solid walls don't change, thin solids don't grow out the other side,
    paper sheets get t. Returns (share of vertices thickened, share of faces turned)."""
    flipped, _unseen, _dropped = orient_by_sight(obj, size, n_dirs)
    me = obj.data
    me.update()
    V, T = mesh_arrays(obj)
    nV = np.zeros((len(me.vertices), 3))
    me.vertices.foreach_get("normal", nV.ravel())
    tree = BVHTree.FromPolygons(V.tolist(), T.tolist())
    eps = size * 1e-4
    w = np.ones(len(V))
    for i, (p, n) in enumerate(zip(V, nV)):
        if n.dot(n) < 0.5:
            continue
        hit = tree.ray_cast(Vector(p - n * eps), Vector(-n), t)
        if hit[0] is not None:
            w[i] = min(1.0, (hit[3] + eps) / t)
    vg = obj.vertex_groups.new(name="thicken")
    for val in np.unique(np.round(w, 2)):
        idx = np.nonzero(np.round(w, 2) == val)[0].tolist()
        vg.add(idx, float(val), 'REPLACE')
    mod = obj.modifiers.new("thicken", 'SOLIDIFY')
    mod.thickness = t
    mod.offset = -1.0                                 # inward, behind the (now outward) faces
    mod.use_rim = True                                # open edges get a rim: paper becomes a closed slab
    mod.use_even_offset = False
    mod.vertex_group = vg.name
    mod.thickness_vertex_group = 0.0                  # weight 0 -> no thickness
    apply_modifiers(obj)
    obj.vertex_groups.clear()
    return float((w > 0.99).mean()), flipped


def remesh_repair(high, name, size, tol, depth=0, thicken=0.0):
    """A clean, closed version of the original: Blender's Remesh (Sharp, octree dual contouring) closes
    every gap, crack and open edge and drops zero-thickness flaps; a voxel remesh then makes it one
    clean manifold surface. Cells are about the allowed error. thicken > 0: a copy of the original with
    every part given that thickness inward (thicken_inward) is merged in by the voxel remesh, so paper-thin
    parts (glass, doors) are kept instead of dropped.
    Returns the object, cell size, depth."""
    low = clean_copy(high, name, size)
    if not depth:
        depth = int(min(11, max(8, math.ceil(math.log2(size / (0.9 * 1.25 * tol))))))
    sheets = None
    if thicken > 0:
        t0 = time.time()
        sheets = clean_copy(high, name + "_thickened", size)
        share, flipped = thicken_inward(sheets, size, thicken)
        log(f"thickened inward by {thicken * 100 if size > 1.5 else thicken:.3g}{' cm' if size > 1.5 else ''} "
            f"(never through the back of a part; {share * 100:.0f} % of the surface had no back that close), "
            f"{flipped * 100:.0f} % of the faces turned first ({time.time() - t0:.0f}s; --thicken 0: off)")
    mod = low.modifiers.new("repair", 'REMESH')
    mod.mode = 'SHARP'
    mod.octree_depth = depth
    mod.scale = 0.9
    mod.sharpness = 1.0
    mod.use_remove_disconnected = False
    try:
        mod.use_smooth_shade = False
    except AttributeError:
        pass
    apply_modifiers(low)
    if sheets is not None:
        # Remesh Sharp made the closed solid (gaps closed, inside filled) but dropped the paper parts; the
        # thickened copy still has them as slabs. Its layers cross each other, which Remesh Sharp gets
        # wrong (holes), and alone it leaks (the inside would stay hollow), so: both together into the
        # voxel remesh below, which merges overlapping closed shapes into one solid.
        bm = bmesh.new()
        bm.from_mesh(low.data)
        bm.from_mesh(sheets.data)
        bm.to_mesh(low.data)
        bm.free()
        low.data.update()
        me = sheets.data
        bpy.data.objects.remove(sheets)
        bpy.data.meshes.remove(me)
    # dual contouring leaves tiny tunnels and edges shared by 3+ faces, which stop the reduction;
    # a voxel remesh of the now closed shape makes one clean manifold surface
    cell = size / (2 ** depth * 0.9)
    vox = low.modifiers.new("clean", 'REMESH')
    vox.mode = 'VOXEL'
    vox.voxel_size = cell
    vox.adaptivity = 0.0
    try:
        vox.use_smooth_shade = False
    except AttributeError:
        pass
    apply_modifiers(low)
    bm = bmesh.new()
    bm.from_mesh(low.data)
    bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 3],
                          quad_method='BEAUTY', ngon_method='BEAUTY')
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(low.data)
    bm.free()
    low.data.update()
    return low, cell, depth


def clear_custom_normals(obj):
    select_only([obj])
    try:
        bpy.ops.mesh.customdata_custom_splitnormals_clear()
    except Exception:  # noqa: BLE001 - nothing to clear / operator missing in this version
        pass


def apply_planar(low, angle):
    bm = bmesh.new()
    bm.from_mesh(low.data)
    bmesh.ops.dissolve_limit(bm, angle_limit=math.radians(angle), use_dissolve_boundaries=False,
                             verts=bm.verts, edges=bm.edges, delimit={'NORMAL', 'MATERIAL'})
    bmesh.ops.triangulate(bm, faces=bm.faces, quad_method='BEAUTY', ngon_method='EAR_CLIP')
    bm.to_mesh(low.data)
    bm.free()
    low.data.update()


def boundary_loops(bm):
    """Every hole as a list of vertex indices (open edges walked round; holes that touch each other at
    a vertex are split there). Works even where neighbouring faces disagree about their winding."""
    bm.verts.index_update()
    bm.edges.index_update()
    adj = {}
    for e in bm.edges:
        if e.is_boundary:
            a, b = e.verts[0].index, e.verts[1].index
            adj.setdefault(a, []).append((b, e.index))
            adj.setdefault(b, []).append((a, e.index))
    used, loops = set(), []
    for v0 in list(adj):
        for v1, e0 in adj[v0]:
            if e0 in used:
                continue
            used.add(e0)
            walk, v = [v0], v1
            while v != v0:
                walk.append(v)
                nxt = [(a, e) for a, e in adj[v] if e not in used]
                if not nxt:
                    walk = None
                    break
                back = [(a, e) for a, e in nxt if a == v0]       # close the loop as soon as possible
                a, e = back[0] if back and len(walk) > 2 else nxt[0]
                used.add(e)
                v = a
            if walk:
                loops += split_at_repeats(walk)
    return loops


def split_at_repeats(walk):
    res, stack, pos = [], [], {}
    for v in walk:
        if v in pos:
            i = pos[v]
            res.append(stack[i:])
            for u in stack[i + 1:]:
                del pos[u]
            stack = stack[:i + 1]
        else:
            pos[v] = len(stack)
            stack.append(v)
    res.append(stack)
    return [r for r in res if len(r) >= 3]


def ear_clip(P, nrm):
    """Triangulate a closed 3D loop by cutting off the sharpest convex corner again and again
    (zips cracks shut from their ends, fills flat holes like ear clipping). Returns index triples."""
    idx = list(range(len(P)))
    tris = []
    while len(idx) > 3:
        Q = P[idx]
        a = np.roll(Q, 1, 0) - Q
        b = np.roll(Q, -1, 0) - Q
        cosang = (a * b).sum(1) / np.maximum(np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), 1e-20)
        convex = (np.cross(b, a) @ nrm) >= 0
        score = np.where(convex, cosang, cosang - 3.0)        # prefer convex corners, then the sharpest
        k = int(np.argmax(score))
        tris.append((idx[k - 1], idx[k], idx[(k + 1) % len(idx)]))
        del idx[k]
    tris.append(tuple(idx))
    return tris


def fill_holes(obj, size):
    """Close the gaps in the surface with patches (generated models have hundreds: open dormer fronts,
    cracks at roof ridges, open bases). Not filled: outlines of single-layer sheets (the patch would lie
    on the sheet itself) and huge bent openings. Patches are tagged: the error check ignores them, the
    bake paints them from their surroundings. Returns (holes closed, holes left)."""
    me = obj.data
    V, T = mesh_arrays(obj)
    me.calc_loop_triangles()
    tri_poly = np.empty(len(me.loop_triangles), np.int32)
    me.loop_triangles.foreach_get("polygon_index", tri_poly)
    tree = bvh(V, T)
    bm = bmesh.new()
    bm.from_mesh(me)
    bm.verts.ensure_lookup_table()
    loops = [[bm.verts[i] for i in idx] for idx in boundary_loops(bm)]
    closed = left = 0
    for vs in loops:
        P = np.array([v.co[:] for v in vs])
        nrm = np.cross(P, np.roll(P, -1, 0)).sum(0)       # Newell normal: the side the hole faces
        ln = np.linalg.norm(nrm)
        diam = float(np.ptp(P, 0).max())
        if ln < 1e-12 or diam < 1e-9:
            continue
        nrm /= ln
        bent = float(np.abs((P - P.mean(0)) @ nrm).max()) > 0.2 * diam
        if diam > 0.25 * size and bent:
            left += 1
            continue
        tris = ear_clip(P, nrm)
        # a patch lying on existing faces away from the hole's rim = outline of a single-layer sheet
        rim = {v.index for v in vs}
        mids = np.array([P[list(t)].mean(0) for t in tris[:: max(1, len(tris) // 16)]])
        on_sheet = 0
        for m in mids.tolist():
            hit = tree.find_nearest(m)
            if hit[0] is not None and hit[3] < 0.002 * size:
                poly = me.polygons[int(tri_poly[hit[2]])]
                on_sheet += not any(i in rim for i in poly.vertices)
        if on_sheet > len(mids) / 2:
            left += 1
            continue
        for t in tris:
            try:
                bm.faces.new([vs[i] for i in t]).material_index = FILL
            except ValueError:                              # that face exists already
                pass
        closed += 1
    bm.to_mesh(me)
    bm.free()
    me.update()
    return closed, left


def sphere_dirs(n):
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    th = np.pi * (1 + 5 ** 0.5) * i
    return np.stack([np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)], 1)


def render_sides(obj, res=1200, elevs=(0, 12, 25, 40, 55, 70, 85), n_az=24):
    """How each triangle is seen from outside: the model rendered with each triangle's number as its colour
    (Cycles, 1 sample, no filtering) from all round - n_az directions at elevation 0 (fewer higher up) for
    each of `elevs` degrees, parallel (orthographic) like a far-away viewer, never from below the ground.
    Returns (pixels that saw its front, pixels that saw its back) per polygon."""
    import shutil
    import tempfile
    sc = bpy.context.scene
    keep = dict(engine=sc.render.engine, x=sc.render.resolution_x, y=sc.render.resolution_y,
                pct=sc.render.resolution_percentage, film=sc.render.film_transparent, cam=sc.camera,
                path=sc.render.filepath, fmt=sc.render.image_settings.file_format,
                mode=sc.render.image_settings.color_mode, depth=sc.render.image_settings.color_depth,
                view=sc.view_settings.view_transform, world=sc.world)
    cyc = {k: getattr(sc.cycles, k) for k in ("samples", "use_denoising", "max_bounces", "filter_width",
                                              "use_adaptive_sampling", "pixel_filter_type")}
    me = obj.data.copy()
    F = len(me.polygons)
    att = me.attributes.new("_fid", 'FLOAT', 'FACE')
    att.data.foreach_set("value", (np.arange(F) + 1).astype(np.float32))
    mat = bpy.data.materials.new("_fid")
    mat.use_nodes = True
    nt = mat.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    at = nt.nodes.new("ShaderNodeAttribute")
    at.attribute_name, at.attribute_type = "_fid", 'GEOMETRY'
    geo = nt.nodes.new("ShaderNodeNewGeometry")
    rgb = nt.nodes.new("ShaderNodeCombineColor")
    em = nt.nodes.new("ShaderNodeEmission")
    nt.links.new(at.outputs["Fac"], rgb.inputs[0])                 # R: triangle number + 1
    nt.links.new(geo.outputs["Backfacing"], rgb.inputs[1])         # G: 1 = its back was seen
    nt.links.new(rgb.outputs[0], em.inputs["Color"])
    em.inputs["Strength"].default_value = 1.0
    nt.links.new(em.outputs[0], out.inputs["Surface"])
    me.materials.clear()
    me.materials.append(mat)
    me.polygons.foreach_set("material_index", np.zeros(F, np.int32))
    tmp_obj = bpy.data.objects.new("_fid", me)
    tmp_obj.matrix_world = obj.matrix_world
    sc.collection.objects.link(tmp_obj)
    hidden_before = {o.name: o.hide_render for o in sc.objects}
    for o in sc.objects:
        o.hide_render = o is not tmp_obj
    world = bpy.data.worlds.new("_fid")
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.0
    cam_data = bpy.data.cameras.new("_fid_cam")
    cam = bpy.data.objects.new("_fid_cam", cam_data)
    sc.collection.objects.link(cam)
    tmp = tempfile.mkdtemp(prefix="seen_")
    front = np.zeros(F + 1, np.int64)
    back = np.zeros(F + 1, np.int64)
    try:
        sc.render.engine = 'CYCLES'
        sc.cycles.samples, sc.cycles.use_denoising, sc.cycles.max_bounces = 1, False, 0
        sc.cycles.filter_width, sc.cycles.use_adaptive_sampling, sc.cycles.pixel_filter_type = 0.01, False, 'BOX'
        sc.view_settings.view_transform = 'Raw'
        sc.render.film_transparent = True
        sc.render.image_settings.file_format = 'OPEN_EXR'
        sc.render.image_settings.color_depth = '32'
        sc.render.image_settings.color_mode = 'RGBA'
        sc.render.resolution_x = sc.render.resolution_y = res
        sc.render.resolution_percentage = 100
        sc.world = world
        V = np.empty(len(me.vertices) * 3, np.float32)
        me.vertices.foreach_get("co", V)
        V = V.reshape(-1, 3)
        Mw = np.array(obj.matrix_world)
        W = V @ Mw[:3, :3].T + Mw[:3, 3]
        lo, hi = W.min(0), W.max(0)
        c = Vector(((lo + hi) / 2).tolist())
        r = float(np.linalg.norm(hi - lo)) / 2
        cam_data.type = 'ORTHO'
        cam_data.ortho_scale = 2.05 * r
        cam_data.clip_end = 10 * r
        sc.camera = cam
        for el in elevs:
            k_az = max(4, int(round(n_az * math.cos(math.radians(el)))))
            for k in range(k_az):
                az = math.radians(360.0 * k / k_az + (180.0 / k_az if el % 2 else 0.0))
                e = math.radians(el)
                d = Vector((math.cos(e) * math.sin(az), math.cos(e) * math.cos(az), math.sin(e)))
                cam.location = c + d * (3 * r)
                cam.rotation_euler = (-d).to_track_quat('-Z', 'Y').to_euler()
                sc.render.filepath = os.path.join(tmp, "v.exr")
                bpy.ops.render.render(write_still=True)
                img = bpy.data.images.load(sc.render.filepath)
                px = np.empty(res * res * 4, np.float32)
                img.pixels.foreach_get(px)
                bpy.data.images.remove(img)
                px = px.reshape(-1, 4)
                px = px[px[:, 3] > 0.5]
                ids = np.rint(px[:, 0]).astype(np.int64).clip(0, F)
                b = px[:, 1] > 0.5
                front += np.bincount(ids[~b], minlength=F + 1)
                back += np.bincount(ids[b], minlength=F + 1)
    finally:
        bpy.data.objects.remove(tmp_obj)
        bpy.data.meshes.remove(me)
        bpy.data.materials.remove(mat)
        bpy.data.objects.remove(cam)
        bpy.data.cameras.remove(cam_data)
        sc.world = keep["world"]
        bpy.data.worlds.remove(world)
        for o in sc.objects:
            if o.name in hidden_before:
                o.hide_render = hidden_before[o.name]
        sc.render.engine, sc.render.resolution_x, sc.render.resolution_y = keep["engine"], keep["x"], keep["y"]
        sc.render.resolution_percentage, sc.render.film_transparent = keep["pct"], keep["film"]
        sc.camera, sc.render.filepath = keep["cam"], keep["path"]
        sc.render.image_settings.file_format = keep["fmt"]
        sc.render.image_settings.color_mode = keep["mode"]
        sc.render.image_settings.color_depth = keep["depth"]
        sc.view_settings.view_transform = keep["view"]
        for k, v in cyc.items():
            setattr(sc.cycles, k, v)
        shutil.rmtree(tmp, ignore_errors=True)
    return front[1:], back[1:]


def drop_hidden(obj, size):
    """Delete every triangle nobody outside can see (render_sides: seen in no pixel from any direction round
    and above). Everything seen through a window, a sound opening or a slit stays. Gone: inner walls, floors,
    stairs, the roof's board layer, the back of a wall behind its glass, the underside. (Rays sent out from
    each triangle missed most of what is seen through an opening: windows and slits came out see-through.)
    Returns (triangles removed, share of the area removed)."""
    front, back = render_sides(obj)
    seen = (front + back) > 0
    if not seen.any() or seen.all():
        return 0, 0.0
    A = np.empty(len(obj.data.polygons), np.float32)
    obj.data.polygons.foreach_get("area", A)
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.faces.ensure_lookup_table()
    bmesh.ops.delete(bm, geom=[bm.faces[i] for i in np.nonzero(~seen)[0]], context='FACES_ONLY')
    bmesh.ops.delete(bm, geom=[e for e in bm.edges if not e.link_faces], context='EDGES')
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context='VERTS')
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()
    return int((~seen).sum()), float(A[~seen].sum() / max(A.sum(), 1e-30))


def orient_by_render(obj):
    """Turn every triangle to the side the viewers outside see (render_sides): seen more from the back ->
    turned. Not seen at all: left as it is. Returns the share turned."""
    front, back = render_sides(obj)
    flip = back > front
    if flip.any():
        bm = bmesh.new()
        bm.from_mesh(obj.data)
        bm.faces.ensure_lookup_table()
        bmesh.ops.reverse_faces(bm, faces=[bm.faces[i] for i in np.nonzero(flip)[0]])
        bm.to_mesh(obj.data)
        bm.free()
        obj.data.update()
    return float(flip.mean())


def orient_by_sight(obj, size, n_dirs=48):
    """Turn every triangle to the side it is seen from: rays go into both half-spaces, the side where
    more of them escape is outside. Triangles seen from neither side follow their neighbours."""
    from collections import deque
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.faces.ensure_lookup_table()
    tree = BVHTree.FromBMesh(bm)
    dirs = [Vector(d) for d in sphere_dirs(n_dirs)]
    eps = size * 1e-4
    cast = tree.ray_cast
    score = np.zeros(len(bm.faces), np.int32)
    seen = np.zeros(len(bm.faces), bool)
    for f in bm.faces:
        c, n = f.calc_center_median(), f.normal
        s = 0
        for d in dirs:
            dn = d.dot(n)
            if abs(dn) < 0.05:
                continue
            side = 1 if dn > 0 else -1
            if cast(c + n * (eps * side), d)[0] is None:
                s += side
                seen[f.index] = True
        score[f.index] = s
    o = np.where(score < 0, -1, 1)
    known = score != 0
    queue = deque(np.nonzero(known)[0].tolist())
    while queue:
        fi = queue.popleft()
        for loop in bm.faces[fi].loops:
            other = loop.link_loop_radial_next
            if other is loop or len(loop.edge.link_faces) != 2:
                continue
            gi = other.face.index
            if not known[gi]:
                o[gi] = o[fi] * (1 if other.vert != loop.vert else -1)
                known[gi] = True
                queue.append(gi)
    flip = [bm.faces[i] for i in np.nonzero(o < 0)[0]]
    if flip:
        bmesh.ops.reverse_faces(bm, faces=flip)
    # whole pieces that no ray from outside reaches (inner shells, enclosed cavities) are dropped
    comp = np.full(len(bm.faces), -1)
    hidden = []
    for f0 in bm.faces:
        if comp[f0.index] >= 0:
            continue
        stack, members = [f0], []
        comp[f0.index] = f0.index
        while stack:
            f = stack.pop()
            members.append(f)
            for e in f.edges:
                for g in e.link_faces:
                    if comp[g.index] < 0:
                        comp[g.index] = f0.index
                        stack.append(g)
        if not seen[[f.index for f in members]].any():
            hidden += members
    if hidden and len(hidden) < len(bm.faces):
        bmesh.ops.delete(bm, geom=hidden, context='FACES')
    else:
        hidden = []
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()
    return len(flip) / max(len(o), 1), float((~seen).mean()), len(hidden)


def orient_like(high, low, size):
    """Turn the original's triangles the same way as the nearest low-poly triangle, so its normals
    (bake source) point outward too."""
    Vl, Tl = mesh_arrays(low)
    nl = np.cross(Vl[Tl[:, 1]] - Vl[Tl[:, 0]], Vl[Tl[:, 2]] - Vl[Tl[:, 0]])
    tree = bvh(Vl, Tl)
    me = high.data
    C = np.empty(len(me.polygons) * 3, np.float32)
    me.polygons.foreach_get("center", C)
    N = np.empty(len(me.polygons) * 3, np.float32)
    me.polygons.foreach_get("normal", N)
    C, N = C.reshape(-1, 3), N.reshape(-1, 3)
    near = tree.find_nearest
    limit = 0.05 * size
    flip = np.zeros(len(C), bool)
    for i, c in enumerate(C.tolist()):
        hit = near(c, limit)
        if hit[0] is not None:
            flip[i] = float(np.dot(N[i], nl[hit[2]])) < 0
    if flip.any():
        bm = bmesh.new()
        bm.from_mesh(me)
        bm.faces.ensure_lookup_table()
        bmesh.ops.reverse_faces(bm, faces=[bm.faces[i] for i in np.nonzero(flip)[0]])
        bm.to_mesh(me)
        bm.free()
        me.update()
    return float(flip.mean())


def replace_mesh(obj, me):
    old = obj.data
    obj.data = me
    if old.users == 0:
        bpy.data.meshes.remove(old)


def apply_modifiers(obj):
    dg = bpy.context.evaluated_depsgraph_get()
    me = bpy.data.meshes.new_from_object(obj.evaluated_get(dg))
    obj.modifiers.clear()
    replace_mesh(obj, me)


def collapse_search(low, meter, tol, args, keep_group=None):
    """Decimate-Collapse ratio for the low's current mesh: halve the triangles while the error allows,
    then narrow down. Returns (ratio, {ratio: (tris, error)}, modifier)."""
    note = lambda e: f"{e[0] / tol:.2f}x / {e[1] / tol:.2f}x tol"  # noqa: E731
    F = len(low.data.polygons)
    mod = low.modifiers.get("collapse") or low.modifiers.new("collapse", 'DECIMATE')
    mod.decimate_type = 'COLLAPSE'
    mod.use_collapse_triangulate = True
    if keep_group:                                     # vertices in the group are not touched
        mod.vertex_group = keep_group
        mod.invert_vertex_group = True
        mod.vertex_group_factor = 1.0
    cache = {}

    def check(r):
        mod.ratio = r
        V, T, M = mesh_arrays(low, evaluated=True, with_fill=True)
        e = meter.measure(V, T, M)
        ok = e[0] <= tol and e[1] <= 3 * tol
        cache[r] = (len(T), e)
        log(f"  {len(T):>9,} tris: {'ok ' if ok else 'too far'} ({note(e)})")
        return ok

    r_min = min(1.0, max(args.min_faces / F, 1e-5))
    r_cap = min(1.0, args.max_faces / F) if args.max_faces else 1.0
    ok_r, bad_r = r_cap, None
    r = min(0.5, r_cap)
    while r >= r_min:
        if check(r):
            ok_r, r = r, r / 2
        else:
            bad_r = r
            break
    if bad_r is None and ok_r > r_min and r < r_min:     # never failed: try the floor
        ok_r = r_min if check(r_min) else ok_r
    if bad_r is not None and bad_r < ok_r:              # (equal: even --max-faces is too few)
        for _ in range(4):                                # narrow down between ok and too far
            mid = math.sqrt(ok_r * bad_r)
            if check(mid):
                ok_r = mid
            else:
                bad_r = mid
    if ok_r < 1.0 and ok_r not in cache:
        check(ok_r)
    if ok_r >= 1.0:
        cache[1.0] = (F, meter.measure(*mesh_arrays(low, with_fill=True)))
    return ok_r, cache, mod


def qem_reduce(low, meter, tol, args):
    """merge: reduce with MeshLab's quadric decimation (qem_worker.py, own process). Blender's Decimate gets
    stuck on generated meshes (the Dom: no lower than ~35k tris, and folds parts on the way: mean error
    12 cm); MeshLab's keeps normals from flipping and goes down cleanly (Dom outside: 25k tris with 95 % of the
    surface within 5.4 cm, 15k within 9 cm). Count = the fewest triangles whose 95 % error stays within
    --qem-p95 x the allowed error; then the spots it lost by more than 2x the allowed error (door and window
    recesses, sound openings, pinnacles) get a higher weight and it is made again at that count.
    Returns the error tuple like reduce_by_shape, or None when pymeshlab is missing (then Blender reduces)."""
    import shutil
    import subprocess
    import tempfile
    here = os.path.dirname(os.path.abspath(__file__))
    worker = os.path.join(here, "qem_worker.py")
    py = args.qem_python or sys.executable
    env = dict(os.environ)
    libs = os.path.join(here, "_pylibs")
    env["PYTHONPATH"] = libs + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env.pop("PYTHONHOME", None)
    V, T = mesh_arrays(low)
    F = len(T)
    tmp = tempfile.mkdtemp(prefix="qem_")
    try:
        np.savez(os.path.join(tmp, "in.npz"), V=V, T=T)
        counts, n = [], F * 0.5
        if args.max_faces:                              # a cap: counts start there (taken if nothing below fits)
            n = min(n, float(args.max_faces))
        while n >= max(args.min_faces, 200):
            counts.append(int(n))
            n /= 1.3
        if not counts:
            return None

        def load(path):
            q = np.load(path)
            return np.asarray(q["V"], np.float64), np.asarray(q["T"], np.int64)

        def run(n, out, weighted=False):
            r = subprocess.run([py, worker, os.path.join(tmp, "in.npz"), out, "--target", str(n)]
                               + (["--weighted"] if weighted else []), env=env, capture_output=True, text=True)
            if r.returncode != 0 or not os.path.exists(out):
                return (r.stderr or r.stdout).strip().splitlines()[-1:] or ["?"]
            return None

        limit = args.qem_p95 * tol
        cache = {}

        def check(i):                                    # each count made from the full mesh: made in steps
            if i not in cache:                           # (half, a third ...) the rare big errors grow
                t = time.time()
                out = os.path.join(tmp, f"c_{counts[i]}.npz")
                err = run(counts[i], out)
                if err:
                    raise RuntimeError(err[0][:160])
                Vc, Tc = load(out)
                pc, _ = meter.percentiles(Vc, Tc)
                cache[i] = pc
                log(f"    {len(Tc):>9,} tris: 95 % within {pc[0] * 100:.1f} cm, 99 % {pc[1] * 100:.1f} cm "
                    f"({'ok' if pc[0] <= limit else 'too far'}; {time.time() - t:.0f}s)")
            return cache[i][0] <= limit

        try:
            lo_i, hi_i = 0, len(counts) - 1             # counts fall with i; find the last index that is ok
            if not check(lo_i):
                best = None
            elif check(hi_i):
                best = hi_i
            else:
                while hi_i - lo_i > 1:
                    mid = (lo_i + hi_i) // 2
                    if check(mid):
                        lo_i = mid
                    else:
                        hi_i = mid
                best = lo_i
        except RuntimeError as ex:
            log(f"  MeshLab decimation not available ({ex}) - reducing with Blender instead. To get it: "
                f"\"{py}\" -m pip install --target \"{libs}\" pymeshlab")
            return None
        if best is None and args.max_faces:            # the cap wins over the error goal
            best = 0
            log(f"  --max-faces {args.max_faces:,}: taken although 95 % of the surface is within "
                f"{cache[0][0] * 100:.1f} cm (goal {limit * 100:.1f} cm) - the texture and normal map carry the rest")
        if best is None:
            return None                                 # even half the triangles is too far: Blender's way
        target = counts[best]
        Vb, Tb = load(os.path.join(tmp, f"c_{target}.npz"))
        pb, d1 = meter.percentiles(Vb, Tb)
        # spots it lost: the original's vertices near those sample points get 30x the weight, made again
        from mathutils.kdtree import KDTree
        spots = meter.high_pts[d1 > 2 * tol]
        if len(spots):
            kd = KDTree(len(V))
            for i, v in enumerate(V.tolist()):
                kd.insert(v, i)
            kd.balance()
            W = np.ones(len(V))
            near = set()
            for p in spots.tolist():
                near.update(i for _, i, _ in kd.find_range(p, 2 * tol))
            W[list(near)] = 30.0
            np.savez(os.path.join(tmp, "in.npz"), V=V, T=T, W=W)
            if run(target, os.path.join(tmp, "w.npz"), weighted=True) is None:
                Vw, Tw = load(os.path.join(tmp, "w.npz"))
                pw, _ = meter.percentiles(Vw, Tw)
                log(f"  lost spots ({len(spots):,} of {len(meter.high_pts):,} samples > {2 * tol * 100:.0f} cm off) "
                    f"weighted, made again: 95 % {pb[0] * 100:.1f} -> {pw[0] * 100:.1f} cm, 99 % {pb[1] * 100:.1f} "
                    f"-> {pw[1] * 100:.1f} cm")
                if pw[1] < pb[1] and pw[0] <= max(limit, pb[0]):
                    Vb, Tb, pb = Vw, Tw, pw
        me = bpy.data.meshes.new(low.data.name)
        me.from_pydata(Vb.tolist(), [], Tb.tolist())
        me.update()
        replace_mesh(low, me)
        low.modifiers.clear()
        low.vertex_groups.clear()
        return meter.measure(Vb, Tb)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def reduce_by_shape(low, meter, tol, args):
    """Smallest triangle count whose error stays within tol (99 % of the surface) and 3*tol (99.9 %).
    Then the places that lost a detail anyway (more than 2*tol off: fins, thin parts, junctions) keep
    their triangles and the rest is reduced again - so complex spots stay detailed, plain ones get few."""
    note = lambda e: f"{e[0] / tol:.2f}x / {e[1] / tol:.2f}x tol"  # noqa: E731
    F0 = len(low.data.polygons)

    # 1. optional planar merge, halved until it passes the error check
    angle = args.planar
    while angle >= 0.5:
        keep = low.data.copy()
        apply_planar(low, angle)
        e = meter.measure(*mesh_arrays(low, with_fill=True))
        if e[0] <= tol and e[1] <= 3 * tol:
            log(f"  planar {angle:g} deg: {F0:,} -> {len(low.data.polygons):,} tris ({note(e)})")
            bpy.data.meshes.remove(keep)
            break
        log(f"  planar {angle:g} deg moves the surface too much ({note(e)}), trying {angle / 2:g}")
        replace_mesh(low, keep)
        angle /= 2

    # 2. collapse over the whole model
    ok_r, cache, mod = collapse_search(low, meter, tol, args)

    # 3. keep lost details: lock the vertices around them, reduce the rest again
    from mathutils.kdtree import KDTree
    locked = set()
    rad = 2 * tol
    for rnd in range(1, 4):
        if ok_r >= 1.0:
            break
        mod.ratio = ok_r
        V, T, M = mesh_arrays(low, evaluated=True, with_fill=True)
        spots = meter.lost_spots(V, T, M, 2 * tol)
        if len(spots) < 20:
            break
        if rnd == 1:                                    # start from a safely reduced copy, not full density
            safe = [r for r, (n, e) in cache.items() if r < 1.0 and e[1] <= 0.5 * tol]
            if safe:
                mod.ratio = min(safe)
                apply_modifiers(low)
        Vb = mesh_arrays(low)[0]
        kd = KDTree(len(Vb))
        for i, v in enumerate(Vb.tolist()):
            kd.insert(v, i)
        kd.balance()
        before = len(locked)
        for p in spots.tolist():
            locked.update(i for _, i, _ in kd.find_range(p, rad))
        log(f"  round {rnd}: {len(spots):,} points lost a detail -> keeping {len(locked):,} vertices "
            f"(+{len(locked) - before:,}) of {len(Vb):,}, reducing the rest again")
        vg = low.vertex_groups.get("keep") or low.vertex_groups.new(name="keep")
        vg.add(sorted(locked), 1.0, 'REPLACE')
        ok_r, cache, mod = collapse_search(low, meter, tol, args, keep_group="keep")

    final = cache[ok_r][1]
    if ok_r < 1.0:
        mod.ratio = ok_r
        apply_modifiers(low)
    else:
        low.modifiers.clear()
    low.vertex_groups.clear()
    if args.max_faces and len(low.data.polygons) >= args.max_faces and final[0] > tol:
        log(f"  note: --max-faces {args.max_faces:,} is below what --error needs")
    return final


def finish_low(low, size):
    """Triangles only; no flat-collapsed, doubled or loose bits (reducing folds thin parts into
    triangles lying on top of each other - an exporter would delete one of them and leave a hole)."""
    bm = bmesh.new()
    bm.from_mesh(low.data)
    bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 3])
    bmesh.ops.dissolve_degenerate(bm, edges=bm.edges, dist=size * 1e-6)
    bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 3])
    bm.verts.index_update()
    groups = {}
    for f in bm.faces:
        groups.setdefault(tuple(sorted(v.index for v in f.verts)), []).append(f)
    doubled = [f for g in groups.values() if len(g) > 1 for f in g]
    if doubled:
        bmesh.ops.delete(bm, geom=doubled, context='FACES_ONLY')
    bmesh.ops.delete(bm, geom=[e for e in bm.edges if not e.link_faces], context='EDGES')
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context='VERTS')
    bm.to_mesh(low.data)
    bm.free()
    return len(doubled)


def unwrap(obj, tex, margin_px=4):
    """Smart UV Project + pack. The gap between islands is margin_px texture pixels (FRACTION). Blender's default
    margin is SCALED, which grows with the number of islands: a merge low poly has 10-20k islands (every edge
    over --smooth-angle is split), and with margin 0.003 SCALED the Dom's 61k-tris low poly used 1.6 % of its
    texture (texel 33 cm); with 4 px FRACTION 37 % (texel 7 cm). The vox_press low poly: 26 % -> 51 %.
    Returns the share of the texture the islands cover."""
    margin = margin_px / float(tex)
    select_only([obj])
    bpy.ops.object.mode_set(mode='EDIT')
    bpy.ops.mesh.select_all(action='SELECT')
    bpy.ops.uv.smart_project(angle_limit=math.radians(66), island_margin=margin, area_weight=0.0,
                             correct_aspect=True, scale_to_bounds=False)
    try:
        try:                                            # concave shapes pack tighter (more texels per face)
            bpy.ops.uv.pack_islands(rotate=True, margin=margin, shape_method='CONCAVE', margin_method='FRACTION')
        except TypeError:
            bpy.ops.uv.pack_islands(rotate=True, margin=margin)
    except (RuntimeError, TypeError) as e:
        log(f"  (pack islands skipped: {e})")
    bpy.ops.object.mode_set(mode='OBJECT')
    uv = np.empty(len(obj.data.loops) * 2, np.float32)
    obj.data.uv_layers.active.data.foreach_get("uv", uv)
    uv = uv.reshape(-1, 2)
    used = 0.0
    for poly in obj.data.polygons:                      # shoelace per face
        i = np.arange(poly.loop_start, poly.loop_start + poly.loop_total)
        x, y = uv[i, 0], uv[i, 1]
        used += abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))) / 2
    return used


def align_low(low, high, size):
    """Bake-only mode: move the low poly onto the original if it sits somewhere else."""
    def box(o):
        V = mesh_arrays(o)[0]
        return V.min(0), V.max(0)
    lo_h, hi_h = box(high)
    lo_l, hi_l = box(low)
    shift = (lo_h + hi_h) / 2 - (lo_l + hi_l) / 2
    if np.linalg.norm(shift) > 0.01 * size:
        low.data.transform(Matrix.Translation(shift.tolist()))
        log(f"  low poly was {np.linalg.norm(shift):.3g} units away from the original: moved onto it")
    ratio = (hi_l - lo_l) / np.maximum(hi_h - lo_h, 1e-9)
    if np.any(np.abs(ratio - 1) > 0.05):
        log(f"  WARNING: low poly size differs from the original ({np.round(ratio, 2)}x): check its scale")


# ============================================================================ flat method (remesh + planar)
# Big flat parts (walls, roof sides) are found and made really flat; small relief on them that the
# simplified mesh could not hold cleanly is pressed into the wall as a whole (it stays in the texture and
# the normal map); the rest is rebuilt on a coarser grid (Remesh Sharp) and its flat areas are merged
# (Decimate Planar). Numpy only.

def face_adjacency(T, nv):
    """For every triangle its 3 edge neighbours (-1 where the edge is open or shared by 3+)."""
    M = len(T)
    e = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]).astype(np.int64)
    key = np.minimum(e[:, 0], e[:, 1]) * nv + np.maximum(e[:, 0], e[:, 1])
    order = np.argsort(key, kind="stable")
    ks = key[order]
    same_next = np.zeros(len(ks), bool)
    same_next[:-1] = ks[1:] == ks[:-1]
    same_prev = np.zeros(len(ks), bool)
    same_prev[1:] = same_next[:-1]
    ends = np.ones(len(ks), bool)                       # the edge after next is a different one
    ends[:-2] = ~same_next[1:-1]
    i = np.nonzero(same_next & ~same_prev & ends)[0]    # edges shared by exactly two triangles
    a, b = order[i], order[i + 1]
    nb = np.full(3 * M, -1, np.int64)
    nb[a] = b % M
    nb[b] = a % M
    return nb.reshape(3, M).T


def tri_normals(V, T):
    n = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
    ln = np.linalg.norm(n, axis=1)
    return n / np.maximum(ln, 1e-30)[:, None], 0.5 * ln


def flatten_ripple(V, T, nb, angle=20.0, n_iter=20, v_iter=5):
    """Edge-keeping smoothing: face normals are averaged with neighbours facing a similar way (edges sharper
    than `angle` stay), then the vertices follow a little. Returns (vertices, smoothed face normals)."""
    V = V.copy()
    ok = nb >= 0
    nbs = np.where(ok, nb, 0)
    N, A = tri_normals(V, T)
    s2 = 2 * (np.sin(np.radians(angle) / 2)) ** 2      # 2 * (sigma)^2 with sigma = half the chord at `angle`
    for _ in range(n_iter):
        acc = N * (A * 0.5)[:, None]
        for k in range(3):
            Nk = N[nbs[:, k]]
            w = np.exp(-((Nk - N) ** 2).sum(1) / s2) * A[nbs[:, k]] * ok[:, k]
            acc += Nk * w[:, None]
        N = acc / np.maximum(np.linalg.norm(acc, axis=1), 1e-30)[:, None]
    nv = len(V)
    cnt = np.bincount(T.ravel(), minlength=nv).astype(np.float64)
    cnt[cnt == 0] = 1
    for _ in range(v_iter):
        C = V[T].mean(1)
        d = np.zeros_like(V)
        for j in range(3):
            proj = ((C - V[T[:, j]]) * N).sum(1)[:, None] * N
            for k in range(3):
                d[:, k] += np.bincount(T[:, j], proj[:, k], nv)
        V += d / cnt[:, None]
    return V, N


def main_directions(N, A, join_deg=10.0, min_share=0.003, max_dirs=64, res=24):
    """The directions most of the surface faces (walls, roof sides): take the densest bin of a cube map of
    the normals, average the normals around it, repeat. Returns (unit vectors, label per face or -1)."""
    M = len(N)
    rows = np.arange(M)
    label = np.full(M, -1, np.int32)
    ax = np.argmax(np.abs(N), axis=1)
    den = np.abs(N[rows, ax])
    den[den == 0] = 1
    pos = N[rows, ax] > 0
    u = ((N[rows, (ax + 1) % 3] / den + 1) / 2 * res).astype(np.int64).clip(0, res - 1)
    v = ((N[rows, (ax + 2) % 3] / den + 1) / 2 * res).astype(np.int64).clip(0, res - 1)
    bins = ((ax * 2 + pos) * res + u) * res + v
    free = np.ones(M, bool)
    total = A.sum()
    cosj = np.cos(np.radians(join_deg))
    dirs = []
    for _ in range(max_dirs * 4):
        if len(dirs) >= max_dirs or not free.any():
            break
        h = np.bincount(bins[free], A[free], 6 * res * res)
        b = int(h.argmax())
        if h[b] < 0.1 * min_share * total:
            break
        sel = free & (bins == b)
        d = (N[sel] * A[sel, None]).sum(0)
        d /= max(np.linalg.norm(d), 1e-30)
        for _ in range(3):
            mem = free & (N @ d >= cosj)
            if not mem.any():
                break
            d = (N[mem] * A[mem, None]).sum(0)
            d /= max(np.linalg.norm(d), 1e-30)
        mem = free & (N @ d >= cosj)
        if A[mem].sum() < min_share * total:
            free[sel] = False                           # that bin is not a direction; look elsewhere
            continue
        label[mem] = len(dirs)
        dirs.append(d)
        free[mem] = False
    return np.array(dirs).reshape(-1, 3), label


def find_planes(V, T, A, dirs, label, step, reach, merge, min_area):
    """Flat layers of each main direction = peaks of the surface area along that direction. A layer closer
    than `merge` to a bigger one of the same direction does not count (shallow relief on it: glass of flat
    windows, frame fronts). Returns layer id per face (-1 none), direction index and offset per layer."""
    C = V[T].mean(1)
    fplane = np.full(len(T), -1, np.int64)
    P_dir, P_off = [], []
    for k, d in enumerate(dirs):
        idx = np.nonzero(label == k)[0]
        if not len(idx):
            continue
        rho = C[idx] @ d
        Ak = A[idx]
        b = ((rho - rho.min()) / step).astype(np.int64)
        h = np.bincount(b, Ak, b.max() + 3)
        hs = h.copy()
        hs[1:] += h[:-1]
        hs[:-1] += h[1:]
        left, right = np.r_[0, hs[:-1]], np.r_[hs[1:], 0]
        pk = np.nonzero((hs >= left) & (hs > right) & (hs >= min_area))[0]
        if not len(pk):
            continue
        w0, w1 = np.bincount(b, Ak * rho, len(h)), h
        off = np.array([(w0[max(p - 1, 0):p + 2].sum()) / max(w1[max(p - 1, 0):p + 2].sum(), 1e-30) for p in pk])
        kept = []
        for i in np.argsort(-hs[pk]):                    # biggest first; close to a bigger one: not a layer
            if not any(abs(off[j] - off[i]) <= merge for j in kept):
                kept.append(i)
        srt = np.argsort(off)                            # nearest peak of each face
        so = off[srt]
        pos = np.searchsorted(so, rho).clip(1, len(so) - 1) if len(so) > 1 else np.zeros(len(rho), np.int64)
        if len(so) > 1:
            pos = np.where(np.abs(rho - so[pos - 1]) <= np.abs(rho - so[pos]), pos - 1, pos)
        j = srt[pos]
        ok = np.abs(rho - off[j]) <= reach
        ids = np.full(len(pk), -1, np.int64)
        for i in kept:
            ids[i] = len(P_dir)
            P_dir.append(k)
            P_off.append(off[i])
        fplane[idx[ok]] = ids[j[ok]]
    return fplane, np.array(P_dir, np.int64), np.array(P_off, np.float64)


def connected_pieces(nf, a, b):
    """Label per face of the connected piece it is in, given the face pairs (a, b) that belong together."""
    lab = np.arange(nf)
    if not len(a):
        return lab
    while True:
        m = np.minimum(lab[a], lab[b])
        new = lab.copy()
        np.minimum.at(new, a, m)
        np.minimum.at(new, b, m)
        new = new[new]
        new = new[new]
        if np.array_equal(new, lab):
            return lab
        lab = new


def onto_planes(V, T, fplane, Pn, P_dir, P_off, max_move):
    """Vertices of plane faces go onto their plane (two planes: their crossing line, three: the corner;
    of two parallel planes the nearer one counts). Vertices that would move more than max_move stay."""
    nv = len(V)
    has = fplane >= 0
    vi = T[has].ravel().astype(np.int64)
    pi = np.repeat(fplane[has], 3)
    dist = np.abs((V[vi] * Pn[pi]).sum(1) - P_off[pi])
    key = vi * (int(P_dir.max()) + 2) + P_dir[pi]
    order = np.lexsort((dist, key))
    first = np.r_[True, key[order][1:] != key[order][:-1]]
    vi, pi = vi[order][first], pi[order][first]
    n = Pn[pi]
    res = P_off[pi] - (V[vi] * n).sum(1)
    Aq = np.zeros((nv, 3, 3))
    bq = np.zeros((nv, 3))
    for a in range(3):
        bq[:, a] = np.bincount(vi, res * n[:, a], nv)
        for c in range(a, 3):
            s = np.bincount(vi, n[:, a] * n[:, c], nv)
            Aq[:, a, c] = s
            Aq[:, c, a] = s
    on = np.zeros(nv, bool)
    on[vi] = True
    touched = np.nonzero(on)[0]
    out = V.copy()
    for s in range(0, len(touched), 400000):            # in pieces: keeps the memory low on big models
        tt = touched[s:s + 400000]
        w, U = np.linalg.eigh(Aq[tt])
        inv = np.where(w > 0.12 * w[:, -1:], 1.0 / np.maximum(w, 1e-12), 0.0)
        d = np.einsum('nij,nj,nkj,nk->ni', U, inv, U, bq[tt])
        good = np.linalg.norm(d, axis=1) <= max_move
        out[tt[good]] += d[good]
    return out, on


def press_flat(V, T, nb, N, A, dirs, label, cell, relief):
    """Make the big flat parts flat and press shallow relief into them.
    Vertices of flat patches go onto their plane. Everything else forms connected details (a window with
    its frame, a sill, a cornice, a chimney ...). A detail that sits in one plane and stays within
    2 x relief of it is pressed into the plane as a whole (fully up to `relief`, fading out above, so
    nothing is torn) - a shallow window becomes flat wall and stays in the texture and normal map. Any
    other detail (deeper, or between two planes like a ridge or an eave) is left exactly as it is.
    Curved parts (a spire, a round tower) have no flat patches and stay as they are.
    Returns (vertices, text for the log)."""
    nf = len(T)
    fplane, P_dir, P_off = find_planes(V, T, A, dirs, label, step=cell / 4, reach=0.5 * cell,
                                       merge=relief, min_area=40 * cell * cell)
    if not len(P_off):
        return V, "no big flat parts found"
    Pn = dirs[P_dir]
    a = np.repeat(np.arange(nf), 3)
    b = nb.ravel()
    ok = b >= 0
    a, b = a[ok], b[ok]
    same = (fplane[a] >= 0) & (fplane[a] == fplane[b])
    lab = connected_pieces(nf, a[same], b[same])
    del a, b, same
    # a patch counts if it is big enough (a chimney side in line with a wall is not the wall) and really
    # flat and facing the plane's way (a strip of a curved or leaning surface is not: it would become a step)
    area = np.maximum(np.bincount(lab, A, nf), 1e-30)
    nsum = np.stack([np.bincount(lab, A * N[:, k], nf) for k in range(3)], 1)
    nmean = nsum / np.maximum(np.linalg.norm(nsum, axis=1), 1e-30)[:, None]
    bend = np.bincount(lab, A * (1 - (N * nmean[lab]).sum(1)), nf) / area       # ~ angle^2 / 2
    lean = (nmean[lab] * Pn[np.maximum(fplane, 0)]).sum(1)
    good = ((fplane >= 0) & (area[lab] >= 12 * cell * cell) & (bend[lab] <= 1 - math.cos(math.radians(5)))
            & (lean >= math.cos(math.radians(3))))
    fplane[~good] = -1
    if not good.any():
        return V, "no big flat parts found"
    out, on = onto_planes(V, T, fplane, Pn, P_dir, P_off, 2 * cell)
    # details: connected pieces of everything that is not on a plane. A detail that sits in one plane (most
    # of its outline borders that plane) and stays within 2 x relief of it is relief of that plane
    has = fplane >= 0
    free = ~has
    a = np.repeat(np.arange(nf), 3)
    b = nb.ravel()
    ok = b >= 0
    a, b = a[ok], b[ok]
    ff = free[a] & free[b]
    lab = connected_pieces(nf, a[ff], b[ff])
    bd = free[a] & has[b]
    note = f"{len(np.unique(fplane[has]))} flat planes hold {A[has].sum() / A.sum() * 100:.0f} % of the surface"
    if not bd.any():
        return out, note
    NP = len(P_off)
    key = lab[a[bd]] * NP + fplane[b[bd]]
    uk, cnt = np.unique(key, return_counts=True)
    reg, pl = uk // NP, uk % NP
    total = np.bincount(reg, cnt, nf)
    order = np.lexsort((cnt, reg))                      # per detail the plane with most of its outline (last)
    last = np.r_[reg[order][1:] != reg[order][:-1], True]
    r_top, p_top, c_top = reg[order][last], pl[order][last], cnt[order][last]
    plane_of = np.full(nf, -1, np.int64)
    sits = c_top >= 0.6 * total[r_top]
    plane_of[r_top[sits]] = p_top[sits]
    fr = np.nonzero(free & (plane_of[lab] >= 0))[0]
    p = plane_of[lab[fr]]
    d = np.abs((V[T[fr]] * Pn[p][:, None, :]).sum(2) - P_off[p][:, None]).max(1)
    dmax = np.zeros(nf)
    np.maximum.at(dmax, lab[fr], d)
    shallow = (plane_of >= 0) & (dmax <= 2 * relief)
    fr = fr[shallow[lab[fr]]]
    n_all, n_flat = len(np.unique(lab[free])), len(np.unique(lab[fr]))
    vi = T[fr].ravel()
    pv = np.repeat(plane_of[lab[fr]], 3)
    m = ~on[vi]
    vi, pv = vi[m], pv[m]
    d = (V[vi] * Pn[pv]).sum(1) - P_off[pv]
    x = np.clip((np.abs(d) - relief) / relief, 0.0, 1.0)
    keep = np.maximum(0.03, x * x * (3 - 2 * x))        # 0.03: a trace of the relief stays, so nothing folds
    out[vi] = V[vi] - (d * (1 - keep))[:, None] * Pn[pv]
    return out, (f"{note}; {n_flat:,} of {n_all:,} small details pressed flat "
                 f"({A[fr].sum() / A.sum() * 100:.1f} % of the surface)")


def wall_yaw(dirs, label, A):
    """Turn about the up axis (Z) that lines the biggest wall direction up with the remesh grid."""
    best, ang = 0.0, 0.0
    for k, d in enumerate(dirs):
        area = float(A[label == k].sum())
        if abs(d[2]) < 0.2 and area > best:
            best, ang = area, math.atan2(d[1], d[0])
    return ang % (math.pi / 2)


def vox_press_lowpoly(low, high, size, cells, args):
    """The repaired mesh `low` -> Voxel remesh at one grid cell (low-pass: tile relief and bumps averaged away)
    -> doors / garage doors / windows the repair lost rebuilt as solid panels (--openings) -> walls made flat,
    shallow relief pressed in -> Remesh Sharp on the grid -> tidy -> Planar -> tidy. The pipeline that won the
    2026-11-17 comparison (remesh_compare.py, which holds the code; it must be in the same folder)."""
    from types import SimpleNamespace
    sys.modules.setdefault("blender_lowpoly", sys.modules[__name__])   # remesh_compare uses THIS module as bl
    here = os.path.dirname(os.path.abspath(__file__))     # blender -P does not put the script's folder on sys.path
    if here not in sys.path:
        sys.path.insert(0, here)
    import remesh_compare as rc
    cell = size / cells
    fargs = SimpleNamespace(relief=args.relief, planar=args.planar, tidy=args.tidy,
                            min_faces=args.min_faces, max_faces=args.max_faces)
    t = time.time()
    rc.voxel(low, args.vox * cell)
    log(f"voxel remesh at {args.vox:g} cell: {len(low.data.polygons):,} faces ({time.time() - t:.0f}s)")
    protect = None
    if args.openings != "off":
        Vh, Th = mesh_arrays(high)
        protect, _ = rc.close_openings(low, Vh, Th, size, cell, args)
        del Vh, Th
    return rc.press_grid(low, size, cells, args, fargs, protect=protect)


def flat_lowpoly(low, size, cells, args):
    """The repaired mesh `low` (closed, triangles) -> flat walls, coarse grid, flat areas merged."""
    cell = size / cells
    me = low.data
    V, T = mesh_arrays(low)
    t = time.time()
    nb = face_adjacency(T, len(V))
    Vf, N = flatten_ripple(V, T, nb)
    A = tri_normals(Vf, T)[1]
    dirs, label = main_directions(N, A)
    yaw = wall_yaw(dirs, label, A) if len(dirs) else 0.0
    if args.relief > 0 and len(dirs):
        Vf, note = press_flat(Vf, T, nb, N, A, dirs, label, cell, args.relief * cell)
        log(f"flat parts: {note} ({time.time() - t:.0f}s; --relief 0: keep all relief)")
    del nb, N, A, label
    me.vertices.foreach_set("co", Vf.astype(np.float32).ravel())
    me.update()
    R = Matrix.Rotation(-yaw, 4, 'Z')
    me.transform(R)
    depth = max(4, math.ceil(math.log2(cells / 0.99)))
    mod = low.modifiers.new("grid", 'REMESH')
    mod.mode = 'SHARP'
    mod.octree_depth = depth
    mod.scale = cells / 2 ** depth
    mod.sharpness = 1.0
    mod.use_remove_disconnected = True
    mod.threshold = 0.01
    try:
        mod.use_smooth_shade = False
    except AttributeError:
        pass
    apply_modifiers(low)
    n_grid = len(low.data.polygons)
    bm = bmesh.new()
    bm.from_mesh(low.data)
    if args.planar > 0:
        bmesh.ops.dissolve_limit(bm, angle_limit=math.radians(args.planar), use_dissolve_boundaries=False,
                                 verts=bm.verts, edges=bm.edges, delimit={'NORMAL', 'MATERIAL'})
    bmesh.ops.triangulate(bm, faces=bm.faces, quad_method='BEAUTY', ngon_method='BEAUTY')
    bmesh.ops.dissolve_degenerate(bm, edges=bm.edges, dist=0.02 * cell)       # needle triangles
    bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 3])
    bm.to_mesh(low.data)
    bm.free()
    low.data.transform(R.inverted())
    low.data.update()
    log(f"remesh on a {cells:.0f}-cell grid (cell {cell / size * 100:.2f} % of size, turned {math.degrees(yaw):.0f} deg "
        f"to the walls): {n_grid:,} quads -> flat areas merged ({args.planar:g} deg): {len(low.data.polygons):,} tris")
    return cell


def tidy(low, cell, args):
    """Last pass: remove what does not change the shape (jagged outlines, slivers) - a collapse that may
    move the surface by only a fraction of a grid cell, so flat walls stay flat."""
    if args.tidy <= 0:
        return
    before = len(low.data.polygons)
    meter = ErrorMeter(low)
    ratio, _, mod = collapse_search(low, meter, args.tidy * cell, args)
    if ratio < 1.0:
        mod.ratio = ratio
        apply_modifiers(low)
    else:
        low.modifiers.clear()
    log(f"tidied (within {args.tidy:g} of a cell): {before:,} -> {len(low.data.polygons):,} tris")


# ============================================================================ baking

def biggest_texture(obj):
    s = 0
    for slot in obj.material_slots:
        m = slot.material
        if m and m.use_nodes:
            for n in m.node_tree.nodes:
                if n.type == 'TEX_IMAGE' and n.image:
                    s = max(s, *n.image.size)
    return s


def principled_of(nt):
    for n in nt.nodes:
        if n.type == 'BSDF_PRINCIPLED':
            return n
    return None


def output_of(nt):
    outs = [n for n in nt.nodes if n.type == 'OUTPUT_MATERIAL']
    for n in outs:
        if n.is_active_output:
            return n
    return outs[0] if outs else None


def color_as_emission(obj):
    """Show each material's base color as pure emission: the color bake then ignores light and metal."""
    saved = []
    for slot in obj.material_slots:
        m = slot.material
        if not m or not m.use_nodes:
            continue
        nt = m.node_tree
        out = output_of(nt)
        if out is None:
            continue
        surf = out.inputs["Surface"]
        old = surf.links[0].from_socket if surf.links else None
        em = nt.nodes.new("ShaderNodeEmission")
        em.inputs["Strength"].default_value = 1.0
        bsdf = principled_of(nt)
        if bsdf is not None:
            bc = bsdf.inputs["Base Color"]
            if bc.links:
                nt.links.new(bc.links[0].from_socket, em.inputs["Color"])
            else:
                em.inputs["Color"].default_value = bc.default_value
        elif old is not None and old.node.type == 'EMISSION':      # unlit glTF material
            src = old.node.inputs["Color"]
            if src.links:
                nt.links.new(src.links[0].from_socket, em.inputs["Color"])
            else:
                em.inputs["Color"].default_value = src.default_value
        nt.links.new(em.outputs["Emission"], surf)
        saved.append((nt, out, old, em))
    return saved


def restore(saved):
    for nt, out, old, em in saved:
        nt.nodes.remove(em)
        if old is not None:
            nt.links.new(old, out.inputs["Surface"])


def bake_one(kind, high, low, node, extrusion, margin):
    select_only([high, low], active=low)
    low.active_material.node_tree.nodes.active = node
    kw = dict(use_selected_to_active=True, cage_extrusion=extrusion, max_ray_distance=0.0,
              margin=margin, use_clear=True, target='IMAGE_TEXTURES')
    if kind == "color":
        kw["type"] = 'EMIT'
    elif kind == "normal":
        kw.update(type='NORMAL', normal_space='TANGENT')
    else:
        kw["type"] = 'ROUGHNESS'
    try:
        bpy.ops.object.bake(margin_type='ADJACENT_FACES', **kw)
    except TypeError:
        bpy.ops.object.bake(**kw)
    if kind == "normal":
        n = fix_inward_normals(node.image)
        if n > 0.001:
            log(f"  {n * 100:.1f} % of the normal map pointed inward (inward triangles left): turned around")
    node.image.pack()


def fix_inward_normals(img):
    """Normal-map pixels pointing into the surface come from inward triangles of the original:
    the right normal is the opposite one."""
    px = np.empty(len(img.pixels), np.float32)
    img.pixels.foreach_get(px)
    px = px.reshape(-1, 4)
    n = px[:, :3] * 2 - 1
    bad = n[:, 2] < 0
    if bad.any():
        px[bad, :3] = (-n[bad] + 1) / 2
        img.pixels.foreach_set(px.ravel())
        img.update()
    return float(bad.mean())


def tri_uvs(obj):
    """Per loop-triangle: vertex indices (n x 3), UVs (n x 3 x 2), material index (n)."""
    me = obj.data
    me.calc_loop_triangles()
    n = len(me.loop_triangles)
    T = np.empty(n * 3, np.int32)
    me.loop_triangles.foreach_get("vertices", T)
    L = np.empty(n * 3, np.int32)
    me.loop_triangles.foreach_get("loops", L)
    M = np.empty(n, np.int32)
    me.loop_triangles.foreach_get("material_index", M)
    uv = np.zeros((len(me.loops), 2), np.float32)
    if me.uv_layers.active:
        flat = np.empty(len(me.loops) * 2, np.float32)
        me.uv_layers.active.data.foreach_get("uv", flat)
        uv = flat.reshape(-1, 2)
    return T.reshape(-1, 3), uv[L.reshape(-1, 3)], M


def barycentric(P, A, B, C):
    v0, v1, v2 = B - A, C - A, P - A
    d00, d01, d11 = (v0 * v0).sum(-1), (v0 * v1).sum(-1), (v1 * v1).sum(-1)
    d20, d21 = (v2 * v0).sum(-1), (v2 * v1).sum(-1)
    den = d00 * d11 - d01 * d01
    den = np.where(np.abs(den) < 1e-20, 1e-20, den)
    b1 = (d11 * d20 - d01 * d21) / den
    b2 = (d00 * d21 - d01 * d20) / den
    W = np.stack([1 - b1 - b2, b1, b2], -1).clip(0, 1)
    return W / np.maximum(W.sum(-1, keepdims=True), 1e-12)


class SurfaceColour:
    """The original's base colour at any point in space: nearest surface point -> its UV -> its image."""

    def __init__(self, high):
        me = high.data
        V = np.empty(len(me.vertices) * 3, np.float32)
        me.vertices.foreach_get("co", V)
        self.V = V.reshape(-1, 3).astype(np.float64)
        self.T, self.UV, self.M = tri_uvs(high)
        self.tree = bvh(self.V, self.T)
        self.images = {}
        for slot_i, slot in enumerate(high.material_slots):
            m = slot.material
            bsdf = principled_of(m.node_tree) if m and m.use_nodes else None
            if bsdf is None or not bsdf.inputs["Base Color"].links:
                continue
            node = bsdf.inputs["Base Color"].links[0].from_node
            if node.type == 'TEX_IMAGE' and node.image and node.image.size[0] > 0:
                w, h = node.image.size
                px = np.empty(w * h * 4, np.float32)
                node.image.pixels.foreach_get(px)
                self.images[slot_i] = (px.reshape(h, w, 4)[..., :3] * 255 + 0.5).astype(np.uint8)
                del px

    def distances(self, P):
        return distances(self.tree, P)

    def colour(self, P):
        """RGB of the nearest original surface point for each point (nan where unknown)."""
        idx = np.zeros(len(P), np.int64)
        loc = np.zeros((len(P), 3))
        near = self.tree.find_nearest
        for i, p in enumerate(P.tolist()):
            hit = near(p)
            if hit[0] is not None:
                idx[i], loc[i] = hit[2], hit[0]
        tv = self.V[self.T[idx]]
        W = barycentric(loc, tv[:, 0], tv[:, 1], tv[:, 2])
        uv = (W[:, :, None] * self.UV[idx]).sum(1) % 1.0
        out = np.full((len(P), 3), np.nan, np.float32)
        for slot_i, img in self.images.items():
            sel = self.M[idx] == slot_i
            if sel.any():
                h, w = img.shape[:2]
                x = np.clip((uv[sel, 0] * w).astype(int), 0, w - 1)
                y = np.clip((uv[sel, 1] * h).astype(int), 0, h - 1)
                out[sel] = img[y, x] / 255.0
        return out


def texels(tri_uv, size):
    """Pixels (x, y) of a size x size image covered by one UV triangle, with barycentric weights."""
    t = tri_uv.astype(np.float64) * size - 0.5
    lo = np.floor(t.min(0) - 1).astype(int).clip(0, size - 1)
    hi = np.ceil(t.max(0) + 1).astype(int).clip(0, size - 1)
    xs, ys = np.meshgrid(np.arange(lo[0], hi[0] + 1), np.arange(lo[1], hi[1] + 1))
    P = np.stack([xs.ravel(), ys.ravel()], 1).astype(np.float64)
    v0, v1, v2 = t[1] - t[0], t[2] - t[0], P - t[0]
    den = v0[0] * v1[1] - v1[0] * v0[1]
    if abs(den) < 1e-9:
        return xs.ravel()[:0], ys.ravel()[:0], np.zeros((0, 3))
    b1 = (v2[:, 0] * v1[1] - v1[0] * v2[:, 1]) / den
    b2 = (v0[0] * v2[:, 1] - v2[:, 0] * v0[1]) / den
    W = np.stack([1 - b1 - b2, b1, b2], 1)
    pad = 2.5 / max(1.0, np.abs(t[1:] - t[0]).max())        # ~2 px past the edges: covers the bake's margin too
    inside = (W >= -pad).all(1)
    return xs.ravel()[inside], ys.ravel()[inside], W[inside].clip(0, 1)


def surface_gaps(low, source, tex, near_limit, extrusion, deep_limit, window_size, far_limit=np.inf):
    """Texels of the low poly that cover a real gap of the original (a hole, a crack, the open bottom,
    a flap the repair removed): pixel coords and 3D points. A texel counts when the original surface is
    more than near_limit away AND the bake ray (from extrusion outside, straight in) finds no original
    surface within deep_limit behind it. Window and door recesses are not gaps: the ray meets the glass
    or the door a little behind the wall, so those keep the baked texture."""
    me = low.data
    V = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("co", V)
    V = V.reshape(-1, 3).astype(np.float64)
    T, UV, _ = tri_uvs(low)
    corners = V[T]
    fn = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    fn /= np.maximum(np.linalg.norm(fn, axis=1), 1e-20)[:, None]
    probes = np.concatenate([corners, corners.mean(1, keepdims=True),
                             (corners + np.roll(corners, 1, 1)) / 2], 1)          # n x 7 x 3
    d = source.distances(probes.reshape(-1, 3)).reshape(len(T), 7)
    wall = flat_walls(corners, fn, window_size)
    xs, ys, pts, nrm, wl = [], [], [], [], []
    for i in np.nonzero(d.max(1) > near_limit)[0]:
        x, y, W = texels(UV[i], tex)
        if len(x):
            xs.append(x)
            ys.append(y)
            pts.append(W @ corners[i])
            nrm.append(np.repeat(fn[i][None], len(x), 0))
            wl.append(np.full(len(x), wall[i]))
    if not xs:
        return None
    x, y, P, N = np.concatenate(xs), np.concatenate(ys), np.concatenate(pts), np.concatenate(nrm)
    wl = np.concatenate(wl)
    dist = source.distances(P)
    # a gap is a crack / seam / open edge: the original's surface is right beside it. Texels further than
    # far_limit from any original surface lie inside a real opening (a window pressed flat or closed, with
    # no glass in the original): "nearest surface" there is the white reveal, the bake (dark inside) is right
    far = (dist > near_limit) & (dist <= far_limit)
    x, y, P, N, wl = x[far], y[far], P[far], N[far], wl[far]
    cast = source.tree.ray_cast
    deep = np.ones(len(P), bool)
    for i, (p, n) in enumerate(zip(P.tolist(), N.tolist())):
        o = (p[0] + n[0] * extrusion, p[1] + n[1] * extrusion, p[2] + n[2] * extrusion)
        hit = cast(o, (-n[0], -n[1], -n[2]), extrusion + deep_limit)
        deep[i] = hit[0] is None
    if not deep.any():
        return None
    x, y, P, N, wl = x[deep], y[deep], P[deep], N[deep], wl[deep]
    return x, y, P, N, wl


def flat_walls(corners, fn, radius):
    """Triangles lying in a flat, upright wall (3/4 of the surface within `radius` faces the same way).
    A gap there is a window or door opening of the generated model: it keeps the dark look of the
    original instead of being painted over like a crack in a roof or a junction."""
    from mathutils.kdtree import KDTree
    cen = corners.mean(1)
    area = 0.5 * np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1)
    kd = KDTree(len(cen))
    for i, c in enumerate(cen.tolist()):
        kd.insert(c, i)
    kd.balance()
    wall = np.zeros(len(cen), bool)
    for i, c in enumerate(cen.tolist()):
        if abs(fn[i, 2]) > 0.35:                      # roofs, floors, sloped parts: not a wall
            continue
        idx = np.array([j for _, j, _ in kd.find_range(c, radius)])
        m = (fn[idx] * area[idx, None]).sum(0)
        m /= max(np.linalg.norm(m), 1e-20)
        agree = fn[idx] @ m >= 0.95                   # small window reveals may face elsewhere
        wall[i] = bool(fn[i] @ m >= 0.95 and area[idx][agree].sum() >= 0.75 * area[idx].sum())
    return wall


def paint_gaps(img, kind, gaps, source):
    """Colour: what the original looks like right next to the gap (nearest surface point), not what
    the bake saw through it - except in openings of flat walls (windows, doors): those keep what is seen
    through them, like the original. Normal map: flat."""
    x, y, P, N, wall = gaps
    W = img.size[0]
    px = np.empty(len(img.pixels), np.float32)
    img.pixels.foreach_get(px)
    px = px.reshape(W, W, 4)
    if kind == "color":
        paint = ~wall
        c = source.colour(P[paint])
        ok = ~np.isnan(c).any(1)
        px[y[paint][ok], x[paint][ok], :3] = c[ok]
    elif kind == "normal":
        px[y, x, :3] = (0.5, 0.5, 1.0)
    else:
        return False
    img.pixels.foreach_set(px.ravel())
    img.update()
    return True


def texel_table(low, tex):
    """Every texel the low poly's UVs cover (plus ~2 px around each triangle): x, y, 3D point, face normal,
    triangle index (float32 points; texels on a shared edge appear once per triangle)."""
    me = low.data
    V = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("co", V)
    V = V.reshape(-1, 3).astype(np.float64)
    T, UV, _ = tri_uvs(low)
    corners = V[T]
    fn = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    fn /= np.maximum(np.linalg.norm(fn, axis=1), 1e-20)[:, None]
    xs, ys, ps, ti = [], [], [], []
    for i in range(len(T)):
        x, y, W = texels(UV[i], tex)
        if len(x):
            xs.append(x)
            ys.append(y)
            ps.append((W @ corners[i]).astype(np.float32))
            ti.append(np.full(len(x), i, np.int32))
    tri = np.concatenate(ti)
    return dict(x=np.concatenate(xs).astype(np.int32), y=np.concatenate(ys).astype(np.int32),
                P=np.concatenate(ps), tri=tri, fn=fn.astype(np.float32), corners=corners)


def bad_texels(table, source, size, extrusion, deep_limit, far_limit, window_size, tex):
    """Texels the bake could not get right, judged with the bake's own ray (from `extrusion` in front of the
    low poly straight in, against the original):
      - the ray meets the original edge-on (less than ~15 deg): the colour is a smear of a side surface
      - no original surface within deep_limit, but the original is right beside the texel (a crack, seam or
        open edge of the generated model): the bake sees through it
    Kept as baked: misses inside real openings (far from any original surface) and in flat walls - that is
    the dark look through a window. Checked on every n-th texel (n = tex / 1024), spread to its block.
    Returns a bool per table row."""
    step = max(1, tex // 1024)
    x, y, P, tri, fn = table["x"], table["y"], table["P"], table["tri"], table["fn"]
    smp = np.nonzero((x % step == 0) & (y % step == 0))[0]
    wall = flat_walls(table["corners"], fn.astype(np.float64), window_size)
    cast = source.tree.ray_cast
    bad_s = np.zeros(len(smp), bool)
    miss = np.zeros(len(smp), bool)
    for k, i in enumerate(smp.tolist()):
        n = fn[tri[i]]
        p = P[i]
        o = (float(p[0] + n[0] * extrusion), float(p[1] + n[1] * extrusion), float(p[2] + n[2] * extrusion))
        hit = cast(o, (-float(n[0]), -float(n[1]), -float(n[2])), extrusion + deep_limit)
        if hit[0] is None:
            miss[k] = True
        elif abs(hit[1].dot(n.tolist())) < 0.25:
            bad_s[k] = True
    mi = np.nonzero(miss)[0]
    if len(mi):
        d = source.distances(P[smp[mi]].astype(np.float64))
        bad_s[mi] = (d <= far_limit) & ~wall[tri[smp[mi]]]
    blocks = np.zeros((tex // step + 1, tex // step + 1), bool)
    blocks[y[smp[bad_s]] // step, x[smp[bad_s]] // step] = True
    return blocks[y // step, x // step]


def fill_from_neighbours(px, table, bad, size, k=12):
    """Bad texels get the colour of the good texels around them ON THE LOW POLY'S SURFACE (3D neighbours on
    faces turned the same way, inverse-distance weighted) - not of the original's nearest surface (that was
    the white window reveal). Returns how many texels were filled."""
    from mathutils.kdtree import KDTree
    good = np.nonzero(~bad)[0]
    if not len(good) or not bad.any():
        return 0
    good = good[::max(1, len(good) // 1500000)]
    kd = KDTree(len(good))
    P, x, y, tri, fn = table["P"], table["x"], table["y"], table["tri"], table["fn"]
    for j, i in enumerate(good.tolist()):
        kd.insert(P[i].tolist(), j)
    kd.balance()
    radius = 0.05 * size
    gcol = px[y[good], x[good], :3]
    gn = fn[tri[good]]
    filled = 0
    for i in np.nonzero(bad)[0].tolist():
        n = fn[tri[i]]
        hits = kd.find_n(P[i].tolist(), k)
        w = c = 0.0
        for _, j, d in hits:
            if d > radius or float(gn[j] @ n) < 0.7:
                continue
            wt = 1.0 / (d + 1e-4 * size)
            w += wt
            c = c + wt * gcol[j]
        if w > 0:
            px[y[i], x[i], :3] = c / w
            filled += 1
    return filled


def fill_background(px, table):
    """Fill the texture between the UV islands with the colours of the nearest islands (push-pull): smaller
    mip levels (what Unreal shows at a distance) then do not pull black into the edges of every face."""
    H, W = px.shape[:2]
    m = np.zeros((H, W), bool)
    m[table["y"], table["x"]] = True
    m &= px[..., :3].sum(2) > 0                          # never baked = nothing to spread from
    img = px[..., :3]
    cols, ws = [img * m[..., None]], [m.astype(np.float32)]
    while min(cols[-1].shape[:2]) > 1:
        c, w = cols[-1], ws[-1]
        h2, w2 = c.shape[0] // 2, c.shape[1] // 2
        cols.append(c[:h2 * 2, :w2 * 2].reshape(h2, 2, w2, 2, 3).sum((1, 3)))
        ws.append(w[:h2 * 2, :w2 * 2].reshape(h2, 2, w2, 2).sum((1, 3)))
    filled = cols[-1] / np.maximum(ws[-1], 1e-8)[..., None]
    for lv in range(len(cols) - 2, -1, -1):
        up = np.repeat(np.repeat(filled, 2, 0), 2, 1)
        up = np.pad(up, ((0, cols[lv].shape[0] - up.shape[0]), (0, cols[lv].shape[1] - up.shape[1]), (0, 0)), mode="edge")
        avg = cols[lv] / np.maximum(ws[lv], 1e-8)[..., None]
        filled = np.where((ws[lv] > 0)[..., None], avg, up)
    px[..., :3] = np.where(m[..., None], img, filled)
    px[..., 3] = 1.0


def repair_texture(img, kind, table, bad, size):
    W = img.size[0]
    px = np.empty(len(img.pixels), np.float32)
    img.pixels.foreach_get(px)
    px = px.reshape(W, W, 4)
    n = 0
    if kind == "normal":
        px[table["y"][bad], table["x"][bad], :3] = (0.5, 0.5, 1.0)
    else:
        n = fill_from_neighbours(px, table, bad, size)
    fill_background(px, table)
    img.pixels.foreach_set(px.ravel())
    img.update()
    return n


def bake_all(high, low, name, args, size, extrusion, tol):
    tex = args.tex or min(8192, max(2048, biggest_texture(high)))
    margin = max(4, tex // 256)
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    mat.use_backface_culling = args.single_sided
    nt = mat.node_tree
    bsdf = principled_of(nt)
    bsdf.inputs["Metallic"].default_value = 0.0
    bsdf.inputs["Roughness"].default_value = 0.8
    t = time.time()
    source = SurfaceColour(high)
    table = texel_table(low, tex)
    bad = bad_texels(table, source, size, extrusion, max(4 * tol, 0.015 * size), max(extrusion, 2 * tol),
                     max(3 * tol, 0.015 * size), tex)
    log(f"  texels the bake cannot get right (edge-on hits, cracks of the original): {bad.mean() * 100:.1f} % "
        f"of the used texels - they get the colour of the faces around them ({time.time() - t:.0f}s)")
    low.data.polygons.foreach_set("material_index", np.zeros(len(low.data.polygons), np.int32))
    low.data.materials.clear()
    low.data.materials.append(mat)
    nodes = {}
    for i, kind in enumerate(args.maps):
        img = bpy.data.images.new(f"{name}_{kind}", tex, tex, alpha=False)
        if kind != "color":
            img.colorspace_settings.name = 'Non-Color'
        node = nt.nodes.new("ShaderNodeTexImage")
        node.image = img
        node.location = (-700, 300 - 320 * i)
        nodes[kind] = node
    log(f"bake {', '.join(args.maps)} at {tex} px, extrusion {extrusion:.4g} ({extrusion / size * 100:.2f} % of size)")
    for kind in args.maps:
        t = time.time()
        saved = color_as_emission(high) if kind == "color" else []
        try:
            bake_one(kind, high, low, nodes[kind], extrusion, margin)
        finally:
            restore(saved)
        n = repair_texture(nodes[kind].image, kind, table, bad, size)
        nodes[kind].image.pack()
        log(f"  {kind}: {time.time() - t:.0f}s" + (f" ({n:,} texels filled from their neighbours)" if n else ""))
    del source, table, bad
    links = nt.links
    if "color" in nodes:
        links.new(nodes["color"].outputs["Color"], bsdf.inputs["Base Color"])
    if "normal" in nodes:
        nm = nt.nodes.new("ShaderNodeNormalMap")
        nm.location = (-300, -350)
        links.new(nodes["normal"].outputs["Color"], nm.inputs["Color"])
        links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])
    if "roughness" in nodes:
        links.new(nodes["roughness"].outputs["Color"], bsdf.inputs["Roughness"])


def one_sided_emission(obj):
    """Each material shows its base colour as flat emission, and back faces are see-through - what Unreal shows
    with one-sided materials, without light. Returns what restore() needs."""
    saved = color_as_emission(obj)
    for nt, out, old, em in saved:
        geo = nt.nodes.new("ShaderNodeNewGeometry")
        clear = nt.nodes.new("ShaderNodeBsdfTransparent")
        mix = nt.nodes.new("ShaderNodeMixShader")
        nt.links.new(geo.outputs["Backfacing"], mix.inputs[0])
        nt.links.new(em.outputs["Emission"], mix.inputs[1])
        nt.links.new(clear.outputs[0], mix.inputs[2])
        nt.links.new(mix.outputs[0], out.inputs["Surface"])
        em["_extra"] = [geo.name, clear.name, mix.name]
    return saved


def look_check(high, low, size, n_views=8, res=160, elev=25.0):
    """How alike the low poly LOOKS to the original from outside: both rendered from n_views directions around
    the building (elev degrees up), one-sided like Unreal, flat colour without light, then compared pixel by
    pixel. holes = share of the original's pixels where one sees through the low poly (gaps, wrong-way faces);
    outline = 1 - overlap of the two silhouettes; colour = mean colour difference where both are seen (0-1).
    score = holes + outline + colour (lower is better). Returns a dict."""
    import tempfile
    sc = bpy.context.scene
    keep = dict(engine=sc.render.engine, x=sc.render.resolution_x, y=sc.render.resolution_y,
                pct=sc.render.resolution_percentage, film=sc.render.film_transparent, cam=sc.camera,
                path=sc.render.filepath, fmt=sc.render.image_settings.file_format,
                mode=sc.render.image_settings.color_mode, view=sc.view_settings.view_transform)
    samples = sc.cycles.samples
    sc.render.engine = 'CYCLES'
    sc.cycles.samples = 4
    sc.cycles.use_denoising = False
    sc.render.resolution_x = sc.render.resolution_y = res
    sc.render.resolution_percentage = 100
    sc.render.film_transparent = True
    sc.render.image_settings.file_format = 'PNG'
    sc.render.image_settings.color_mode = 'RGBA'
    sc.view_settings.view_transform = 'Standard'
    V, _ = mesh_arrays(high)
    lo, hi = V.min(0), V.max(0)
    c = Vector(((lo + hi) / 2).tolist())
    r = float(np.linalg.norm(hi - lo)) / 2
    cam_data = bpy.data.cameras.new("_look_cam")
    cam_data.angle = math.radians(35)
    cam = bpy.data.objects.new("_look_cam", cam_data)
    sc.collection.objects.link(cam)
    sc.camera = cam
    dist = r / math.sin(math.radians(35) / 2) * 1.05
    saved = color_as_emission(high) + one_sided_emission(low)    # the original as meant (two-sided)
    others = [o for o in sc.objects if o.type == 'MESH' and o not in (high, low)]
    hidden_before = {o.name: o.hide_render for o in sc.objects}
    for o in others:
        o.hide_render = True
    tmp = tempfile.mkdtemp(prefix="look_")
    shots = {}
    try:
        for k in range(n_views):
            az = math.radians(360.0 * k / n_views + 22.5)
            e = math.radians(elev)
            cam.location = c + Vector((math.sin(az) * math.cos(e), math.cos(az) * math.cos(e), math.sin(e))) * dist
            cam.rotation_euler = (c - cam.location).to_track_quat('-Z', 'Y').to_euler()
            for tag, obj in (("high", high), ("low", low)):
                high.hide_render = obj is not high
                low.hide_render = obj is not low
                sc.render.filepath = os.path.join(tmp, f"{tag}_{k}.png")
                bpy.ops.render.render(write_still=True)
                img = bpy.data.images.load(sc.render.filepath)
                px = np.empty(res * res * 4, np.float32)
                img.pixels.foreach_get(px)
                bpy.data.images.remove(img)
                shots[(tag, k)] = px.reshape(res, res, 4)
    finally:
        for nt, out, old, em in saved:
            for nm in em.get("_extra", []):
                if nm in nt.nodes:
                    nt.nodes.remove(nt.nodes[nm])
        restore(saved)
        for o in sc.objects:
            if o.name in hidden_before:
                o.hide_render = hidden_before[o.name]
        bpy.data.objects.remove(cam)
        bpy.data.cameras.remove(cam_data)
        sc.render.engine, sc.render.resolution_x, sc.render.resolution_y = keep["engine"], keep["x"], keep["y"]
        sc.render.resolution_percentage, sc.render.film_transparent = keep["pct"], keep["film"]
        sc.camera, sc.render.filepath = keep["cam"], keep["path"]
        sc.render.image_settings.file_format = keep["fmt"]
        sc.render.image_settings.color_mode = keep["mode"]
        sc.view_settings.view_transform = keep["view"]
        sc.cycles.samples = samples
        import shutil
        shutil.rmtree(tmp, ignore_errors=True)
    holes, outline, colour = [], [], []
    for k in range(n_views):
        a, b = shots[("high", k)], shots[("low", k)]
        A, B = a[..., 3] > 0.5, b[..., 3] > 0.5
        both = A & B
        holes.append(float((A & ~B).sum() / max(A.sum(), 1)))
        outline.append(float(1 - both.sum() / max((A | B).sum(), 1)))
        colour.append(float(np.abs(a[..., :3] - b[..., :3])[both].mean()) if both.any() else 1.0)
    res_ = dict(holes=round(float(np.mean(holes)), 4), outline=round(float(np.mean(outline)), 4),
                colour=round(float(np.mean(colour)), 4))
    res_["score"] = round(res_["holes"] + res_["outline"] + res_["colour"], 4)
    return res_


def export_glb(obj, path):
    select_only([obj])
    os.makedirs(os.path.dirname(path), exist_ok=True)
    bpy.ops.export_scene.gltf(filepath=path, export_format='GLB', use_selection=True)


# ============================================================================ main

def process(path, args):
    name = os.path.splitext(os.path.basename(path))[0]
    out_dir = os.path.abspath(args.out) if args.out else os.path.join(os.path.dirname(path), "lowpoly_blender")
    out = os.path.join(out_dir, name + ".glb")
    if os.path.exists(out) and not args.overwrite:
        log(f"{name}: already done ({out}), skipped (--overwrite to redo)")
        return None
    t0 = time.time()
    reset_scene()
    device = setup_cycles(args)
    high = import_glb(path, name + "_high")
    V, T = mesh_arrays(high)
    size = float(np.ptp(V, 0).max())
    metres = size > 1.5
    tol = args.error_cm / 100 if args.error_cm else args.error * size
    unit = (lambda d: f"{d * 100:.1f} cm") if metres else (lambda d: f"{d / size * 100:.2f} % of size")
    log(f"{name}: {len(T):,} tris, size {size:.3g}{' m' if metres else ''}, allowed error {unit(tol)}, bake on {device}")

    if args.method == "auto" and not args.low:
        args = argparse.Namespace(**vars(args))       # this building only
        op = openness(high, size)
        open_max, why = args.open_max, ""
        if metres and args.fine_cell_cm > 0:          # big building: vox_press's grid is coarse -> it melts more
            want = size / (args.detail_cm / 100) if args.detail_cm else args.detail
            grid_cell = size / min(600.0, max(40.0, want))
            f = grid_cell / (args.fine_cell_cm / 100)
            if f > 1:
                open_max = args.open_max * f
                why = (f" = {args.open_max:g} x {f:.1f}, because vox_press's grid cell would be {unit(grid_cell)}"
                       f" here, over {args.fine_cell_cm:g} cm")
        args.method = "merge" if op <= open_max else "vox_press"
        args.no_repair = args.method == "merge"
        log(f"generated surface: {op:.1f} open edge (length x size / area after welding; merge up to "
            f"{open_max:.0f}{why}) -> {args.method}" + ("" if args.method == "merge" else
            " - NOTE: the generator left this surface badly open; making it again (other seed) may be better"))
    if args.planar is None:
        args.planar = 8.0 if args.method in ("flat", "vox_press") else 0.0
    if args.method == "merge" and not args.error_cm and metres:
        tol = max(0.03, args.merge_error * size)      # merge: 3 cm, big buildings a share of their size
        if tol > 0.03:                                # (raised to 3x the ripple below)
            log(f"merge: allowed error {unit(tol)} ({args.merge_error * 100:g} % of the size; 3 cm up to "
                f"{0.03 / args.merge_error:.0f} m)")
    prepare_high(high, size, args.smooth_angle)
    repaired = not args.low and not args.no_repair
    flat = repaired and args.method in ("flat", "vox_press")       # both work on a grid of --detail cells
    cells = 0.0
    if flat:
        want = size / (args.detail_cm / 100) if args.detail_cm else args.detail
        cells = min(600.0, max(40.0, want))
        if cells != want:
            log(f"--detail: {want:.0f} cells asked, using {cells:.0f} (allowed: 40 - 600)")
    if not args.low:
        noise = surface_noise(*mesh_arrays(high))
        if not args.strict and 3 * noise > tol:
            log(f"surface noise (small ripple) {unit(noise)}: allowed error raised to {unit(3 * noise)} "
                f"- below that the low poly would only copy the ripple; the normal map keeps it (--strict: don't)")
            tol = 3 * noise
    if repaired:
        t = time.time()
        depth = args.repair_depth                       # flat: cells about half the grid's are enough
        if flat and not depth:
            depth = int(min(10, max(8, math.ceil(math.log2(2.0 * cells / 0.9)))))
        thick = 0.0
        if flat and args.thicken > 0:                   # survive the grid: thicker than its cell
            thick = args.thicken * size / cells * (args.vox if args.method == "vox_press" else 1.0)
        low, cell, depth = remesh_repair(high, name, size, tol, depth, thick)
        log(f"rebuilt as a closed surface (Remesh Sharp, depth {depth}, cells {unit(cell)}): "
            f"{len(low.data.polygons):,} tris, gaps closed ({time.time() - t:.0f}s; --no-repair: keep original)")
        meter = ErrorMeter(low)                         # reduce relative to the clean shape
    else:
        meter = ErrorMeter(high)
    if args.low:
        low = import_glb(os.path.abspath(args.low), name)
        align_low(low, high, size)
        orient_like(high, low, size)
        smooth_by_angle(high, args.smooth_angle)
        if args.new_uv or not low.data.uv_layers:
            while low.data.uv_layers:
                low.data.uv_layers.remove(low.data.uv_layers[0])
        e = meter.measure(*mesh_arrays(low))
    else:
        if not repaired:
            low = clean_copy(high, name, size)
        if not args.keep_holes and not repaired:
            t = time.time()
            closed, left = fill_holes(low, size)
            if closed or left:
                log(f"holes in the surface (from the generator): {closed:,} closed, {left:,} left open "
                    f"({time.time() - t:.0f}s; --keep-holes: don't close)")
        if not repaired and not args.keep_inside:
            t = time.time()
            n0 = len(low.data.polygons)
            gone, share = drop_hidden(low, size)
            capped = fill_holes(low, size)[0] if gone and not args.keep_holes else 0
            log(f"inside + underside removed (seen from nowhere outside: inner walls, floors, stairs, layers under roofs): "
                f"{gone:,} of {n0:,} triangles, {share * 100:.0f} % of the surface; {capped:,} openings this left "
                f"capped ({time.time() - t:.0f}s; --keep-inside: don't)")
            if gone:
                del meter                               # the error counts only what is seen from outside
                gc.collect()
                meter = ErrorMeter(low)
        if flat and args.method == "vox_press":
            grid = vox_press_lowpoly(low, high, size, cells, args)
            e = meter.measure(*mesh_arrays(low))        # against the rebuilt (not flattened) surface
        elif flat:
            grid = flat_lowpoly(low, size, cells, args)
            tidy(low, grid, args)
            e = meter.measure(*mesh_arrays(low))        # against the rebuilt (not flattened) surface
        else:
            e = None
            if args.method == "merge" and args.reducer != "blender":
                t = time.time()
                e = qem_reduce(low, meter, tol, args)
                if e is not None:
                    log(f"  reduced with MeshLab: {len(low.data.polygons):,} tris ({time.time() - t:.0f}s; "
                        f"--reducer blender: Blender's Decimate)")
            if e is None:
                e = reduce_by_shape(low, meter, tol, args)
        finish_low(low, size)
        if not args.keep_holes:
            fill_holes(low, size)                       # what reducing opened (removed folded bits)
        t = time.time()
        if args.method == "merge" and not args.keep_inside:     # what viewers outside see decides
            flipped = orient_by_render(low)
            log(f"faces turned to the side seen from outside: {flipped * 100:.1f} % turned ({time.time() - t:.0f}s)")
        else:
            flipped, unseen, dropped = orient_by_sight(low, size)
            log(f"faces turned outward: {flipped * 100:.1f} % turned; {dropped:,} triangles of hidden inner "
                f"parts removed ({time.time() - t:.0f}s)")
        smooth_by_angle(low, args.smooth_angle)
        hf = orient_like(high, low, size)
        smooth_by_angle(high, args.smooth_angle)
        log(f"original's faces turned like the low poly: {hf * 100:.1f} %")
    tris = len(mesh_arrays(low)[1])
    log(f"low poly: {tris:,} tris ({tris / len(T) * 100:.1f} %), error 99 %: {unit(e[0])}, "
        f"99.9 %: {unit(e[1])}, mean {unit(e[2])}")

    if not args.low:
        split_sharp_edges(low)
    if not low.data.uv_layers:
        t = time.time()
        tex = args.tex or min(8192, max(2048, biggest_texture(high)))
        used = unwrap(low, tex)
        log(f"new UVs: islands cover {used * 100:.0f} % of the {tex} px texture ({time.time() - t:.0f}s)")
    extrusion = min(max(2.0 * e[1], 0.002 * size), 0.05 * size)
    if args.method == "merge" and not args.low:         # a few lost bits (99.9 %) must not push the bake's
        extrusion = min(extrusion, max(4 * tol, 0.003 * size))   # start metres out (onto other parts)
    if flat:                                            # pressed relief: the bake must start in front of it
        reach = max(args.relief, args.vox if args.method == "vox_press" else 0.0) * size / cells
        extrusion = min(max(1.2 * reach, 0.003 * size), 0.05 * size)
        tol = max(tol, 0.6 * reach)                     # what counts as a gap of the original (not: a pressed window)
    del meter                                           # free its search trees before baking
    gc.collect()
    bake_all(high, low, name, args, size, extrusion, tol)

    export_glb(low, out)
    if not args.no_look_check:
        t = time.time()
        chk = look_check(high, low, size)
        chk.update(method=args.method, tris=tris)
        with open(os.path.join(out_dir, name + "_check.json"), "w") as f:
            json.dump(chk, f, indent=1)
        log(f"look check ({time.time() - t:.0f}s, lower is better): see-through {chk['holes'] * 100:.1f} %, "
            f"outline {chk['outline'] * 100:.1f} %, colour {chk['colour'] * 100:.1f} % -> {chk['score']:.3f}"
            + ("  NOTE: looks off - check this building" if chk["score"] > LOOK_NOTE else ""))
    if args.blend:
        bpy.ops.wm.save_as_mainfile(filepath=os.path.join(out_dir, name + ".blend"), copy=True)
    log(f"saved {out} ({time.time() - t0:.0f}s)")
    return name, len(T), tris, unit(e[0]), time.time() - t0


def process_best(path, args):
    """process(); with --method auto, when the look check flags the result, make it the other way too
    (merge <-> vox_press) and keep the one with the lower look check score. Neither way wins everywhere:
    vox_press melts big buildings (its grid grows with the size), merge copies a badly torn surface."""
    r = process(path, args)
    if not r or args.method != "auto" or args.low or args.no_look_check or args.no_second_try:
        return r
    name = os.path.splitext(os.path.basename(path))[0]
    out_dir = os.path.abspath(args.out) if args.out else os.path.join(os.path.dirname(path), "lowpoly_blender")
    out, cj = os.path.join(out_dir, name + ".glb"), os.path.join(out_dir, name + "_check.json")
    try:
        with open(cj) as fh:
            first = json.load(fh)
    except (OSError, ValueError):
        return r
    if first.get("score", 0) <= LOOK_NOTE:
        return r
    other = "merge" if first.get("method") != "merge" else "vox_press"
    log(f"{name}: the look check flagged the {first.get('method')} low poly ({first['score']:.3f} > {LOOK_NOTE:g}) "
        f"-> making it with {other} too, keeping the better one (--no-second-try: don't)")
    keep_glb, keep_cj = os.path.join(out_dir, name + "__try1.glb"), os.path.join(out_dir, name + "__try1_check.json")
    os.replace(out, keep_glb)
    os.replace(cj, keep_cj)
    a2 = argparse.Namespace(**vars(args))
    a2.method, a2.no_repair, a2.planar, a2.overwrite = other, other == "merge", None, True
    try:
        r2 = process(path, a2)
        with open(cj) as fh:
            second = json.load(fh)
    except Exception as ex:  # noqa: BLE001 - the first result is still good to use
        log(f"{name}: making it with {other} failed ({ex}) - keeping the {first.get('method')} low poly")
        os.replace(keep_glb, out)
        os.replace(keep_cj, cj)
        return r
    if second.get("score", 1) < first["score"]:
        best, worse, res = second, first, r2
        alt = os.path.join(out_dir, f"{name}.{first.get('method')}.glb")
        os.replace(keep_glb, alt)
        os.remove(keep_cj)
    else:
        best, worse, res = first, second, r
        alt = os.path.join(out_dir, f"{name}.{other}.glb")
        os.replace(out, alt)
        os.replace(keep_glb, out)
        os.replace(keep_cj, cj)
    best["other"] = {k: worse.get(k) for k in ("method", "tris", "score", "holes", "outline", "colour")}
    best["other"]["file"] = os.path.basename(alt)
    with open(cj, "w") as fh:
        json.dump(best, fh, indent=1)
    log(f"{name}: kept {best['method']} ({best['tris']:,} tris, look {best['score']:.3f}) over {worse['method']} "
        f"({worse['tris']:,} tris, look {worse['score']:.3f}; saved as {os.path.basename(alt)})")
    return res


def main():
    args = parse_args()
    files = collect_inputs(args.inputs)
    if not files:
        log("no .glb files found")
        return
    done = []
    for f in files:
        try:
            r = process_best(f, args)
            if r:
                done.append(r)
        except Exception as ex:  # noqa: BLE001 - keep going with the next building
            import traceback
            traceback.print_exc()
            log(f"FAILED {os.path.basename(f)}: {ex}")
    if done:
        print("\n  model                              original      low poly   error 99 %     time")
        for n, a, b, e, t in done:
            print(f"  {n[:32]:<32} {a:>10,} -> {b:>9,}   {e:>12}   {t:5.0f}s")


if __name__ == "__main__":
    main()
