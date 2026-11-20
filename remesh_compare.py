"""
remesh_compare.py - run several remesh pipelines on the same building GLB and compare them side by side.

Every pipeline makes a low poly, then the SAME finish as blender_lowpoly.py (faces outward, UVs, color +
normal bake from the original, glb export), so only the remeshing differs. For every result it writes
the glb, a json with numbers (triangles, vertices, error, flat share, time) and pictures (textured +
wireframe, front and back). report.html puts all of it side by side and marks a pick per building.

Needs blender_lowpoly.py (v6) in the same folder. Run with Blender's exe, from the TRELLIS.2 folder:

  "C:\\Program Files\\Blender Foundation\\Blender 5.2\\blender.exe" -b -P remesh_compare.py -- glb\\high\\house.glb
  ... -- glb\\high                                  every .glb in the folder
  ... -- house.glb --pipelines v6 vox_press         only these
  ... -- house.glb --pipelines vox_press:openings=recess vox_press:openings=flush
                                                    variants: pipeline:setting=value,setting=value
  ... -- house.glb --detail 150                     grid cells across the longest side (all grid pipelines)
  ... -- --report glb\\high\\remesh_compare         only rebuild report.html from finished results

Pipelines (--pipelines, default: v6 press_sharp rep_vox_sharp vox_press vox_press:vox=2 vox_adapt collapse)
  v6             current blender_lowpoly.py: repair (Sharp fine + Voxel fine) -> walls made flat, shallow
                 relief pressed in -> Remesh Sharp at --detail -> Planar -> tidy
  press_sharp    v6 with the faster order: ... -> Remesh Sharp -> tidy -> Planar -> tidy
  rep_vox_sharp  repair -> Voxel at one grid cell -> Remesh Sharp -> tidy -> Planar -> tidy
  vox_press      repair -> Voxel -> walls made flat / shallow relief pressed -> Remesh Sharp -> tidy -> Planar
                 -> tidy (the best one in the 2026-11-17 comparison)
  vox_adapt      repair -> Voxel with adaptivity -> tidy -> Planar -> tidy
  collapse       v5: repair -> Decimate Collapse until the error limit
  vox_sharp      Voxel -> Sharp on the RAW original (falls apart on generated meshes: they are not closed)
  quadriflow     refused by Blender on these meshes ("needs to be manifold"), kept for completeness
"tidy -> Planar -> tidy": a collapse within --tidy of a cell first merges the flat grid areas almost for free.
Planar straight on the remesh grid (v6 order) can take 10+ minutes on big flat roofs / facades with many
holes and leaves more triangles. All grid pipelines turn the model so its biggest wall lines up with the grid.

Doors, garage doors, windows (vox_press, --openings recess | flush, default off):
  The generator builds doors, garage doors and window glass as thin single sheets, often not connected to
  the wall. The repair keeps only what has volume, so they are deleted and the opening becomes a cave.
  --openings rebuilds them: flat layers of the original parallel to a wall that the voxel mesh lost become
  solid plates (pieces merged, gaps / seams / handles closed, snapped to a rectangle), placed at the depth
  the original's panel had (recess, at most --recess-max cells behind the wall) or on the wall (flush);
  window/door-sized see-through holes in flat walls are closed at --recess cells (or flush). Real
  recesses with a back (loggias, porches) stay. The plates are merged by a voxel remesh; the pressing step
  leaves the recesses alone.

Output: <input folder>\\remesh_compare\\<model>\\<pipeline>.glb (+ .json, *_tex_045.png, *_wire_045.png, ...)
        <input folder>\\remesh_compare\\report.html
Then copy the one you like to lowpoly_blender, or rerun blender_lowpoly.py with matching settings.
"""
import argparse
import glob
import json
import math
import os
import struct
import sys
import time
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import bpy  # noqa: E402,I001
import bmesh  # noqa: E402
import numpy as np  # noqa: E402
from mathutils import Matrix  # noqa: E402

import blender_lowpoly as bl  # noqa: E402

log = bl.log
BAKE_VERSION = 3      # 3: bad texels filled from neighbouring faces, space between islands filled (2026-11-17)

DESCR = {
    "v6": "repair -> flat walls + press shallow relief -> Sharp -> Planar -> tidy (current blender_lowpoly.py)",
    "press_sharp": "repair -> flat walls + press -> Sharp -> tidy -> Planar -> tidy (v6, fast order)",
    "vox_sharp": "Voxel -> Sharp -> tidy -> Planar -> tidy (on the raw original)",
    "rep_vox_sharp": "repair -> Voxel -> Sharp -> tidy -> Planar -> tidy",
    "vox_press": "repair -> Voxel -> flat walls + press -> Sharp -> tidy -> Planar -> tidy",
    "vox_adapt": "repair -> Voxel adaptive -> tidy -> Planar -> tidy",
    "quadriflow": "repair -> Quadriflow -> tidy -> Planar -> tidy",
    "collapse": "repair -> Decimate Collapse by error (v5, --method collapse)",
}
ALL = list(DESCR)
# default set: vox_sharp on the raw original falls apart on generated meshes (they are not closed), and
# Blender's Quadriflow refuses them ("needs to be manifold") even after repair - both still selectable
# "tidy -> Planar -> tidy": the collapse (within 0.1 cell) first merges the flat grid areas almost for free;
# Planar straight on the remesh grid (v6 order) can take 10+ minutes on big flat roofs/facades with many
# holes (Blender's Limited Dissolve) and leaves more triangles.
DEFAULT = ["v6", "press_sharp", "rep_vox_sharp", "vox_press", "vox_press:vox=2", "vox_adapt", "collapse"]


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    p = argparse.ArgumentParser(prog="blender -b -P remesh_compare.py --")
    p.add_argument("inputs", nargs="*")
    p.add_argument("--pipelines", nargs="+", default=DEFAULT,
                   help="names from the list; a variant with its own settings: vox_press:vox=2,detail=150")
    p.add_argument("--detail", type=float, default=200.0, help="grid cells across the longest side")
    p.add_argument("--vox", type=float, default=1.0, help="voxel size as a share of one grid cell")
    p.add_argument("--adapt", type=float, default=0.6, help="vox_adapt: voxel adaptivity 0-1")
    p.add_argument("--quads", type=int, default=0, help="quadriflow: target quads (0 = detail^2 / 5)")
    p.add_argument("--relief", type=float, default=1.5)
    p.add_argument("--openings", default="off", choices=["off", "recess", "flush"],
                   help="vox_press: close doors/garages/windows the repair lost or that are see-through holes: "
                        "recess = at the depth of the original's panel, flush = on the wall surface")
    p.add_argument("--recess", type=float, default=1.5, help="recess depth (grid cells) for see-through holes")
    p.add_argument("--recess-max", type=float, default=4.0, help="deepest recess kept for a lost panel (cells)")
    p.add_argument("--planar", type=float, default=8.0)
    p.add_argument("--tidy", type=float, default=0.1)
    p.add_argument("--error", type=float, default=0.002, help="collapse: allowed error, share of size")
    p.add_argument("--tex", type=int, default=0, help="texture size (0 = like the original, at least 2048)")
    p.add_argument("--maps", nargs="+", default=["color", "normal"])
    p.add_argument("--samples", type=int, default=16)
    p.add_argument("--render-res", type=int, default=512)
    p.add_argument("--no-bake", action="store_true", help="geometry only (fast; pictures in clay)")
    p.add_argument("--no-render", action="store_true")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--out", help="output folder (default <input folder>/remesh_compare)")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--report", help="only (re)build report.html in this remesh_compare folder")
    a = p.parse_args(argv)
    a.min_faces, a.max_faces = 300, 0
    a.single_sided = False
    a.method = "flat"
    return a


# ============================================================================ mesh helpers

def obj_from_arrays(name, V, T):
    me = bpy.data.meshes.new(name)
    me.from_pydata(V.tolist(), [], T.tolist())
    me.update()
    obj = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def remesh_mod(obj, mode, **kw):
    mod = obj.modifiers.new(mode.lower(), 'REMESH')
    mod.mode = mode
    for k, v in kw.items():
        setattr(mod, k, v)
    try:
        mod.use_smooth_shade = False
    except AttributeError:
        pass
    bl.apply_modifiers(obj)


def voxel(obj, size, adaptivity=0.0):
    remesh_mod(obj, 'VOXEL', voxel_size=size, adaptivity=adaptivity)


def sharp(obj, cells):
    depth = max(4, math.ceil(math.log2(cells / 0.99)))
    remesh_mod(obj, 'SHARP', octree_depth=depth, scale=cells / 2 ** depth, sharpness=1.0,
               use_remove_disconnected=True, threshold=0.01)


def planar_clean(obj, angle, cell):
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    if angle > 0:
        bmesh.ops.dissolve_limit(bm, angle_limit=math.radians(angle), use_dissolve_boundaries=False,
                                 verts=bm.verts, edges=bm.edges, delimit={'NORMAL', 'MATERIAL'})
    bmesh.ops.triangulate(bm, faces=bm.faces, quad_method='BEAUTY', ngon_method='BEAUTY')
    bmesh.ops.dissolve_degenerate(bm, edges=bm.edges, dist=0.02 * cell)
    bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 3])
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()


def tidy_planar(obj, cell, args, fargs):
    """collapse within --tidy of a cell, merge flat areas (Planar), collapse again"""
    bl.tidy(obj, cell, fargs)
    planar_clean(obj, args.planar, cell)
    bl.tidy(obj, cell, fargs)


def press_grid(low, size, cells, args, fargs, press=True, protect=None):
    """v6's flattening (ripple smoothing, flat walls, shallow relief pressed in) + turned Remesh Sharp, then
    tidy -> Planar -> tidy instead of v6's Planar -> tidy."""
    cell = size / cells
    V, T = bl.mesh_arrays(low)
    t = time.time()
    nb = bl.face_adjacency(T, len(V))
    Vf, N = bl.flatten_ripple(V, T, nb)
    A = bl.tri_normals(Vf, T)[1]
    dirs, label = bl.main_directions(N, A)
    yaw = bl.wall_yaw(dirs, label, A) if len(dirs) else 0.0
    note = "no pressing"
    if press and args.relief > 0 and len(dirs):
        V0 = Vf.copy()
        Vf, note = bl.press_flat(Vf, T, nb, N, A, dirs, label, cell, args.relief * cell)
        if protect:
            keep = protected_vertices(V0, protect, cell)
            Vf[keep] = V0[keep]
            note += f"; {int(keep.sum()):,} vertices of closed openings kept as recess"
    del nb, N, A, label
    log(f"  flat parts: {note} ({time.time() - t:.0f}s)")
    low.data.vertices.foreach_set("co", Vf.astype(np.float32).ravel())
    low.data.update()
    turned(low, yaw, lambda: (sharp(low, cells), tidy_planar(low, cell, args, fargs)))
    return cell


def yaw_of(obj):
    V, T = bl.mesh_arrays(obj)
    N, A = bl.tri_normals(V, T)
    dirs, label = bl.main_directions(N, A)
    return bl.wall_yaw(dirs, label, A) if len(dirs) else 0.0


def turned(obj, yaw, fn):
    """Run fn() with the model turned so its biggest wall lines up with the grid axes."""
    R = Matrix.Rotation(-yaw, 4, 'Z')
    obj.data.transform(R)
    obj.data.update()
    try:
        fn()
    finally:
        obj.data.transform(R.inverted())
        obj.data.update()


def flat_share(obj, size):
    """Share of the surface that lies in big flat pieces (neighbouring triangles within 1 deg, piece at least
    (size/40)^2): high = clean walls/roofs, low = crinkled."""
    V, T = bl.mesh_arrays(obj)
    N, A = bl.tri_normals(V, T)
    nb = bl.face_adjacency(T, len(V))
    a = np.repeat(np.arange(len(T)), 3)
    b = nb.ravel()
    ok = b >= 0
    a, b = a[ok], b[ok]
    same = (N[a] * N[b]).sum(1) >= math.cos(math.radians(1.0))
    lab = bl.connected_pieces(len(T), a[same], b[same])
    area = np.bincount(lab, A, len(T))
    return float(A[area[lab] >= (size / 40) ** 2].sum() / max(A.sum(), 1e-30))


def glb_counts(path):
    with open(path, "rb") as f:
        f.read(12)
        ln, _ = struct.unpack("<II", f.read(8))
        j = json.loads(f.read(ln))
    v = t = 0
    for m in j.get("meshes", []):
        for pr in m["primitives"]:
            v += j["accessors"][pr["attributes"]["POSITION"]]["count"]
            if "indices" in pr:
                t += j["accessors"][pr["indices"]]["count"] // 3
    return v, t


class Meter(bl.ErrorMeter):
    """ErrorMeter from arrays (the repaired surface is the common reference for every pipeline)."""

    def __init__(self, V, T, n=60000, seed=0):
        self.n = n
        self.rng = np.random.default_rng(seed)
        self.tree = bl.bvh(V, T)
        self.high_pts = bl.sample_surface(V, T, n, self.rng)
        k = 200000
        self.high_verts = V[self.rng.choice(len(V), k, replace=False)] if len(V) > k else V


# ============================================================================ openings (doors, garages, windows)
# Generated models build doors, garage doors and window glass as thin single sheets inside the opening, often
# not even connected to the wall. The repair (Remesh Sharp + Voxel) can only keep what has volume, so it
# deletes them and the opening becomes a hole/cave: ragged rims, many triangles, dark smears in the bake.
# Here every flat wall is scanned with rays (one per grid cell) against the voxel mesh and the original:
#   - where the voxel surface lies behind the wall but the original still has a surface in between, a panel
#     was lost -> closed at the panel's depth (recess) or on the wall (flush)
#   - window/door-sized holes that go deep into the building (nothing within 8 cells) -> closed at --recess
#     cells (recess) or on the wall (flush)
#   - real recesses with a back at moderate depth (loggias, porches, deep entrances) stay as they are.
# The closing is a solid plug added to the mesh and merged by a voxel remesh, so nothing is cut or stitched.

def _wall_planes(V, T, cell, relief):
    """Big upright flat wall planes of the mesh: list of (outward normal, offset, face centres, area)."""
    nb = bl.face_adjacency(T, len(V))
    Vf, N = bl.flatten_ripple(V, T, nb)
    A = bl.tri_normals(Vf, T)[1]
    dirs, label = bl.main_directions(N, A)
    if not len(dirs):
        return []
    fplane, P_dir, P_off = bl.find_planes(Vf, T, A, dirs, label, step=cell / 4, reach=0.5 * cell,
                                          merge=relief * cell, min_area=40 * cell * cell)
    if not len(P_off):
        return []
    Pn = dirs[P_dir]
    nf = len(T)
    a = np.repeat(np.arange(nf), 3)
    b = nb.ravel()
    ok = b >= 0
    a, b = a[ok], b[ok]
    same = (fplane[a] >= 0) & (fplane[a] == fplane[b])
    lab = bl.connected_pieces(nf, a[same], b[same])
    area = np.maximum(np.bincount(lab, A, nf), 1e-30)
    nsum = np.stack([np.bincount(lab, A * N[:, k], nf) for k in range(3)], 1)
    nmean = nsum / np.maximum(np.linalg.norm(nsum, axis=1), 1e-30)[:, None]
    bend = np.bincount(lab, A * (1 - (N * nmean[lab]).sum(1)), nf) / area
    lean = (nmean[lab] * Pn[np.maximum(fplane, 0)]).sum(1)
    good = ((fplane >= 0) & (area[lab] >= 12 * cell * cell) & (bend[lab] <= 1 - math.cos(math.radians(5)))
            & (lean >= math.cos(math.radians(3))))
    C = Vf[T].mean(1)
    out = []
    for p in np.unique(fplane[good]):
        n = Pn[p]
        sel = good & (fplane == p)
        if abs(n[2]) > 0.35 or A[sel].sum() < 150 * cell * cell:
            continue
        out.append((n, float(P_off[p]), C[sel], float(A[sel].sum())))
    return out


def _cast_depths(tree, Q, n, front, deep):
    """Depth behind the wall plane of the first surface a ray meets, going in from `front` in front of
    each point Q (inf: nothing within `deep` behind the plane)."""
    out = np.full(len(Q), np.inf)
    cast = tree.ray_cast
    d = tuple((-n).tolist())
    for i, q in enumerate((Q + n * front).tolist()):
        hit = cast(q, d, front + deep)
        if hit[0] is not None:
            out[i] = hit[3] - front
    return out


def _box(u0, u1, w0, w1, d0, d1, n, o, U, W):
    """Closed box between wall coordinates u, w (along the wall, up) and depths d (behind the plane)."""
    P = []
    for d in (d0, d1):
        for u, w in ((u0, w0), (u1, w0), (u1, w1), (u0, w1)):
            P.append((o - d) * n + u * U + w * W)
    F = np.array([(0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7), (0, 1, 5), (0, 5, 4),
                  (1, 2, 6), (1, 6, 5), (2, 3, 7), (2, 7, 6), (3, 0, 4), (3, 4, 7)])
    P = np.array(P)
    if np.einsum('ij,ij->i', P[F[:, 0]], np.cross(P[F[:, 1]], P[F[:, 2]])).sum() < 0:
        F = F[:, ::-1]                                      # faces outward
    return P, F


def _mask_boxes(M, u0, w0, s, d0, d1, n, o, U, W, ground_row=False):
    """Boxes (one per run of mask pixels along w) between depths d0 and d1 behind the plane offset o."""
    out = []
    nw = M.shape[1]
    for i in np.nonzero(M.any(1))[0]:
        col = M[i]
        j = 0
        while j < nw:
            if not col[j]:
                j += 1
                continue
            k = j
            while k < nw and col[k]:
                k += 1
            lo = w0 + j * s - (0.5 * s if ground_row and j == 0 else 0.0)
            out.append(_box(u0 + i * s, u0 + (i + 1) * s, lo, w0 + k * s, d0, d1, n, o, U, W))
            j = k
    return out


def _grow(M, k=1):
    for _ in range(k):
        G = M.copy()
        G[1:, :] |= M[:-1, :]
        G[:-1, :] |= M[1:, :]
        G[:, 1:] |= M[:, :-1]
        G[:, :-1] |= M[:, 1:]
        M = G
    return M


def _fill_holes(M):
    """Close every gap inside the mask (pixels not reachable from the border without crossing it)."""
    nu, nw = M.shape
    free = ~M
    idx = np.arange(nu * nw).reshape(nu, nw)
    pa, pb = [], []
    for A_, B_ in ((idx[:-1, :], idx[1:, :]), (idx[:, :-1], idx[:, 1:])):
        m = free.ravel()[A_.ravel()] & free.ravel()[B_.ravel()]
        pa.append(A_.ravel()[m])
        pb.append(B_.ravel()[m])
    lab = bl.connected_pieces(nu * nw, np.concatenate(pa), np.concatenate(pb)).reshape(nu, nw)
    border = np.unique(np.concatenate([lab[0][free[0]], lab[-1][free[-1]], lab[:, 0][free[:, 0]],
                                       lab[:, -1][free[:, -1]]]))
    return M | (free & ~np.isin(lab, border))


def _shrink(M, k=1):
    return ~_grow(~M, k)


def _frame(n):
    U = np.cross((0.0, 0.0, 1.0), n)
    U /= np.linalg.norm(U)
    return U, np.cross(n, U)


def _wall_above(M, wall):
    """A door / window / garage door has wall above it (the lintel): for at least half of the mask's columns
    the wall raster shows wall within 3 rows above the mask's top in that column. Sheets at the top edge of a
    wall (verge boards, gable flaps above the roof line) have sky there."""
    cols = np.nonzero(M.any(1))[0]
    if not len(cols):
        return False
    ok = 0
    for i in cols:
        top = int(np.nonzero(M[i])[0].max())
        ok += bool(wall[i, top + 1:top + 4].any())
    return ok >= 0.5 * len(cols)


def _in_wall(M, u0, w0, s, n, o_wall, os_, U, W, cast, cell, args, rng):
    """Lost sheet -> plate only if it sits IN a wall: (1) behind it (into the building) the voxel mesh is
    near, (2) there is wall above it. Checked with rays against the voxel mesh (which lacks the sheet)."""
    ii, jj = np.nonzero(M)
    if not len(ii):
        return False
    pick = rng.choice(len(ii), min(60, len(ii)), replace=False)
    inward = tuple((-n).tolist())
    reach = (args.recess_max + 4) * cell
    backed = 0
    for i, j in zip(ii[pick], jj[pick]):
        q = os_ * n + (u0 + (i + 0.5) * s) * U + (w0 + (j + 0.5) * s) * W + n * 0.5 * cell
        backed += cast(tuple(q.tolist()), inward, reach)[0] is not None
    if backed < 0.8 * len(pick):
        return False
    nu, nw = M.shape
    wall = np.zeros((nu, nw + 6), bool)                     # wall raster just above the mask (3 cells = 6 rows)
    for i in np.nonzero(M.any(1))[0]:
        top = int(np.nonzero(M[i])[0].max())
        for j in range(top + 1, min(top + 7, nw + 6)):
            q = o_wall * n + (u0 + (i + 0.5) * s) * U + (w0 + (j + 0.5) * s) * W + n * 2 * cell
            hit = cast(tuple(q.tolist()), inward, 3 * cell)
            if hit[0] is not None and abs(hit[3] - 2 * cell) <= 0.75 * cell:
                wall[i, j] = True
                break
    cols = np.nonzero(M.any(1))[0]
    return int(wall[cols].any(1).sum()) >= 0.5 * len(cols)


def _lost_sheets(Vh, Th, low_tree, planes, cell, args):
    """Doors, garage doors, glass: flat layers of the original, parallel to a wall of the building, that the
    voxel mesh lost (generated as thin sheets, deleted by the repair) -> solid slabs.
    1. per wall axis: peaks of lost surface along it = layers (corrugated / panelled doors count too)
    2. each piece gets its outward side from the wall it sits in (else: the side where rays escape)
    3. neighbouring pieces at about the same depth are merged into one plate, gaps inside it closed
    Skipped: sparse layers (railings, bars, lattice) and layers standing in front of a wall."""
    nf = len(Th)
    Nh, Ah = bl.tri_normals(Vh, Th)
    Ch = Vh[Th].mean(1)
    dist = bl.distances(low_tree, Ch)
    lost = (dist > 0.75 * cell) & (Ah > 0)
    nb = bl.face_adjacency(Th, len(Vh))
    a = np.repeat(np.arange(nf), 3)
    b = nb.ravel()
    ok = b >= 0
    a, b = a[ok], b[ok]
    axes = []
    for pn, _, _, _ in planes:                              # wall axes, each once (n and -n together)
        if all(abs(pn @ d) < 0.98 for d in axes):
            axes.append(pn)
    used = np.zeros(nf, bool)
    rng = np.random.default_rng(1)
    cast = low_tree.ray_cast
    big = 12 * cell * cell
    pieces = []                                             # (outward n, offset, samples)
    for ax in axes:
        memb = lost & ~used & (np.abs(Nh @ ax) >= math.cos(math.radians(45)))
        if not memb.any():
            continue
        off = Ch @ ax
        lo = off[memb].min()
        bins = ((off[memb] - lo) / (cell / 2)).astype(np.int64)
        h = np.bincount(bins, Ah[memb])
        hs = h.copy()
        hs[1:] += h[:-1]
        hs[:-1] += h[1:]
        left, right = np.r_[0, hs[:-1]], np.r_[hs[1:], 0]
        for pk in np.argsort(-hs):
            if hs[pk] < big or not (hs[pk] >= left[pk] and hs[pk] > right[pk]):
                continue
            o_ax = lo + (pk + 0.5) * cell / 2
            layer = memb & ~used & (np.abs(off - o_ax) <= 0.75 * cell)
            m = layer[a] & layer[b]
            lab = bl.connected_pieces(nf, a[m], b[m])
            area = np.bincount(lab[layer], Ah[layer], nf)
            for L in np.nonzero(area >= big / 3)[0]:
                F = np.nonzero(layer & (lab == L))[0]
                used[F] = True
                c = (Ch[F] * Ah[F, None]).sum(0) / Ah[F].sum()
                # outward side: the wall (same axis) nearest in depth whose patch is near the piece
                best, n = None, None
                for pn, po, pc, _ in planes:
                    if abs(pn @ ax) < 0.98:
                        continue
                    dd = po - c @ pn
                    if not (-6 * cell <= dd <= (args.recess_max + 4) * cell):
                        continue
                    if np.min(np.linalg.norm(pc - (c + dd * pn), axis=1)) > 8 * cell:
                        continue
                    if best is None or abs(dd) < best:
                        best, n = abs(dd), pn
                if n is None:                               # no wall: the side where a ray gets out
                    far = 0.5 * np.linalg.norm(Vh.max(0) - Vh.min(0))
                    hp = cast(tuple((c + ax * 0.25 * cell).tolist()), tuple(ax.tolist()), far)
                    hm = cast(tuple((c - ax * 0.25 * cell).tolist()), tuple((-ax).tolist()), far)
                    if hp[0] is None and hm[0] is not None:
                        n = ax
                    elif hm[0] is None and hp[0] is not None:
                        n = -ax
                    else:
                        continue
                P = bl.sample_surface(Vh, Th[F], int(min(200000, max(100, Ah[F].sum() / (cell * cell) * 24))), rng)
                pieces.append((n, float((P @ n).mean()), P))
    plate = (Ah > 0) & (np.abs(Nh[:, 2]) < 0.7)            # faces that may belong to a door plate
    # merge pieces: same outward side, offsets within 2 cells, closer than 3 cells to each other
    k = len(pieces)
    grp = np.arange(k)

    def root(i):
        while grp[i] != i:
            grp[i] = grp[grp[i]]
            i = grp[i]
        return i
    boxes_lo = [p[2].min(0) for p in pieces]
    boxes_hi = [p[2].max(0) for p in pieces]
    for i in range(k):
        for j in range(i + 1, k):
            if pieces[i][0] @ pieces[j][0] < 0.98 or abs(pieces[i][1] - pieces[j][1]) > 2 * cell:
                continue
            if np.all(boxes_lo[i] - 3 * cell <= boxes_hi[j]) and np.all(boxes_lo[j] - 3 * cell <= boxes_hi[i]):
                grp[root(i)] = root(j)
    s = cell / 2
    boxes, protect, n_sheets = [], [], 0
    for g in np.unique([root(i) for i in range(k)]):
        mem = [i for i in range(k) if root(i) == g]
        n = pieces[mem[0]][0]
        P = np.concatenate([pieces[i][2] for i in mem])
        if len(P) < 24 * 12:                                # under ~12 cells^2 in total
            continue
        os_ = float(np.median(P @ n))
        U, W = _frame(n)
        pu, pw = P @ U, P @ W
        u0, w0 = pu.min() - 3 * s, pw.min() - 3 * s
        nu, nw = int((pu.max() - u0) / s) + 4, int((pw.max() - w0) / s) + 4
        hit = np.zeros((nu, nw), bool)
        hit[((pu - u0) / s).astype(int), ((pw - w0) / s).astype(int)] = True
        M = _shrink(_grow(hit, 2), 1)
        if hit.sum() < 0.5 * _shrink(M, 1).sum():          # sparse: railing, bars, lattice
            continue
        # the rest of the same plate that the voxel step kept as loose chunks (lock, handle, thick frame
        # bits) is not "lost" but belongs to the plate too: every original face on the layer inside the box
        cu, cw, cn = Ch @ U, Ch @ W, Ch @ n
        inl = plate & (np.abs(cn - os_) <= 1.0 * cell) & (cu >= u0) & (cu < u0 + nu * s) & (cw >= w0) & (cw < w0 + nw * s)
        if inl.any():
            Q = bl.sample_surface(Vh, Th[inl], int(min(200000, max(100, Ah[inl].sum() / (cell * cell) * 24))), rng)
            qi, qj = ((Q @ U - u0) / s).astype(int), ((Q @ W - w0) / s).astype(int)
            k_ = (qi >= 0) & (qi < nu) & (qj >= 0) & (qj < nw)
            M[qi[k_], qj[k_]] = True
        M = _fill_holes(_shrink(_grow(M, 6), 6))            # one solid plate: seams, handles, grooves closed
        ii, jj = np.nonzero(M)
        rect = np.zeros_like(M)
        rect[ii.min():ii.max() + 1, jj.min():jj.max() + 1] = True
        if M.sum() >= 0.6 * rect.sum():                      # doors and garage doors are rectangles; the plug only
            M = rect                                         # adds behind the wall, so extra corners stay hidden
        front, behind_wall = None, False
        for pn, po, pc, _ in planes:
            if pn @ n < 0.98:
                continue
            cu, cw = pc @ U, pc @ W
            near = ((cu > u0 - 6 * s) & (cu < u0 + nu * s + 6 * s) & (cw > w0 - 6 * s)
                    & (cw < w0 + nw * s + 6 * s)).sum() >= 3
            if not near:
                continue
            dd = po - os_
            if 0.3 * cell < dd <= (args.recess_max + 2) * cell:
                front = dd if front is None else min(front, dd)
            elif -6 * cell <= dd < -0.5 * cell:
                behind_wall = True
        if behind_wall and front is None:
            continue                                        # stands in front of a wall
        smp = P[rng.choice(len(P), min(30, len(P)), replace=False)]
        free = sum(cast(tuple((q + n * 0.25 * cell).tolist()), tuple(n.tolist()), 3 * cell)[0] is None
                   for q in smp)
        if free < 0.5 * len(smp):
            continue                                        # mostly covered in front: not on the outside
        o_wall = os_ + (front or 0.0)
        if not _in_wall(M, u0, w0, s, n, o_wall, os_, U, W, cast, cell, args, rng):
            continue                                        # verge board, gable flap above the roof: no door
        n_sheets += 1
        depth_sheet = o_wall - os_
        depth = 0.0 if args.openings == "flush" else min(depth_sheet, args.recess_max * cell)
        back = max(depth + 3 * cell, depth_sheet + cell)
        boxes += _mask_boxes(M, u0, w0, s, depth, back, n, o_wall, U, W)
        if depth > 0.3 * cell:
            protect.append((n, o_wall, U, W, u0, w0, s, _grow(M, 2), depth))
    return boxes, protect, n_sheets


def _raster_holes(planes, low_tree, high_tree, cell, args):
    """See-through holes / lost panels in flat walls, found by rays (one per grid cell) -> plug boxes."""
    s, front, deep = cell, 2 * cell, 8 * cell
    boxes, protect = [], []
    count = {"panel": 0, "hole": 0, "kept": 0}
    for n, o, C, wall_area in planes:
        U, W = _frame(n)
        uc, wc = C @ U, C @ W
        u0, w0 = uc.min() - 2 * s, wc.min()
        nu = int((uc.max() + 2 * s - u0) / s) + 1
        nw = int((wc.max() + 2 * s - w0) / s) + 1
        if nu * nw > 400000:
            continue
        uu = u0 + s * (np.arange(nu) + 0.5)
        ww = w0 + s * (np.arange(nw) + 0.5)
        Q = o * n + uu[:, None, None] * U + ww[None, :, None] * W
        dv = _cast_depths(low_tree, Q.reshape(-1, 3), n, front, deep).reshape(nu, nw)
        wall = np.abs(dv) <= 0.5 * cell
        behind = dv > 1.0 * cell
        idx = np.arange(nu * nw).reshape(nu, nw)
        pa, pb = [], []
        for A_, B_ in ((idx[:-1, :], idx[1:, :]), (idx[:, :-1], idx[:, 1:])):
            m = behind.ravel()[A_.ravel()] & behind.ravel()[B_.ravel()]
            pa.append(A_.ravel()[m])
            pb.append(B_.ravel()[m])
        lab = bl.connected_pieces(nu * nw, np.concatenate(pa), np.concatenate(pb)).reshape(nu, nw)
        wcnt = np.zeros(nu * nw)
        ocnt = np.zeros(nu * nw)
        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            i_s = slice(max(0, -di), nu - max(0, di))
            j_s = slice(max(0, -dj), nw - max(0, dj))
            i_t = slice(max(0, di), nu - max(0, -di))
            j_t = slice(max(0, dj), nw - max(0, -dj))
            nb_wall = np.zeros((nu, nw), bool)
            nb_in = np.zeros((nu, nw), bool)
            nb_wall[i_s, j_s] = wall[i_t, j_t]
            nb_in[i_s, j_s] = behind[i_t, j_t]
            edge = np.ones((nu, nw), bool)
            edge[i_s, j_s] = False
            other = ~nb_wall & ~nb_in
            if dj == -1:                                    # below the wall's foot: ground, not counted
                edge[:, 0] = False
                other[:, 0] = False
            sel = behind & ~edge
            np.add.at(wcnt, lab[sel], nb_wall[sel])
            np.add.at(ocnt, lab[sel], other[sel])
            sel = behind & edge
            np.add.at(ocnt, lab[sel], 1.0)
        for L in np.unique(lab[behind]):
            M = (lab == L) & behind
            npx = int(M.sum())
            enc = wcnt[L] / max(wcnt[L] + ocnt[L], 1)
            share = npx * s * s / wall_area
            if npx < 4 or enc < 0.5 or share > 0.25:
                continue
            if not _wall_above(M, wall):                    # no lintel: the wall's top edge (verge, gable
                count["kept"] += 1                          # flap above the roof), not a door / window
                continue
            ii, jj = np.nonzero(M)
            do = _cast_depths(high_tree, Q[ii, jj], n, front, deep)
            d_vox = dv[ii, jj]
            panel = (do >= -0.5 * cell) & (do < np.minimum(d_vox - cell, 6 * cell))
            if panel.mean() >= 0.4:
                kind, depth = "panel", float(np.clip(np.median(do[panel]), cell, args.recess_max * cell))
            elif np.median(d_vox) >= deep * 0.99 and enc >= 0.7 and share <= 0.12:
                kind, depth = "hole", args.recess * cell
            else:
                count["kept"] += 1
                continue
            count[kind] += 1
            if args.openings == "flush":
                depth = 0.0
            Md = _fill_holes(_grow(M, 1))
            boxes += _mask_boxes(Md, u0, w0, s, depth, depth + 3 * cell, n, o, U, W, ground_row=True)
            if depth > 0.3 * cell:
                protect.append((n, o, U, W, u0, w0, s, _grow(Md, 1), depth))
    return boxes, protect, count


def _add_boxes(low, boxes, cell, args):
    Vl, Tl = bl.mesh_arrays(low)
    PV, PT, nv = [], [], len(Vl)
    for bv, bt in boxes:
        PV.append(bv)
        PT.append(bt + nv)
        nv += len(bv)
    me = bpy.data.meshes.new(low.name + "_plugged")
    me.from_pydata(np.concatenate([Vl] + PV).tolist(), [], np.concatenate([Tl] + PT).tolist())
    me.update()
    bl.replace_mesh(low, me)
    voxel(low, args.vox * cell)


def close_openings(low, Vh, Th, size, cell, args):
    """Close doors / garage doors / windows: lost panels first (from the original's sheets), then
    see-through holes in flat walls. Plugs are solid boxes merged by a voxel remesh.
    Returns (protect list for the pressing step, text for the log)."""
    t = time.time()
    V, T = bl.mesh_arrays(low)
    planes = _wall_planes(V, T, cell, args.relief)
    boxes, protect, n_sheets = _lost_sheets(Vh, Th, bl.bvh(V, T), planes, cell, args)
    if boxes:
        _add_boxes(low, boxes, cell, args)
        V, T = bl.mesh_arrays(low)
        planes = _wall_planes(V, T, cell, args.relief)
    boxes2, protect2, count = _raster_holes(planes, bl.bvh(V, T), bl.bvh(Vh, Th), cell, args)
    if boxes2:
        _add_boxes(low, boxes2, cell, args)
    note = (f"{n_sheets} lost door/garage/glass panels rebuilt, {count['panel']} more lost panels and "
            f"{count['hole']} see-through holes closed ({args.openings}), {count['kept']} real recesses kept")
    log(f"  openings: {note} ({time.time() - t:.0f}s)")
    return protect + protect2, note


def protected_vertices(V, protect, cell):
    """Vertices on the plugged recesses (their reveals and back), which the pressing must not flatten."""
    keep = np.zeros(len(V), bool)
    for n, o, U, W, u0, w0, s, M, depth in protect:
        d = o - V @ n
        i = np.floor((V @ U - u0) / s).astype(np.int64)
        j = np.floor((V @ W - w0) / s).astype(np.int64)
        ok = (i >= 0) & (i < M.shape[0]) & (j >= -1) & (j < M.shape[1]) & (d > 0.3 * cell) & (d < depth + cell)
        jj = np.clip(j, 0, M.shape[1] - 1)
        keep[ok] |= M[i[ok], jj[ok]]
    return keep


# ============================================================================ per model

def load_high(path, name, args):
    bl.reset_scene()
    device = bl.setup_cycles(args)
    high = bl.import_glb(path, name + "_high")
    V, T = bl.mesh_arrays(high)
    size = float(np.ptp(V, 0).max())
    bl.prepare_high(high, size, 30.0)
    return high, size, len(T), device


def repaired_arrays(path, name, args, cache_dir):
    """The repaired (closed, clean) surface at the v6 depth for --detail, cached as .npz."""
    cells = min(600.0, max(40.0, args.detail))
    depth = int(min(10, max(8, math.ceil(math.log2(2.0 * cells / 0.9)))))
    cp = os.path.join(cache_dir, f"repaired_d{depth}.npz")
    if os.path.exists(cp):
        z = np.load(cp)
        return z["V"], z["T"], float(z["tol"]), float(z["noise"]), depth
    high, size, _, _ = load_high(path, name, args)
    noise = bl.surface_noise(*bl.mesh_arrays(high))
    tol = max(args.error * size, 3 * noise)
    t = time.time()
    low, _, depth = bl.remesh_repair(high, name, size, tol, depth)
    V, T = bl.mesh_arrays(low)
    os.makedirs(cache_dir, exist_ok=True)
    np.savez(cp, V=V.astype(np.float32), T=T.astype(np.int32), tol=tol, noise=noise)
    log(f"repaired reference: {len(T):,} tris, depth {depth} ({time.time() - t:.0f}s) -> cached")
    return V.astype(np.float32).astype(np.float64), T, tol, noise, depth


def build_low(pname, high, rep, size, args, name):
    """Make the low poly with pipeline pname. Returns (object, grid cell or None, notes)."""
    V, T, tol = rep
    cells = min(600.0, max(40.0, args.detail))
    cell = size / cells
    notes = []
    fargs = SimpleNamespace(relief=args.relief, planar=args.planar, tidy=args.tidy,
                            min_faces=args.min_faces, max_faces=args.max_faces)

    if pname == "v6":
        low = obj_from_arrays(name, V, T)
        g = bl.flat_lowpoly(low, size, cells, fargs)
        bl.tidy(low, g, fargs)
        return low, g, notes

    if pname == "press_sharp":
        low = obj_from_arrays(name, V, T)
        g = press_grid(low, size, cells, args, fargs)
        return low, g, notes

    if pname in ("vox_sharp", "rep_vox_sharp", "vox_press"):
        low = bl.clean_copy(high, name, size) if pname == "vox_sharp" else obj_from_arrays(name, V, T)
        t = time.time()
        voxel(low, args.vox * cell)
        notes.append(f"voxel {len(low.data.polygons):,} quads ({time.time() - t:.0f}s)")
        if pname == "vox_press":
            protect = None
            if args.openings != "off":
                Vh, Th = bl.mesh_arrays(high)
                protect, note = close_openings(low, Vh, Th, size, cell, args)
                notes.append(note)
            g = press_grid(low, size, cells, args, fargs, protect=protect)
        else:
            turned(low, yaw_of(low), lambda: (sharp(low, cells), tidy_planar(low, cell, args, fargs)))
            g = cell
        return low, g, notes

    if pname == "vox_adapt":
        low = obj_from_arrays(name, V, T)
        voxel(low, args.vox * cell, adaptivity=args.adapt)
        notes.append(f"voxel adaptive {args.adapt:g}: {len(low.data.polygons):,} faces")
        tidy_planar(low, cell, args, fargs)
        return low, cell, notes

    if pname == "quadriflow":
        low = obj_from_arrays(name, V, T)
        target = args.quads or int(cells * cells / 5)
        # quadriflow needs a manifold mesh with consistent normals and is slow on 400k triangles:
        # give it a voxel remesh (closed, clean quads) of about 1.5 grid cells
        voxel(low, 1.5 * cell)
        bl.select_only([low])
        t = time.time()
        res = bpy.ops.object.quadriflow_remesh(target_faces=target, use_preserve_sharp=True,
                                               use_preserve_boundary=True, use_mesh_symmetry=False,
                                               smooth_normals=False, seed=0, mode='FACES')
        notes.append(f"quadriflow {res} -> {len(low.data.polygons):,} quads ({time.time() - t:.0f}s)")
        tidy_planar(low, cell, args, fargs)
        return low, cell, notes

    if pname == "collapse":
        low = obj_from_arrays(name, V, T)
        meter = Meter(V, T)
        cargs = SimpleNamespace(planar=0.0, min_faces=args.min_faces, max_faces=args.max_faces)
        bl.reduce_by_shape(low, meter, tol, cargs)
        return low, None, notes

    raise ValueError(pname)


def variant(token, args):
    """'vox_press:vox=2,detail=150' -> ('vox_press', 'vox_press_vox2_detail150', args with those values)"""
    base, _, opts = token.partition(":")
    if base not in DESCR:
        raise ValueError(f"unknown pipeline {base} (known: {', '.join(ALL)})")
    a = SimpleNamespace(**vars(args))
    tag = base
    for kv in filter(None, opts.split(",")):
        k, v = kv.split("=")
        k = k.strip().replace("-", "_")
        if not hasattr(a, k):
            raise ValueError(f"unknown setting {k} in {token}")
        setattr(a, k, type(getattr(a, k))(float(v)) if not isinstance(getattr(a, k), str) else v)
        tag += f"_{k}{v}"
    return base, tag, a


def run_one(path, token, args, out_dir):
    pname, tag, args = variant(token, args)
    name = os.path.splitext(os.path.basename(path))[0]
    mdir = os.path.join(out_dir, name)
    os.makedirs(mdir, exist_ok=True)
    jpath = os.path.join(mdir, tag + ".json")
    if os.path.exists(jpath) and not args.overwrite:
        log(f"{name} / {tag}: done already, skipped")
        return json.load(open(jpath))
    t0 = time.time()
    Vr, Tr, tol, noise, depth = repaired_arrays(path, name, args, os.path.join(mdir, "_cache"))
    high, size, n_high, device = load_high(path, name, args)
    if not args.no_render and not args.no_bake and not os.path.exists(os.path.join(mdir, "original_tex_045.png")):
        import render_util as ru
        ru.render_views(high, os.path.join(mdir, "original_tex"), mode="tex", res=args.render_res, samples=12)
    log(f"{name} / {tag}: {DESCR[pname]}")
    t = time.time()
    low, grid, notes = build_low(pname, high, (Vr, Tr, tol), size, args, name)
    t_geo = time.time() - t
    bl.finish_low(low, size)
    bl.fill_holes(low, size)
    bl.orient_by_sight(low, size)
    bl.smooth_by_angle(low, 30.0)
    bl.orient_like(high, low, size)
    bl.smooth_by_angle(high, 30.0)
    meter = Meter(Vr, Tr)
    Vl, Tl = bl.mesh_arrays(low)
    e = meter.measure(Vl, Tl)
    fs = flat_share(low, size)
    del meter
    res = dict(model=name, pipeline=tag, base=pname, descr=DESCR[pname], vox=args.vox, detail=args.detail, tris=int(len(Tl)),
               verts=int(len(Vl)), high_tris=int(n_high), err99=e[0] / size * 100, err999=e[1] / size * 100,
               err_mean=e[2] / size * 100, flat=fs * 100, t_geo=t_geo, notes=notes, size=size,
               bake_version=BAKE_VERSION)
    log(f"  -> {len(Tl):,} tris, {len(Vl):,} verts, error 99 % {res['err99']:.2f} % of size, "
        f"flat {fs * 100:.0f} % ({t_geo:.0f}s)")
    out_glb = os.path.join(mdir, tag + ".glb")
    if not args.no_bake:
        t = time.time()
        bl.split_sharp_edges(low)
        bl.unwrap(low, margin=0.003)
        if grid is not None:
            # like blender_lowpoly.py --method flat: the low poly may sit up to ~relief (or one voxel) cells
            # off the original where relief was pressed / smoothed away; the bake starts just in front of that
            reach = max(args.relief, args.vox) * grid
            extrusion = min(max(1.2 * reach, 0.003 * size), 0.05 * size)
            btol = max(tol, 0.6 * reach)
        else:                                           # like --method collapse (99.9 % within 3x tol)
            extrusion = min(max(6.0 * tol, 0.002 * size), 0.05 * size)
            btol = tol
        bargs = SimpleNamespace(tex=args.tex, maps=args.maps, single_sided=False, samples=args.samples,
                                cpu=args.cpu)              # tex 0: like the original (blender_lowpoly.bake_all)
        bl.setup_cycles(bargs)
        bl.bake_all(high, low, name, bargs, size, extrusion, btol)
        res["t_bake"] = time.time() - t
        res["extrusion"] = extrusion / size * 100
        bl.export_glb(low, out_glb)
        res["glb_verts"], res["glb_tris"] = glb_counts(out_glb)
        res["glb_mb"] = os.path.getsize(out_glb) / 1e6
    if args.no_bake:                                    # geometry only: still save it, for close-ups
        bl.export_glb(low, out_glb)
    if not args.no_render:
        import render_util as ru
        V = np.array(Vr)
        bb = (V.min(0), V.max(0))
        ru.render_views(low, os.path.join(mdir, tag + "_wire"), mode="wire", res=args.render_res, samples=12,
                        bbox=bb)
        ru.render_views(low, os.path.join(mdir, tag + ("_clay" if args.no_bake else "_tex")),
                        mode="clay" if args.no_bake else "tex", res=args.render_res, samples=12, bbox=bb)
    res["t_total"] = time.time() - t0
    json.dump(res, open(jpath, "w"), indent=1)
    return res


# ============================================================================ pick + report

def pick(rows):
    """Lightest result that still looks right: 99 % of the surface within 2 grid cells of the original (what
    is smaller than that lives in the normal map anyway) and flat share within 10 points of the flattest.
    Among those the fewest triangles."""
    ok = [r for r in rows if r.get("tris") and "openings" not in r["pipeline"]]   # openings: a fix on top,
    if not ok:                                                                   # its plugs count as error
        return None
    f_best = max(r["flat"] for r in ok)
    good = [r for r in ok if r["err99"] <= 200.0 / r.get("detail", 200.0) and r["flat"] >= f_best - 10]
    return min(good or ok, key=lambda r: r["tris"])["pipeline"]


def report(out_dir):
    models = sorted(d for d in os.listdir(out_dir) if os.path.isdir(os.path.join(out_dir, d)))
    h = ["<html><head><meta charset='utf-8'><title>remesh compare</title><style>",
         "body{font-family:sans-serif;margin:16px;background:#f4f4f2}table{border-collapse:collapse;margin:8px 0}",
         "td,th{border:1px solid #ccc;padding:3px 8px;text-align:right;font-size:13px}th{background:#e6e6e2}",
         "td.l{text-align:left}tr.pick{background:#d8f0d0}.g{display:flex;flex-wrap:wrap;gap:6px}",
         ".c{background:#fff;padding:4px;border:1px solid #ccc}.c img{width:260px;display:block}",
         ".c.pick{border:3px solid #3a3}.c b{font-size:13px}</style></head><body>",
         "<h2>Remesh pipelines compared</h2><p>error = distance to the repaired original, 99 % of the surface "
         "within, as % of the model's size. flat = share of the surface in big flat pieces. "
         "Green = pick (fewest triangles with error and flatness close to the best).</p>"]
    summary = []
    for m in models:
        mdir = os.path.join(out_dir, m)
        rows = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(mdir, "*.json")))]
        rows.sort(key=lambda r: (ALL.index(r.get("base", r["pipeline"])) if r.get("base", r["pipeline"]) in ALL
                                 else 99, r["pipeline"]))
        if not rows:
            continue
        best = pick(rows)
        summary.append((m, best))
        h.append(f"<h3>{m} &nbsp; <small>(original {rows[0]['high_tris']:,} tris) - pick: {best}</small></h3>")
        h.append("<table><tr><th>pipeline</th><th>steps</th><th>tris</th><th>verts (glb)</th><th>error 99 %</th>"
                 "<th>mean</th><th>flat</th><th>time</th></tr>")
        for r in rows:
            cls = " class='pick'" if r["pipeline"] == best else ""
            old = "" if r.get("bake_version", 1) >= BAKE_VERSION else " <i>(older bake)</i>"
            h.append(f"<tr{cls}><td class='l'>{r['pipeline']}</td><td class='l'>{r['descr']}{old}</td><td>{r['tris']:,}</td>"
                     f"<td>{r.get('glb_verts', r['verts']):,}</td><td>{r['err99']:.2f} %</td>"
                     f"<td>{r['err_mean']:.3f} %</td><td>{r['flat']:.0f} %</td><td>{r.get('t_total', 0):.0f}s</td></tr>")
        h.append("</table><div class='g'>")
        if os.path.exists(os.path.join(mdir, "original_tex_045.png")):
            h.append(f"<div class='c'><b>original</b><img src='{m}/original_tex_045.png'>"
                     f"<img src='{m}/original_tex_225.png'></div>")
        for r in rows:
            p = r["pipeline"]
            cls = " pick" if p == best else ""
            imgs = "".join(f"<img src='{m}/{p}_{k}_{az}.png'>" for k in ("tex", "clay", "wire") for az in ("045", "225")
                           if os.path.exists(os.path.join(mdir, f"{p}_{k}_{az}.png")))
            h.append(f"<div class='c{cls}'><b>{p}</b> {r['tris']:,} tris{imgs}</div>")
        h.append("</div>")
    h.append("<h3>Picks</h3><table>" + "".join(f"<tr><td class='l'>{m}</td><td class='l'>{b}</td></tr>"
                                                 for m, b in summary) + "</table></body></html>")
    open(os.path.join(out_dir, "report.html"), "w", encoding="utf-8").write("\n".join(h))
    json.dump(dict(summary), open(os.path.join(out_dir, "picks.json"), "w"), indent=1)
    log(f"report: {os.path.join(out_dir, 'report.html')}")


def main():
    args = parse_args()
    if args.report:
        report(os.path.abspath(args.report))
        return
    files = bl.collect_inputs(args.inputs)
    files = [f for f in files if "remesh_compare" not in f]
    if not files:
        log("no .glb files found")
        return
    out_dir = None
    for f in files:
        out_dir = os.path.abspath(args.out) if args.out else os.path.join(os.path.dirname(f), "remesh_compare")
        for p in args.pipelines:
            try:
                run_one(f, p, args, out_dir)
            except Exception as ex:  # noqa: BLE001 - keep going with the next pipeline
                import traceback
                traceback.print_exc()
                log(f"FAILED {os.path.basename(f)} / {p}: {ex}")
            import gc
            gc.collect()
    report(out_dir)


if __name__ == "__main__":
    main()
