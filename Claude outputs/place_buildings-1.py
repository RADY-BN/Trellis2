"""Put several finished buildings into ONE Blender scene, each where it stands in the real world.

Every result of mapgen_auto.py is in its own frame (X east, Y up, -Z north, origin = outline centre,
Y 0 = lowest ground at the walls); buildings\\<name>\\<name>.json says where that frame sits:
placement.origin_utm32 (E, N), ground_height_dhhn2016 and turn_deg_about_up ("rotate by -turn about up,
then move to origin"). This script does exactly that for each building, relative to one shared origin.
In Blender (Z up) that means: X east, Y north, Z height above the shared origin.

Run from the Automation folder (Blender 5.x; PowerShell needs & and the full path if blender is not on PATH):

    & "C:\\Program Files\\Blender Foundation\\Blender 5.2\\blender.exe" -P place_buildings.py -- 261916732 205640411 261916110 --guide
    blender -P place_buildings.py -- 261916732 205640411 261916110
    blender -P place_buildings.py -- way/261916732 way/205640411 way/261916110 --guide
    blender -b -P place_buildings.py -- 261916732 205640411 261916110 --save buildings\\abtsbrede.blend

    items       OSM ids (way/123 or 123), folder names under buildings\\, folder paths or .glb files;
                none = every building in buildings\\
    --full      the full model <name>.glb instead of <name>_lowpoly.glb
    --guide     also load the NRW mesh cut-out (buildings\\<name>\\work\\guide\\<name>_guide.glb) as wireframe on top, to check
                position and facing against the real building
    --origin E N [H]   world point (UTM32 metres, DHHN2016 height) that becomes Blender 0,0,0;
                default: the first building's origin and ground. Stored in the scene as custom properties.
    --buildings DIR    default: buildings\\ in the current folder (else next to this script)
    --save FILE.blend  save the scene (needed with -b)
"""
import json
import math
import sys
from pathlib import Path

import bpy


def log(*a):
    print(*a, flush=True)


def args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    a = {"items": [], "full": False, "guide": False, "origin": None, "buildings": None, "save": None}
    i = 0
    while i < len(argv):
        t = argv[i]
        if t == "--full":
            a["full"] = True
        elif t == "--guide":
            a["guide"] = True
        elif t == "--buildings":
            i += 1
            a["buildings"] = Path(argv[i])
        elif t == "--save":
            i += 1
            a["save"] = Path(argv[i])
        elif t == "--origin":
            vals = []
            while i + 1 < len(argv) and len(vals) < 3:
                try:
                    vals.append(float(argv[i + 1]))
                except ValueError:
                    break
                i += 1
            if len(vals) < 2:
                sys.exit("--origin needs E N [H]")
            a["origin"] = vals + [None] * (3 - len(vals))
        elif t in ("-h", "--help"):
            log(__doc__)
            sys.exit(0)
        elif t.startswith("--"):
            sys.exit(f"unknown option {t}")
        else:
            a["items"].append(t)
        i += 1
    return a


def buildings_dir(given):
    if given:
        return given
    for d in (Path.cwd() / "buildings", Path(__file__).resolve().parent / "buildings"):
        if d.is_dir():
            return d
    sys.exit("no buildings\\ folder here - run from the Automation folder or give --buildings DIR")


def resolve(item, bdir, full):
    """-> (name, folder, glb)"""
    p = Path(item)
    if p.suffix.lower() == ".glb" and p.is_file():
        name = p.stem[:-len("_lowpoly")] if p.stem.endswith("_lowpoly") else p.stem
        return name, p.parent, p
    if p.is_dir():
        folder = p
    elif (bdir / item).is_dir():
        folder = bdir / item
    else:
        oid = item.split("/")[-1]
        kind = item.split("/")[0] if "/" in item else "way"
        if not oid.isdigit():
            sys.exit(f"don't know what {item} is (OSM id, folder or .glb)")
        folder = None
        idx = bdir / "index.json"
        if idx.is_file():
            index = json.loads(idx.read_text(encoding="utf-8"))
            for k in (f"{kind}/{oid}", f"{kind}_{oid}", oid):
                if k in index and (bdir / str(index[k])).is_dir():
                    folder = bdir / str(index[k])
                    break
        if folder is None:
            hits = sorted(bdir.glob(f"{kind}_{oid}*"))
            hits = [h for h in hits if h.is_dir()]
            if not hits:
                sys.exit(f"{item}: no folder {kind}_{oid}_* in {bdir} (not generated yet?)")
            folder = hits[0]
    name = folder.name
    glb = folder / (f"{name}.glb" if full else f"{name}_lowpoly.glb")
    if not glb.is_file():
        other = folder / (f"{name}_lowpoly.glb" if full else f"{name}.glb")
        if other.is_file():
            log(f"  {name}: {glb.name} missing, using {other.name}")
            glb = other
        else:
            sys.exit(f"{name}: no {glb.name} in {folder}")
    return name, folder, glb


def find_placement(obj):
    if isinstance(obj, dict):
        if "origin_utm32" in obj:
            return obj
        for v in obj.values():
            r = find_placement(v)
            if r:
                return r
    elif isinstance(obj, list):
        for v in obj:
            r = find_placement(v)
            if r:
                return r
    return None


def guide_files(name, folder, ext):
    """the NRW cut-out lives in buildings\\<name>\\work\\guide (older layout: Automation\\work\\guide)"""
    return [folder / "work" / "guide" / f"{name}_guide{ext}", folder.parent.parent / "work" / "guide" / f"{name}_guide{ext}"]


def placement(name, folder, glb):
    for js in [folder / f"{name}.json", glb.with_suffix(".json")] + sorted(folder.glob("*.json")) + guide_files(name, folder, ".json"):
        if js.is_file():
            pl = find_placement(json.loads(js.read_text(encoding="utf-8")))
            if pl:
                e, n = pl["origin_utm32"][:2]
                h = pl.get("ground_height_dhhn2016")
                return {"E": float(e), "N": float(n), "H": None if h is None else float(h),
                        "turn": float(pl.get("turn_deg_about_up") or 0.0), "axes": pl.get("axes", "?"), "json": js}
    sys.exit(f"{name}: no json with placement.origin_utm32 in {folder}")


def import_glb(path, coll):
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(path))
    new = [o for o in bpy.data.objects if o not in before]
    for o in new:
        for c in list(o.users_collection):
            c.objects.unlink(o)
        coll.objects.link(o)
    return new


def bbox(objs):
    pts = [o.matrix_world @ v.co for o in objs if o.type == 'MESH' for v in o.data.vertices]
    if not pts:
        return None
    lo = [min(p[i] for p in pts) for i in range(3)]
    hi = [max(p[i] for p in pts) for i in range(3)]
    return lo, hi


def main():
    a = args()
    bdir = buildings_dir(a["buildings"])
    items = a["items"] or sorted(d.name for d in bdir.iterdir() if d.is_dir())
    jobs = []
    for it in items:
        name, folder, glb = resolve(it, bdir, a["full"])
        jobs.append((name, folder, glb, placement(name, folder, glb)))
    if not jobs:
        sys.exit("nothing to place")

    if a["origin"]:
        E0, N0, H0 = a["origin"]
        if H0 is None:
            H0 = jobs[0][3]["H"] or 0.0
    else:
        E0, N0, H0 = jobs[0][3]["E"], jobs[0][3]["N"], jobs[0][3]["H"] or 0.0
    sc = bpy.context.scene
    if not bpy.data.filepath:                       # fresh startup scene: its cube would sit at the origin
        cube = bpy.data.objects.get("Cube")
        if cube is not None and cube.type == 'MESH':
            bpy.data.objects.remove(cube, do_unlink=True)
    sc["origin_utm32"] = [E0, N0]
    sc["origin_height_dhhn2016"] = H0
    log(f"scene 0,0,0 = UTM32 {E0:.2f} E {N0:.2f} N, height {H0:.2f} m   (Blender X east, Y north, Z up)")

    top = bpy.data.collections.get("buildings") or bpy.data.collections.new("buildings")
    if top.name not in sc.collection.children:
        sc.collection.children.link(top)
    for name, folder, glb, pl in jobs:
        if pl["H"] is None:
            log(f"  WARNING {name}: no ground height in {pl['json'].name} - put on Z 0")
        coll = bpy.data.collections.new(name)
        top.children.link(coll)
        root = bpy.data.objects.new(name, None)
        root.empty_display_type = 'ARROWS'
        root.empty_display_size = 3
        coll.objects.link(root)
        parts = import_glb(glb, coll)
        meshes = [o for o in parts if o.type == 'MESH']
        for k, o in enumerate(meshes):
            o.name = f"{name}_mesh" if len(meshes) == 1 else f"{name}_mesh{k}"
        if a["guide"]:
            g = next((p for p in guide_files(name, folder, ".glb") if p.is_file()), guide_files(name, folder, ".glb")[0])
            if g.is_file():
                gparts = import_glb(g, coll)
                for o in gparts:
                    o.name = f"{name}_guide" if o.type == 'MESH' else o.name
                    if o.type == 'MESH':
                        o.display_type = 'WIRE'
                        o.hide_render = True
                parts += gparts
            else:
                log(f"  {name}: no guide {g}")
        for o in parts:
            if o.parent is None:
                o.parent = root
        root.location = (pl["E"] - E0, pl["N"] - N0, (pl["H"] or H0) - H0)
        root.rotation_euler = (0.0, 0.0, math.radians(-pl["turn"]))
        root["origin_utm32"] = [pl["E"], pl["N"]]
        root["ground_height_dhhn2016"] = pl["H"] if pl["H"] is not None else 0.0
        bpy.context.view_layer.update()
        bb = bbox([o for o in parts if not o.name.endswith("_guide")])
        size = "" if bb is None else "  size {:.1f} x {:.1f} x {:.1f} m".format(*(bb[1][i] - bb[0][i] for i in range(3)))
        log(f"  {name}: {glb.name}  at X {root.location.x:+.2f} Y {root.location.y:+.2f} Z {root.location.z:+.2f}"
            f"  turn {pl['turn']:.1f} deg{size}")
        if "east" not in str(pl["axes"]).lower():
            log(f"  WARNING {name}: axes = {pl['axes']!r} - expected 'x east, y up, -z north'")

    if a["save"]:
        bpy.ops.wm.save_as_mainfile(filepath=str(a["save"].resolve()))
        log(f"saved {a['save']}")
    elif bpy.app.background:
        log("(background run without --save: nothing kept)")


main()
