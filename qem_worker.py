"""
qem_worker.py - quadric edge-collapse decimation (MeshLab, via pymeshlab) for blender_lowpoly.py.

Runs in its own process: pymeshlab brings its own Qt / TBB libraries, which clash with Blender's inside one
process. blender_lowpoly.py starts it with Blender's own python.exe and TRELLIS.2\\_pylibs on PYTHONPATH.

Install pymeshlab once into that folder (Blender's Python, no admin rights needed):

  "C:\\Program Files\\Blender Foundation\\Blender 5.2\\5.2\\python\\bin\\python.exe" -m pip install
      --target C:\\Users\\mbalooch\\Desktop\\Myfiles\\TRELLIS.2\\_pylibs pymeshlab

Usage (blender_lowpoly.py does this):
  python qem_worker.py in.npz out_prefix --chain 80000 56000 40000 ...   one run down through the counts,
                                                                          writes out_prefix_<count>.npz
  python qem_worker.py in.npz out.npz --target 25000 [--weighted]        from the full mesh to one count;
                                                                          --weighted: vertex weights W in
                                                                          in.npz (higher = keep that spot)
in.npz: V (n x 3 float), T (m x 3 int)[, W (n float)]. out: V, T.
"""
import argparse
import sys

import numpy as np


def decimate(ms, target, weighted):
    ms.meshing_decimation_quadric_edge_collapse(
        targetfacenum=int(target), qualitythr=0.3, preserveboundary=False, preservenormal=True,
        preservetopology=False, optimalplacement=True, planarquadric=True, planarweight=0.001,
        autoclean=True, qualityweight=bool(weighted))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("inp")
    p.add_argument("out")
    p.add_argument("--chain", type=int, nargs="+")
    p.add_argument("--target", type=int)
    p.add_argument("--weighted", action="store_true")
    a = p.parse_args()
    import pymeshlab
    d = np.load(a.inp)
    V, T = np.asarray(d["V"], np.float64), np.asarray(d["T"], np.int32)
    W = np.asarray(d["W"], np.float64) if (a.weighted and "W" in d) else np.ones(len(V))
    ms = pymeshlab.MeshSet()
    ms.add_mesh(pymeshlab.Mesh(vertex_matrix=V, face_matrix=T, v_scalar_array=W))
    if a.chain:
        for n in sorted(a.chain, reverse=True):
            if ms.current_mesh().face_number() > n:
                decimate(ms, n, False)
            m = ms.current_mesh()
            np.savez(f"{a.out}_{n}.npz", V=m.vertex_matrix(), T=m.face_matrix())
            print(f"{n} {m.face_number()}", flush=True)
    else:
        decimate(ms, a.target, a.weighted)
        m = ms.current_mesh()
        np.savez(a.out, V=m.vertex_matrix(), T=m.face_matrix())
        print(f"{a.target} {m.face_number()}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
