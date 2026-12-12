"""Trace anatomical outlines from the Allen CCFv3 annotation volume for S3 Fig C-D.

Nothing from the Allen Institute is reproduced: the script reads the factual label volume through
brainglobe-atlasapi (BSD-3) and writes the contour coordinates of the structure boundaries, which are
then drawn as the authors' own vector artwork by cr_ca1_figures.suppfig3_cd.

  Atlas    Allen Mouse Brain Common Coordinate Framework v3, 25 um (Wang et al. 2020, Cell 181:936)
  Access   brainglobe-atlasapi (Claudi et al. 2020, Brainrender; brainglobe.info)
  Output   ccf_outlines.npz in the output folder, in millimetres relative to bregma (AP negative = posterior,
           ML positive = right, DV positive = ventral from the top of the brain at bregma).

Usage: python -m cr_ca1_figures.suppfig3_outlines [--force]
"""
import pathlib
import sys

import numpy as np
from scipy.ndimage import binary_closing, binary_fill_holes, gaussian_filter, label
from skimage.measure import find_contours

from brainglobe_atlasapi import BrainGlobeAtlas

from cr_ca1_analysis import paths

# Bregma in CCFv3 voxel space. The CCF has no fiducial marks, so bregma is a registration choice;
# these are the values in common use (Allen CCFv3 / SHARP-Track convention) and the figure legend
# must state them, because every coordinate in the figure depends on them.
BREGMA_UM = dict(ap=5400.0, ml=5700.0, dv=440.0)

# Coronal planes to trace: the two reference points of the implant (Methods: shank 1 at AP -1.8,
# ML 1.1; shank 6 at AP -2.5, ML 1.8 from bregma).
CORONAL_AP_MM = [-1.8, -2.5]


def main():
    OUT = pathlib.Path(paths.output("ccf_outlines.npz"))
    if OUT.exists() and "--force" not in sys.argv:
        print(f"{OUT.name} kept (exists; --force writes it again)")
        return

    atlas = BrainGlobeAtlas("allen_mouse_25um", check_latest=False)
    ann = atlas.annotation                      # orientation 'asr': (AP, DV, ML)
    res = atlas.resolution[0] / 1000.0          # mm per voxel
    assert atlas.orientation == "asr", atlas.orientation

    def ids(acr):
        return [atlas.structures[acr]["id"]] + [
            atlas.structures[x]["id"] for x in atlas.get_structure_descendants(acr)
        ]

    ID = {k: ids(k) for k in ("root", "CA1", "CA3", "DG", "HPF")}

    PAD = 3

    def contours(mask, min_px=40, sigma=1.0, close=2):
        """All contours of a 2-D mask, largest first, as (row, col) voxel coordinates.

        The mask is padded first: structures that touch the edge of the volume (the brain does,
        mediolaterally) would otherwise yield open contour fragments instead of one closed outline.
        """
        if close:
            mask = binary_fill_holes(binary_closing(mask, np.ones((close, close))))
        mask = np.pad(mask, PAD)
        lab, n = label(mask)
        out = []
        for i in range(1, n + 1):
            part = lab == i
            if part.sum() < min_px:
                continue
            for c in find_contours(gaussian_filter(part.astype(float), sigma), 0.5):
                if len(c) >= 12:
                    out.append(c)
        return sorted(out, key=len, reverse=True)

    store = {"res_mm": res, "bregma_um": np.array([BREGMA_UM["ap"], BREGMA_UM["ml"], BREGMA_UM["dv"]])}

    # ---- Coronal planes: x = ML (mm right of bregma), y = DV (mm below bregma, positive down)
    for ap_mm in CORONAL_AP_MM:
        k = int(round((BREGMA_UM["ap"] - ap_mm * 1000.0) / atlas.resolution[0]))
        sl = ann[k, :, :]                                     # (DV, ML)
        tag = f"cor{ap_mm:+.2f}".replace(".", "p")
        for name, acr in [("brain", "root"), ("ca1", "CA1"), ("ca3", "CA3"), ("dg", "DG")]:
            cs = contours(np.isin(sl, ID[acr]), sigma=1.5 if name == "brain" else 1.0)
            for j, c in enumerate(cs):
                dv = ((c[:, 0] - PAD) * atlas.resolution[1] - BREGMA_UM["dv"]) / 1000.0
                ml = (BREGMA_UM["ml"] - (c[:, 1] - PAD) * atlas.resolution[2]) / 1000.0  # +ve = right
                store[f"{tag}_{name}_{j}"] = np.c_[ml, dv].astype(np.float32)
        store[f"{tag}_ap_mm"] = ap_mm
        print(f"coronal AP {ap_mm:+.2f} mm (plane {k}): "
              + ", ".join(f"{n}={sum(1 for key in store if key.startswith(f'{tag}_{n}_'))}"
                          for n in ("brain", "ca1", "ca3", "dg")))

    # ---- Dorsal (horizontal) projection: x = ML, y = AP. Project each structure through DV.
    # Hippocampal structures are projected only through the dorsal 3 mm, so that the ventral
    # hippocampus - which the probe never reaches - does not merge into the same silhouette.
    dv_dorsal = int(round((BREGMA_UM["dv"] + 3000.0) / atlas.resolution[1]))
    for name, acr, dmax in [("brain", "root", None), ("ca1", "CA1", dv_dorsal),
                            ("dg", "DG", dv_dorsal), ("hpf", "HPF", dv_dorsal)]:
        vol = np.isin(ann[:, :dmax, :] if dmax else ann, ID[acr])
        cs = contours(vol.any(axis=1), min_px=200, sigma=2.0 if name == "brain" else 1.5, close=3)
        if name == "brain":
            cs = cs[:1]                                       # outer silhouette only
        for j, c in enumerate(cs):
            ap = (BREGMA_UM["ap"] - (c[:, 0] - PAD) * atlas.resolution[0]) / 1000.0   # +ve = anterior
            ml = (BREGMA_UM["ml"] - (c[:, 1] - PAD) * atlas.resolution[2]) / 1000.0   # +ve = right
            store[f"dor_{name}_{j}"] = np.c_[ml, ap].astype(np.float32)
        print(f"dorsal {name}: {len(cs)} contour(s)"
              + ("" if dmax is None else f" (DV < 3.0 mm)"))

    np.savez_compressed(OUT, **store)
    print(f"\nwrote {OUT}  ({OUT.stat().st_size / 1024:.0f} kB, {len(store)} arrays)")
    print(f"atlas: {atlas.metadata['name']} v{atlas.metadata['version']} | {atlas.metadata['citation']}")


if __name__ == "__main__":
    main()
