"""Shared helpers for the paper's figure scripts: where the data is, where the figure goes, and the geometry
routines more than one figure needs.
"""
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
DATA_ROOT = REPO / "data/figure_data"
OUT_DIR = REPO / "figures/output"


def add_common_args(parser, default_name):
    """--data-root and --out, the two arguments every figure script takes."""
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT,
                        help="folder holding the figure data (default: data/figure_data)")
    parser.add_argument("--out", type=Path, default=OUT_DIR / default_name,
                        help=f"output file (default: figures/output/{default_name})")
    parser.add_argument("--dpi", type=int, default=300)
    return parser


def save(fig, path, dpi=300, **kwargs):
    """Write the figure, cropped to its contents unless the caller says otherwise."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    kwargs.setdefault("bbox_inches", "tight")
    fig.savefig(path, dpi=dpi, **kwargs)
    print(f"Saved {path}")


def structure_png(data_root, name):
    """The render render_structures.py writes for a panel, or None if it has not been made."""
    p = Path(data_root) / "structures" / name
    return p if p.exists() else None


def show(fig, dpi=60):
    """Display a figure in a notebook as a PNG of its own, so the stored output stays small."""
    from io import BytesIO

    from IPython.display import Image, display

    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight")
    display(Image(data=buf.getvalue()))
    import matplotlib.pyplot as plt

    plt.close(fig)


def superpose(X, ref):
    """Kabsch-superpose every frame of X (n, L, 3) on ref (L, 3)."""
    Xc, rc = X - X.mean(1, keepdims=True), ref - ref.mean(0)
    U, _, Vt = np.linalg.svd(np.einsum("nli,lj->nij", Xc, rc))
    D = np.ones((len(X), 3))
    D[:, -1] = np.sign(np.linalg.det(U @ Vt))
    R = np.einsum("nij,nj,njk->nik", U, D, Vt)
    return np.einsum("nli,nij->nlj", Xc, R) + ref.mean(0)


def dihedral(p0, p1, p2, p3):
    """Dihedral angles (rad) of the points p0-p3, arrays (..., 3)."""
    b0, b1, b2 = p0 - p1, p2 - p1, p3 - p2
    b1 = b1 / np.linalg.norm(b1, axis=-1, keepdims=True)
    v = b0 - (b0 * b1).sum(-1, keepdims=True) * b1
    w = b2 - (b2 * b1).sum(-1, keepdims=True) * b1
    return np.arctan2((np.cross(b1, v) * w).sum(-1), (v * w).sum(-1))


def phi_psi(xyz, n, ca, c):
    """phi and psi (rad) of residues 1..L-2 for frames xyz (frames, atoms, 3), backbone atom indices n, ca, c."""
    N, CA, C = xyz[:, n], xyz[:, ca], xyz[:, c]
    phi = dihedral(C[:, :-2], N[:, 1:-1], CA[:, 1:-1], C[:, 1:-1])
    psi = dihedral(N[:, 1:-1], CA[:, 1:-1], C[:, 1:-1], N[:, 2:])
    return phi.ravel(), psi.ravel()


def tight_box(ax, fig, renderer):
    """[[x0, y0], [x1, y1]] of an axes with its ticks, labels and texts, in figure fraction."""
    return fig.transFigure.inverted().transform(ax.get_tightbbox(renderer))
