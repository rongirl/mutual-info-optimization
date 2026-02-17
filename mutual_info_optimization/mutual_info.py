import numpy as np
from numba import jit

from mutual_info_optimization.intrinsics import Intrinsics


@jit(nopython=True, fastmath=False, cache=True)
def compute_mutual_info(histoA, histoB, histo2D, nbins):
    n = np.sum(histoB, dtype=np.float64)
    ILOG2 = 1.0 / np.log(2.0)

    m = 0.0
    if n == 0:
        return 0.0

    for y in range(nbins):
        b = float(histoB[y])
        if b == 0:
            continue

        for x in range(nbins):
            ab = float(histo2D[x + nbins * y])
            if ab == 0:
                continue

            a = float(histoA[x])
            term = (n * ab) / (a * b)
            m += ab * np.log(term) * ILOG2
    return m / n


@jit(nopython=True, fastmath=True, cache=True)
def compute_histogram(histo2D, target_roi, render_roi, nbins, k, bweight):
    histo2D.fill(0)
    a_bins = (target_roi.astype(np.int64) >> k).astype(np.uint32)
    b_bins = (render_roi.astype(np.int64) >> k).astype(np.uint32)

    if np.any(a_bins >= nbins) or np.any(b_bins >= nbins):
        a_bins = np.clip(a_bins, 0, nbins - 1)
        b_bins = np.clip(b_bins, 0, nbins - 1)

    indices = a_bins + (b_bins * nbins)
    weights = np.full_like(indices, 2, dtype=np.int64)
    hist = np.bincount(indices, weights=weights, minlength=nbins * nbins)
    histo2D[:] = hist.astype(np.uint32)
    if bweight != 0 and bweight != 1:
        histo2D[:nbins] = histo2D[:nbins] // bweight
    elif bweight == 0:
        histo2D[:nbins] = 0


@jit(nopython=True, fastmath=True, cache=True)
def extract_roi(target, render, width, startx, endx, starty, endy):
    rows = np.arange(starty, endy)
    cols = np.arange(startx, endx)

    row_indices = np.repeat(rows, endx - startx) * width
    col_indices = np.tile(cols, endy - starty)
    indices = row_indices + col_indices

    target_roi = target[indices]
    render_roi = render[indices]

    return target_roi, render_roi


class MutualInfo:
    def __init__(self, nbins: int, intrinsics: Intrinsics, bweight: int = 1):
        self.bweight = bweight
        self.set_bins(nbins)
        self.intrinsics = intrinsics

    def set_bins(self, nbins: int) -> None:
        assert (nbins & (nbins - 1)) == 0, "nbins should be a power of two"
        self.nbins = nbins
        self.side = 256 // self.nbins

        temp_side = self.side
        self.k = 0
        while temp_side > 1:
            temp_side >>= 1
            self.k += 1

        temp_nbins = self.nbins
        self.s = 0
        while temp_nbins > 1:
            temp_nbins >>= 1
            self.s += 1

        self.histo2D = np.zeros(self.nbins * self.nbins, dtype=np.uint32)
        self.histoA = np.zeros(self.nbins, dtype=np.uint32)
        self.histoB = np.zeros(self.nbins, dtype=np.uint32)

    def info(
        self,
        target: np.ndarray,
        render: np.ndarray,
        startx: int = 0,
        endx: int = 0,
        starty: int = 0,
        endy: int = 0,
    ) -> float:

        self.histogram(target, render, startx, endx, starty, endy)
        self.histoA.fill(0)
        self.histoB.fill(0)

        hist_matrix = self.histo2D[: self.nbins * self.nbins].reshape(
            self.nbins, self.nbins
        )
        np.sum(hist_matrix, axis=0, out=self.histoA)
        np.sum(hist_matrix, axis=1, out=self.histoB)

        return compute_mutual_info(self.histoA, self.histoB, self.histo2D, self.nbins)

    def histogram(
        self,
        target: np.ndarray,
        render: np.ndarray,
        startx: int = 0,
        endx: int = 0,
        starty: int = 0,
        endy: int = 0,
    ) -> None:
        if endx == 0:
            endx = self.intrinsics.width
        if endy == 0:
            endy = self.intrinsics.height

        use_full_image = (
            startx == 0
            and endx == self.intrinsics.width
            and starty == 0
            and endy == self.intrinsics.height
        )

        if use_full_image:
            target_roi = target
            render_roi = render

        else:
            target_roi, render_roi = extract_roi(
                target, render, self.intrinsics.width, startx, endx, starty, endy
            )
        compute_histogram(
            self.histo2D, target_roi, render_roi, self.nbins, self.k, self.bweight
        )
