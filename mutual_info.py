import math

import cv2
import numpy as np


class MutualInfo:
    def __init__(self, nbins: int, bweight: int = 1):
        self.bweight = bweight
        self.set_bins(nbins)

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
        width: int,
        height: int,
        target: np.ndarray,
        render: np.ndarray,
        startx: int = 0,
        endx: int = 0,
        starty: int = 0,
        endy: int = 0,
    ) -> float:

        self.histogram(width, height, target, render, startx, endx, starty, endy)

        self.histoA.fill(0)
        self.histoB.fill(0)

        n = 0.0
        i = 0
        for y in range(self.nbins):
            b = 0
            for x in range(self.nbins):
                ab = int(self.histo2D[i])
                i += 1
                self.histoA[x] += ab
                b += ab
            self.histoB[y] = b
            n += b
        ILOG2 = 1.0 / np.log(2.0)

        if n == 0:
            n = 1.0

        m = 0.0

        for y in range(self.nbins):
            b = float(self.histoB[y])
            if b == 0:
                continue

            for x in range(self.nbins):
                ab = float(self.histo2D[x + self.nbins * y])
                if ab == 0:
                    continue

                a = float(self.histoA[x])
                term = (n * ab) / (a * b)
                m += ab * np.log(term) * ILOG2

        m /= n
        return m

    def histogram(
            self,
            width: int,
            height: int,
            target: np.ndarray,
            render: np.ndarray,
            startx: int = 0,
            endx: int = 0,
            starty: int = 0,
            endy: int = 0,
    ) -> None:
        if endx == 0:
            endx = width
        if endy == 0:
            endy = height

        use_full_image = (startx == 0 and endx == width and
                          starty == 0 and endy == height)

        if use_full_image:
            target_roi = target
            render_roi = render
        else:
            rows = np.arange(starty, endy)
            cols = np.arange(startx, endx)

            row_indices = np.repeat(rows, endx - startx) * width
            col_indices = np.tile(cols, endy - starty)
            indices = row_indices + col_indices

            target_roi = target[indices]
            render_roi = render[indices]

        self.histo2D.fill(0)

        a_bins = (target_roi.astype(np.int64) >> self.k).astype(np.uint32)
        b_bins = (render_roi.astype(np.int64) >> self.k).astype(np.uint32)

        if np.any(a_bins >= self.nbins) or np.any(b_bins >= self.nbins):
            a_bins = np.clip(a_bins, 0, self.nbins - 1)
            b_bins = np.clip(b_bins, 0, self.nbins - 1)

        indices = a_bins + (b_bins * self.nbins)

        weights = np.full_like(indices, 2, dtype=np.uint32)
        hist = np.bincount(indices, weights=weights, minlength=self.nbins * self.nbins)

        self.histo2D = hist.astype(np.uint32)

        if self.bweight != 0 and self.bweight != 1:
            self.histo2D[:self.nbins] = self.histo2D[:self.nbins] // self.bweight
        elif self.bweight == 0:
            self.histo2D[:self.nbins] = 0