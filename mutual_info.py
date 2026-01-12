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

        ILOG2 = 1.0 / math.log(2.0)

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
                m += ab * math.log(term) * ILOG2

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

        self.histo2D.fill(0)

        pixel_count = 0
        for y in range(starty, endy):
            offset = width * y + startx
            for x in range(startx, endx):
                a = target[offset] >> self.k
                b = render[offset] >> self.k

                if a >= self.nbins or b >= self.nbins:
                    a = min(a, self.nbins - 1)
                    b = min(b, self.nbins - 1)

                idx = a + (b << self.s)

                self.histo2D[idx] += 2

                offset += 1
                pixel_count += 1

        if self.bweight != 0 and self.bweight != 1:
            self.histo2D[: self.nbins] //= self.bweight
        elif self.bweight == 0:
            self.histo2D[: self.nbins] = 0
