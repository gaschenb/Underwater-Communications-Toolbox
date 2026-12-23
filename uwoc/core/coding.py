"""Forward error correction and chip equalisation for the photodiode link.

Codes work on hard decisions, so they sit on top of any fixed-length scheme:
  Reed-Solomon (255, k) over GF(256): corrects t = (255 - k) / 2 wrong bytes per codeword.
  Convolutional, constraint length 7, rate 1/2, generators (171, 133) octal, Viterbi decoding.
The coded bits go through a pseudo-random interleaver, so a burst of chip errors is spread over
the frame. Closed forms assume independent bit errors at the decoder input.

Equalisers work on the integrate-and-dump chip values and are fitted by regularised least squares
to the known preamble and training chips:
  FFE  linear filter over neighbouring chips
  DFE  the same plus feedback of the chips already decided
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

# =========================================================================== GF(256), x^8+x^4+x^3+x^2+1
_EXP = np.zeros(512, int)
_LOG = np.zeros(256, int)
_v = 1
for _i in range(255):
    _EXP[_i] = _v
    _LOG[_v] = _i
    _v <<= 1
    if _v & 256:
        _v ^= 0x11D
_EXP[255:510] = _EXP[:255]


def gf_mul(a, b):
    a, b = np.asarray(a, int), np.asarray(b, int)
    return np.where((a == 0) | (b == 0), 0, _EXP[_LOG[a] + _LOG[b]])


def _poly_eval(p, logx):
    """Polynomial with coefficients p (lowest order first) at alpha^logx (array)."""
    out = np.zeros(np.shape(logx), int)
    for i, c in enumerate(p):
        if c:
            out ^= _EXP[(_LOG[c] + i * np.asarray(logx)) % 255]
    return out


# =========================================================================== codes
class ReedSolomon:
    """Systematic RS(255, k), one codeword per row of bytes."""

    def __init__(self, k=223):
        self.n, self.k = 255, int(k)
        self.t = (self.n - self.k) // 2
        self.rate = self.k / self.n
        self.name = f"RS(255,{self.k})"
        self.block = 8 * self.k                              # information bits per codeword
        g = np.array([1])
        for i in range(2 * self.t):                          # generator, highest order first
            g = np.append(g, 0) ^ np.append(0, gf_mul(g, _EXP[i]))
        self.g = g

    def n_info(self, n):
        return max(1, int(np.ceil(n / self.block))) * self.block

    def encode(self, bits):
        m = np.packbits(np.asarray(bits, np.uint8)).reshape(-1, self.k).astype(int)
        r = np.concatenate([m, np.zeros((m.shape[0], 2 * self.t), int)], 1)
        for i in range(self.k):
            r[:, i + 1: i + 2 * self.t + 1] ^= gf_mul(r[:, i:i + 1], self.g[None, 1:])
        c = np.concatenate([m, r[:, self.k:]], 1).astype(np.uint8)
        return np.unpackbits(c, axis=1).ravel().astype(np.int8)

    def decode(self, bits):
        c = np.packbits(np.asarray(bits, np.uint8)).reshape(-1, self.n).astype(int)
        pw = np.arange(self.n - 1, -1, -1)                   # power of x of each byte
        S = np.stack([np.bitwise_xor.reduce(np.where(c == 0, 0, _EXP[(_LOG[c] + j * pw) % 255]), axis=1)
                      for j in range(2 * self.t)], 1)
        for row in np.nonzero(S.any(1))[0]:
            self._correct(c[row], S[row])
        return np.unpackbits(c[:, :self.k].astype(np.uint8), axis=1).ravel().astype(np.int8)

    def _correct(self, c, S):
        """Berlekamp-Massey, Chien search and Forney; leaves c alone when decoding fails."""
        T = 2 * self.t
        lam, B = np.zeros(T + 1, int), np.zeros(T + 1, int)
        lam[0] = B[0] = 1
        L, m, b = 0, 1, 1
        for r in range(T):
            d = int(S[r] ^ np.bitwise_xor.reduce(gf_mul(lam[1:L + 1], S[r - np.arange(1, L + 1)]))) if L else int(S[r])
            if d == 0:
                m += 1
                continue
            shifted = np.concatenate([np.zeros(m, int), B])[:T + 1]
            new = lam ^ gf_mul(_EXP[(_LOG[d] - _LOG[b]) % 255], shifted)
            if 2 * L <= r:
                L, B, b, m = r + 1 - L, lam, d, 1
            else:
                m += 1
            lam = new
        if L > self.t:
            return
        inv = (-np.arange(self.n)) % 255                     # alpha^-j for byte power j
        pos = np.nonzero(_poly_eval(lam[:L + 1], inv) == 0)[0]
        if pos.size != L:
            return
        om = np.zeros(T, int)
        for i in range(L + 1):
            om[i:] ^= gf_mul(lam[i], S[:T - i])
        der = np.where(np.arange(1, L + 1) % 2 == 1, lam[1:L + 1], 0)     # formal derivative
        num, den = _poly_eval(om, inv[pos]), _poly_eval(der, inv[pos])
        if np.any(den == 0):
            return
        # first root alpha^0: e = X * Omega(1/X) / Lambda'(1/X)
        e = np.where(num == 0, 0, _EXP[(_LOG[num] - _LOG[den] + pos) % 255])
        c[self.n - 1 - pos] ^= e

    def theory(self, p):
        """Bit error rate after decoding, bounded-distance decoder, independent input errors at rate p."""
        from scipy.stats import binom
        p = float(np.clip(p, 0, 0.5))
        if not p > 0:
            return 0.0
        ps = -np.expm1(8 * np.log1p(-p))
        i = np.arange(self.t + 1, self.n + 1)
        pso = np.sum(i / self.n * binom.pmf(i, self.n, ps))            # byte error rate at the output
        return float(min(p, pso * p / ps))                            # p / ps: share of wrong bits in a wrong byte


class Convolutional:
    """Rate 1/2, K = 7, generators (171, 133) octal, terminated with six zeros."""
    G = (0o171, 0o133)
    # information-bit weights of the paths at distance 10, 12, ... (odd distances do not occur)
    SPECTRUM = {10: 36, 12: 211, 14: 1404, 16: 11633, 18: 77433, 20: 502690, 22: 3322763}

    def __init__(self):
        self.name, self.rate, self.block = "Conv K=7, 1/2", 0.5, 1
        s = np.arange(64)
        par = np.array([bin(i).count("1") & 1 for i in range(128)])
        # state = last six input bits, newest in bit 5; register = (input << 6) | state
        self.out = np.array([[par[((u << 6) | s) & g] for g in self.G] for u in (0, 1)])   # (u, 2, state)
        # predecessors of state q: ((q << 1) & 63) + {0, 1}, input bit q >> 5
        self.pred = np.stack([(s << 1) & 63, ((s << 1) & 63) | 1])
        self.pout = np.stack([self.out[s >> 5, :, self.pred[j]] for j in (0, 1)])          # (2, state, 2)

    def n_info(self, n):
        return max(1, int(n))

    def encode(self, bits):
        u = np.concatenate([np.zeros(6, int), np.asarray(bits, int), np.zeros(6, int)])
        n = u.size - 6
        cols = []
        for g in self.G:
            v = np.zeros(n, int)
            for d in range(7):
                if (g >> (6 - d)) & 1:
                    v ^= u[6 - d: 6 - d + n]
            cols.append(v)
        return np.stack(cols, 1).ravel().astype(np.int8)

    def decode(self, bits):
        r = np.asarray(bits, int).reshape(-1, 2)
        M = np.full(64, 10 ** 6)
        M[0] = 0
        # branch metric table for the four received pairs
        bm = np.array([[(self.pout[..., 0] != a).astype(int) + (self.pout[..., 1] != b) for b in (0, 1)]
                       for a in (0, 1)])
        dec = np.zeros((r.shape[0], 64), np.int8)
        for t in range(r.shape[0]):
            c = M[self.pred] + bm[r[t, 0], r[t, 1]]
            w = c[1] < c[0]
            dec[t] = w
            M = np.where(w, c[1], c[0])
        out = np.zeros(r.shape[0], np.int8)
        q = 0
        for t in range(r.shape[0] - 1, -1, -1):
            out[t] = q >> 5
            q = ((q << 1) & 63) | dec[t, q]
        return out[:-6]

    def theory(self, p):
        """Union bound for hard decisions, capped at the uncoded rate."""
        from scipy.stats import binom
        p = float(np.clip(p, 0, 0.5))
        s = 0.0
        for d, w in self.SPECTRUM.items():
            s += w * (binom.sf(d // 2, d, p) + 0.5 * binom.pmf(d // 2, d, p))
        return float(min(p, s))


FEC = {"none": None, "RS(255,239)": lambda: ReedSolomon(239), "RS(255,223)": lambda: ReedSolomon(223),
       "RS(255,191)": lambda: ReedSolomon(191), "Conv K=7, 1/2": Convolutional}


@lru_cache(maxsize=None)
def make_fec(name):
    if name not in FEC:
        raise KeyError(f"unknown code {name!r}; choose from {', '.join(FEC)}")
    return FEC[name]() if FEC[name] else None


def interleaver(n, seed=1234):
    return np.random.default_rng(seed).permutation(n)


# =========================================================================== equaliser
EQUALIZERS = ("none", "FFE", "DFE")


class ChipEqualizer:
    """Least-squares chip equaliser. `known` are the drive levels (0..1) of the chips in y_known;
    outputs are in drive units. The DFE feeds back the nearest of `levels`."""

    def __init__(self, y_known, known, kind="FFE", taps=9, feedback=4, levels=None, ridge=1e-3):
        self.kind, self.half = kind, int(taps) // 2
        self.nfb = int(feedback) if kind == "DFE" else 0
        self.levels = np.unique(np.round(known, 6)) if levels is None else np.asarray(levels, float)
        self.mu, self.sd = float(np.mean(y_known)), float(np.std(y_known)) or 1.0
        X = self._forward(y_known)
        if self.nfb:
            d = np.concatenate([np.zeros(self.nfb), known])
            X = np.hstack([X] + [d[self.nfb - k: self.nfb - k + known.size, None] for k in range(1, self.nfb + 1)])
        s = slice(max(self.half, self.nfb), known.size - self.half)       # full context only
        A, b = X[s], known[s]
        R = A.T @ A + ridge * A.shape[0] * np.diag(np.r_[0.0, np.ones(A.shape[1] - 1)])
        self.w = np.linalg.solve(R, A.T @ b)
        self.mse = float(np.mean((A @ self.w - b) ** 2))

    def _forward(self, y):
        z = np.pad((np.asarray(y, float) - self.mu) / self.sd, self.half, mode="edge")
        n = len(y)
        return np.column_stack([np.ones(n)] + [z[k: k + n] for k in range(2 * self.half + 1)])

    def __call__(self, y, past=()):
        """Equalise a run of chips; `past` are the known chips sent just before it (DFE)."""
        nf = 2 * self.half + 2
        ff = self._forward(y) @ self.w[:nf]
        if not self.nfb:
            return ff
        fb, lv = self.w[nf:], self.levels
        h = [float(v) for v in list(past)[-self.nfb:][::-1]]
        h += [0.0] * (self.nfb - len(h))
        out = np.empty(len(ff))
        mid = 0.5 * (lv[1:] + lv[:-1])
        for i, v in enumerate(ff):
            v = v + sum(a * b for a, b in zip(fb, h))
            out[i] = v
            h = [float(lv[np.searchsorted(mid, v)])] + h[:-1]
        return out
