"""Photodiode links: link budget, chip statistics, closed-form BER and full waveform simulation.

Waveform simulation (one frame):
  chips (preamble m-sequence | training | payload) -> rectangular pulses at `sps` samples per chip
  -> LED first-order response -> optical power -> channel impulse response (ballistic tap +
  scattered tail) -> turbulence and pointing fading -> + background light -> photodetector
  (Poisson shot noise, gain and excess noise, amplifier noise) -> receiver Butterworth filter
  -> preamble correlation for timing -> integrate-and-dump per chip -> level calibration on the
  training chips -> scheme decision -> BER.
Closed form: per-chip Gaussian statistics of the two drive levels, with the intersymbol interference
of the sampled pulse response h_k (LED, channel and receiver filter, integrated over the chip window at
the timing the preamble correlation finds),
  y_n = i0 + (i1 - i0) Σ_k h_k x_{n-k}
The BER is averaged over random neighbouring chips x, because this interference is bounded and not
Gaussian. Equalisers use the MMSE solution for the same h_k. The result is
averaged over the turbulence and pointing fading distributions. With forward error correction on, the
chip rate goes up by 1/(code rate) and the closed form of the code is applied before the fading average,
i.e. each frame sees one fade.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

from . import coding, schemes as S
from .channel import gaussian_capture
from .devices import led_response, lowpass


def mseq(n=5, taps=(5, 3)):
    reg = [1] * n
    out = []
    for _ in range(2 ** n - 1):
        out.append(reg[-1])
        fb = reg[taps[0] - 1] ^ reg[taps[1] - 1]
        reg = [fb] + reg[:-1]
    return np.array(out, float)


PREAMBLE = np.concatenate([mseq(), mseq()])          # 62 chips, timing


def fec_of(sc, scheme):
    """Code in use, or None. Variable-length schemes lose symbol sync on an error, which shifts all
    later bits, so a block code behind them is useless and is switched off."""
    return coding.make_fec(sc.fec) if getattr(scheme, "fixed", True) else None


def line_rate(sc, scheme, bit_rate):
    """Coded bits per second for `bit_rate` information bits per second."""
    c = fec_of(sc, scheme)
    return bit_rate / c.rate if c else bit_rate


# =========================================================================== powers + noise
def _colours(sc, scheme):
    return list(sc.tx.rgb_nm) if scheme.channels == 3 else [sc.wavelength]


def received(sc, range_m=None, wavelength=None, ch=None):
    """Peak received optical power (x = 1), background power, and the channel."""
    lam = sc.wavelength if wavelength is None else wavelength
    ch = sc.channel(range_m, lam) if ch is None else ch
    T = sc.optics.optics_T * sc.optics.filter_T
    P1 = sc.tx.power_w * ch.gain * T
    Pb = sc.ambient.power(sc.water, lam, np.pi * (sc.optics.aperture_mm / 2000) ** 2,
                          np.radians(sc.optics.fov_deg), sc.optics.filter_nm, sc.optics.filter_T)
    return dict(P1=P1, P0=P1 * sc.tx.extinction, Pb=Pb, ch=ch, T=T, lam=lam)


PRE = 2                                              # precursor chips kept in the pulse response


@lru_cache(maxsize=4096)
def _pulse(lled, lrx, lch):
    """Chip-spaced pulse response and noise factor for log bandwidth-time products (see chip_pulse)."""
    from scipy.signal import butter, lfilter
    M = 32                                           # samples per chip
    f = np.exp([lled, lrx, lch])
    n = PRE + 4 + int(np.clip(np.ceil(1.5 / min(f)), 2, 80))
    x = np.zeros((n + 1) * M); x[:M] = 1.0
    for fc in (f[0], f[2]):                          # LED and channel: first order
        if fc < 0.45 * M:
            al = 1 - np.exp(-2 * np.pi * fc / M)
            x = lfilter([al], [1, al - 1], x)
    w = np.zeros(M); w[M // 8: M - M // 8] = 4 / (3 * M)      # integrate-and-dump window
    g = w
    if f[1] < 0.45 * M:
        c = butter(2, 2 * f[1] / M)
        x = lfilter(*c, x)
        g = np.convolve(lfilter(*c, np.r_[1.0, np.zeros(n * M - 1)]), w)
    nf = float(np.sum(g ** 2) * M)                   # noise variance relative to a full-chip integrator
    sync = np.convolve(x, np.ones(M) / M)[M - 1:]    # what the preamble correlation sees
    d = int(np.argmax(sync[: 2 * M]))
    y = np.convolve(np.r_[np.zeros(PRE * M), x], w[::-1])[M - 1:]
    h = y[d: d + n * M: M]
    return h, nf


def chip_pulse(sc, B, Tc):
    """Response h_k of the integrate-and-dump output to one chip (k = -PRE ... ) and the noise factor.
    `B` is the composite bandwidth, from which the channel's share is recovered."""
    inv = 1 / B ** 2 - 1 / sc.tx.bandwidth_hz ** 2 - 1 / sc.detector.bandwidth_hz ** 2
    bch = 1 / np.sqrt(inv) if inv > 1e-9 / B ** 2 else 1e15
    q = [round(float(np.log(np.clip(b * Tc, 5e-3, 1e3))), 2) for b in (sc.tx.bandwidth_hz, sc.detector.bandwidth_hz, bch)]
    return _pulse(*q)


@lru_cache(maxsize=4096)
def _history(h, duty, n=17, M=2):
    """Quantiles of Σ_{k≠0} h_k x_k for independent chips that are on with probability `duty`, or that
    take one of M equally likely levels."""
    x = np.random.default_rng(11).random((4000, len(h)))
    x = x < duty if M == 2 else np.floor(M * x) / (M - 1)
    return np.quantile(x @ np.array(h), (np.arange(n) + 0.5) / n)


def mmse_equalizer(h, duty, nv, kind, taps=9, feedback=4):
    """MMSE equaliser for pulse response h (main tap at PRE), chip variance duty (1 - duty) and white
    noise of variance nv, both relative to a unit drive step.
    Returns (gain on the wanted chip, residual interference variance, noise gain Σw²)."""
    m = taps // 2
    H = np.zeros((taps, taps + h.size - 1))              # y_{n+j} = Σ_i H[j, i] x_i
    for j in range(taps):
        H[j, j: j + h.size] = h[::-1]
    c = m + h.size - 1 - PRE                             # column of the wanted chip
    if kind == "DFE":
        H[:, c - feedback: c] = 0.0                      # past chips known (decisions assumed right)
    var = max(duty * (1 - duty), 1e-3)
    w = np.linalg.solve(var * H @ H.T + np.clip(nv, 1e-9, 1e6) * np.eye(taps), var * H[:, c])
    r = w @ H
    return float(r[c]), float(var * (np.sum(r ** 2) - r[c] ** 2)), float(w @ w)


def equalizer_of(sc, scheme):
    """Equaliser in use for this scheme: OFDM has its own per carrier, colour schemes have none, and a
    subcarrier has no discrete chip levels to feed back, so it gets the linear one."""
    if sc.equalizer == "none" or scheme.family in ("ofdm", "colour"):
        return "none"
    return "FFE" if scheme.family == "subcarrier" else sc.equalizer


def composite_bandwidth(sc, ch):
    inv = 1 / sc.tx.bandwidth_hz ** 2 + 1 / sc.detector.bandwidth_hz ** 2
    bch = ch.bandwidth_3db()
    if np.isfinite(bch):
        inv += 1 / bch ** 2
    return 1 / np.sqrt(inv)


def chip_stats(sc, scheme, bit_rate=None, range_m=None, fade=1.0, rx=None, B=None):
    """Integrate-and-dump chip statistics (mean photocurrent over a chip, A) for x = 0 and 1."""
    bit_rate = sc.bit_rate if bit_rate is None else bit_rate
    Tc = 1.0 / scheme.chip_rate(line_rate(sc, scheme, bit_rate))
    rx = received(sc, range_m) if rx is None else rx
    det, lam = sc.detector, rx["lam"]
    P1, P0, Pb = rx["P1"] * fade, rx["P0"] * fade, rx["Pb"]
    Bn = 1 / (2 * Tc)                                   # integrate-and-dump noise bandwidth
    i1, i0 = det.mean_current(P1 + Pb, lam), det.mean_current(P0 + Pb, lam)
    v1, v0 = det.noise_var(P1 + Pb, lam, Bn), det.noise_var(P0 + Pb, lam, Bn)
    B = composite_bandwidth(sc, rx["ch"]) if B is None else B
    d = scheme.duty
    eq = equalizer_of(sc, scheme)
    hist = None                                         # interference quantiles (units of the drive step)
    if scheme.family == "ofdm":
        # cyclic prefix + zero-forcing equaliser: no ISI, but noise enhancement <1/|H(f)|^2> over 0..Rc/2
        k = 1.0 / np.sqrt(1.0 + (0.5 / (Tc * B)) ** 2 / 3.0)
        isi, base = 0.0, 0.5 * (1 - k)
    else:
        h, nf = chip_pulse(sc, B, Tc)
        v1, v0 = v1 * nf, v0 * nf
        k, rest = float(h[PRE]), np.delete(h, PRE)
        base = d * float(np.sum(rest))                  # mean interference
        isi = float(np.sum(rest ** 2)) * d * (1 - d) * (i1 - i0) ** 2
        if eq != "none":
            k, r, g2 = mmse_equalizer(h, d, 0.5 * (v0 + v1) / max(i1 - i0, 1e-30) ** 2, eq, sc.eq_taps)
            v1, v0, isi, base = v1 * g2, v0 * g2, r * (i1 - i0) ** 2, 0.0
        elif scheme.family == "subcarrier":             # the chip filter only scales a sinusoid
            k, isi = float(abs(np.sum(h * np.exp(-2j * np.pi * scheme.cyc / scheme.n * np.arange(h.size))))), 0.0
        elif scheme.family in ("pulse", "level") and np.sum(np.abs(rest)) > 3e-3:
            M = getattr(scheme, "M", 2) if scheme.family == "level" else 2
            hist = _history(tuple(np.round(rest, 4)), round(d, 3), 17 if M == 2 else 101, M)
    from .constants import photon_energy
    r1 = det.qe * (P1 + Pb) / photon_energy(lam) + det.dark_rate()
    r0 = det.qe * (P0 + Pb) / photon_energy(lam) + det.dark_rate()
    n1 = float(r1 * det.saturation(r1) * Tc) * k + float(r0 * det.saturation(r0) * Tc) * (1 - k)
    n0 = float(r0 * det.saturation(r0) * Tc)
    m0 = i0 + base * (i1 - i0)
    m1 = m0 + k * (i1 - i0)
    colours = None
    if scheme.channels == 3:                       # one filtered detector per LED colour
        from types import SimpleNamespace
        mono = SimpleNamespace(fixed=scheme.fixed, family=scheme.family, duty=scheme.duty, channels=1, chip_rate=scheme.chip_rate)
        colours = []
        for lam_c in sc.tx.rgb_nm:
            stc = chip_stats(sc, mono, bit_rate, range_m, fade, rx=received(sc, range_m, wavelength=lam_c))
            colours.append((stc["m0"], stc["s0"], stc["m1"], stc["s1"]))
    return dict(colours=colours, m0=float(m0), m1=float(m1), s0=float(np.sqrt(v0 + isi)), s1=float(np.sqrt(v1 + isi)),
                n0=n0, n1=n1, Tc=Tc, kappa=k, B=B, P1=P1, Pb=Pb, i_bg=float(det.mean_current(Pb, lam)),
                shot1=float(det.noise_var(P1 + Pb, lam, Bn) - det.noise_density ** 2 * Bn),
                thermal=float(det.noise_density ** 2 * Bn),
                bg_shot=float(det.noise_var(Pb, lam, Bn) - det.noise_var(0.0, lam, Bn)),
                dark_shot=float(det.noise_var(0.0, lam, Bn) - det.noise_density ** 2 * Bn), isi=float(isi),
                i0=float(i0), i1=float(i1), v0=float(v0), v1=float(v1), hist=hist)


def chip_ber(sc, scheme, st):
    """BER from chip statistics, after decoding when the scenario has a code."""
    p = raw_ber(sc, scheme, st)
    c = fec_of(sc, scheme)
    return c.theory(p) if c and np.isfinite(p) else p


def raw_ber(sc, scheme, st):
    """BER before decoding: exact Poisson counting for SiPM / PMT when the scheme supports it,
    otherwise the Gaussian closed form."""
    if sc.detector.counting and st["n1"] < 3000:
        v = scheme.theory_counts(st["n0"], st["n1"])
        if v is not None:
            return float(v)
    if st.get("colours") is not None and hasattr(scheme, "theory_colour"):
        return scheme.theory_colour(st["colours"])
    if st.get("hist") is not None:
        # average over the neighbouring chips: the worst '0' neighbourhoods go with the worst '1'
        # neighbourhoods, which keeps the decision threshold in the middle of the eye
        s0, s1, A = np.sqrt(st["v0"]), np.sqrt(st["v1"]), max(st["i1"] - st["i0"], 1e-30)
        if scheme.family == "level":
            return scheme.theory_isi(st["i0"] / A, s0 / A, s1 / A, st["kappa"], st["hist"])
        p = [scheme.theory(st["i0"] + A * a, s0, st["i0"] + A * (st["kappa"] + b), s1)
             for a, b in zip(st["hist"], st["hist"][::-1])]
        return float(np.mean(p)) if p[0] is not None else np.nan
    v = scheme.theory(st["m0"], st["s0"], st["m1"], st["s1"])
    return float(v) if v is not None else np.nan


def fading_samples(sc, n=64, range_m=None, seed=3):
    """Relative gain samples combining turbulence (stratified quantiles) and pointing jitter."""
    rng = np.random.default_rng(seed)
    L = sc.range_m if range_m is None else range_m
    si = sc.turbulence.sigma_I2(sc.wavelength, L, sc.optics.aperture_mm / 1e3)
    h = sc.turbulence.draw(n, si) if sc.turbulence.model != "none" else np.ones(n)
    if sc.pointing.jitter_m > 0:
        m = h.size
        r = np.hypot(sc.pointing.offset_m + sc.pointing.jitter_m * rng.standard_normal(m),
                     sc.pointing.jitter_m * rng.standard_normal(m))
        h = h * pointing_ratio(sc, r, L)
    return h


def pointing_ratio(sc, r, L=None):
    L = sc.range_m if L is None else L
    th = np.radians(sc.tx.divergence_deg)
    g, _ = gaussian_capture(L, th, sc.tx.waist_mm / 1e3, sc.optics.aperture_mm / 2000, r)
    g0, _ = gaussian_capture(L, th, sc.tx.waist_mm / 1e3, sc.optics.aperture_mm / 2000, sc.pointing.offset_m)
    return g / max(float(g0), 1e-300)


def ber_theory(sc, scheme, bit_rate=None, range_m=None, rx=None, faded=True):
    """Closed-form BER (averaged over fading when turbulence / jitter are on)."""
    rx = received(sc, range_m) if rx is None else rx
    B = composite_bandwidth(sc, rx["ch"])
    if faded and (sc.turbulence.model != "none" or sc.pointing.jitter_m > 0):
        hs = fading_samples(sc, 64, range_m)
        vals = []
        for h in hs:
            st = chip_stats(sc, scheme, bit_rate, range_m, fade=h, rx=rx, B=B)
            vals.append(chip_ber(sc, scheme, st))
        return float(np.mean(vals))
    return chip_ber(sc, scheme, chip_stats(sc, scheme, bit_rate, range_m, rx=rx, B=B))


def link_budget(sc, scheme=None, bit_rate=None, target_ber=1e-6):
    scheme = S.make(sc.scheme) if scheme is None else scheme
    rx = received(sc)
    ch = rx["ch"]
    th = np.radians(sc.tx.divergence_deg)
    geo, _ = gaussian_capture(sc.range_m, th, sc.tx.waist_mm / 1e3, sc.optics.aperture_mm / 2000,
                              sc.pointing.offset_m)
    lam = sc.wavelength
    c = float(sc.water.c(lam))
    db = lambda x: 10 * np.log10(max(float(x), 1e-300))
    Pt = sc.tx.power_w
    st = chip_stats(sc, scheme, bit_rate, rx=rx)
    q = (st["m1"] - st["m0"]) / (st["s0"] + st["s1"])
    si = sc.turbulence.sigma_I2(lam, sc.range_m, sc.optics.aperture_mm / 1e3)
    terms = [
        ("Tx peak power", db(Pt * 1e3)),
        ("Geometric loss", db(geo)),
        ("Beam attenuation e^{-cL}", db(np.exp(-c * sc.range_m))),
        ("Scattered light recovered", db(ch.gain / max(ch.gain_ballistic, 1e-300)) if ch.gain_ballistic > 0 else 0.0),
        ("Receiver optics + filter", db(rx["T"])),
    ]
    Pr = rx["P1"]
    out = dict(terms=terms, Pr_dBm=db(Pr * 1e3), Pavg_dBm=db(Pr * scheme.duty * 1e3), Pb_dBm=db(rx["Pb"] * 1e3),
               Q=q, snr_db=20 * np.log10(max(q, 1e-12)), ber=ber_theory(sc, scheme, bit_rate, rx=rx),
               ber_nofade=ber_theory(sc, scheme, bit_rate, rx=rx, faded=False), stats=st, si=si,
               gain=ch.gain, ballistic=ch.gain_ballistic, scattered=ch.gain_scattered, c=c,
               attenuation_lengths=c * sc.range_m, rms_delay=ch.rms_delay, B_channel=ch.bandwidth_3db(),
               kappa=st["kappa"], ber_raw=raw_ber(sc, scheme, st),
               chip_rate=scheme.chip_rate(line_rate(sc, scheme, sc.bit_rate if bit_rate is None else bit_rate)))
    return out


def required_power_dbm(sc, scheme, target=1e-6, bit_rate=None):
    """Peak received power needed for the target BER (bisection on a power scale)."""
    rx0 = received(sc)
    lo, hi = -40.0, 40.0             # dB relative to current
    B = composite_bandwidth(sc, rx0["ch"])

    def ber_at(dbr):
        rx = dict(rx0, P1=rx0["P1"] * 10 ** (dbr / 10), P0=rx0["P0"] * 10 ** (dbr / 10))
        return chip_ber(sc, scheme, chip_stats(sc, scheme, bit_rate, rx=rx, B=B))
    if ber_at(hi) > target:
        return np.inf
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if ber_at(mid) > target:
            lo = mid
        else:
            hi = mid
    return 10 * np.log10(rx0["P1"] * 1e3) + hi


# =========================================================================== waveform simulation
@dataclass
class PDRun:
    scheme: object
    fs: float
    sps: int
    chip_rate: float
    t: np.ndarray                     # sample times (s)
    drive: np.ndarray                 # normalised drive (after LED response), (n,) or (n, 3)
    p_rx: np.ndarray                  # noiseless received optical power incl. background (W)
    i_rx: np.ndarray                  # detector output current (A), noisy, before receiver filter
    i_f: np.ndarray                   # after receiver filter (A)
    fade: np.ndarray
    offset: int                       # timing offset (samples)
    n_pre: int
    n_train: int
    y: np.ndarray                     # chip statistics (payload)
    y_train: np.ndarray
    train_labels: np.ndarray
    cal: dict
    tx_bits: np.ndarray
    rx_bits: np.ndarray
    tx_syms: np.ndarray
    rx_syms: np.ndarray
    errors: float
    n_bits: int
    extra: dict = field(default_factory=dict)
    info: dict = field(default_factory=dict)
    errors_out: float | None = None   # information bit errors after decoding (None: no code)
    n_info: int = 0

    @property
    def ber(self):
        """BER of the bits on the channel (before decoding)."""
        return self.errors / max(self.n_bits, 1)

    @property
    def ber_out(self):
        """Information BER: after decoding when a code is used, else the channel BER."""
        return self.ber if self.errors_out is None else self.errors_out / max(self.n_info, 1)

    def eye(self, span_chips=2, max_traces=300):
        """Folded traces of the filtered waveform, span_chips chips long (payload region)."""
        x = self.i_f if self.i_f.ndim == 1 else self.i_f.sum(1)
        L = span_chips * self.sps
        start = self.offset + (self.n_pre + self.n_train) * self.sps
        n = min((x.size - start - L) // self.sps, max_traces)
        if n <= 0:
            return np.zeros((0, L + 1)), np.arange(L + 1) / self.sps
        idx = start + np.arange(n)[:, None] * self.sps + np.arange(L + 1)[None, :] - self.sps // 2
        idx = np.clip(idx, 0, x.size - 1)
        return x[idx], (np.arange(L + 1) - self.sps // 2) / self.sps

    def q_factor(self):
        c = self.cal
        if "m1" in c and "s0" in c:
            return (c["m1"] - c["m0"]) / (c["s0"] + c["s1"])
        return np.nan


def simulate(sc, scheme=None, n_bits=2000, sps=8, seed=0, bit_rate=None, ch=None):
    if scheme is None:
        scheme = S.make(sc.scheme)
    elif isinstance(scheme, str):
        scheme = S.make(scheme)
    rng = np.random.default_rng(seed)
    bit_rate = sc.bit_rate if bit_rate is None else bit_rate
    code = fec_of(sc, scheme)
    Rc = scheme.chip_rate(line_rate(sc, scheme, bit_rate))
    fs = sps * Rc
    dt = 1 / fs
    if code is None:
        bits = rng.integers(0, 2, scheme.n_bits(n_bits)).astype(np.int8)
    else:
        info_bits = rng.integers(0, 2, code.n_info(n_bits)).astype(np.int8)
        coded = code.encode(info_bits)
        perm = coding.interleaver(coded.size)
        fill = scheme.n_bits(coded.size + scheme.k - 1) - coded.size       # up to a whole symbol
        bits = np.concatenate([coded[perm], rng.integers(0, 2, fill).astype(np.int8)])
    chips, syms = scheme.encode(bits)
    tr, labels = scheme.training()
    nch = scheme.channels
    # preamble: white flashes for CSK (1/3 per colour keeps the total power of a CSK symbol)
    pre = PREAMBLE if nch == 1 else np.repeat(PREAMBLE[:, None], 3, 1) / 3
    guard = np.zeros((16,) + ((3,) if nch == 3 else ()))
    seq = np.concatenate([guard, pre, tr, chips, guard])
    x = np.repeat(seq, sps, axis=0)
    x = led_response(x, sc.tx.bandwidth_hz, fs)
    lams = _colours(sc, scheme)
    n = x.shape[0]
    # fading (shared by colours)
    si = sc.turbulence.sigma_I2(sc.wavelength, sc.range_m, sc.optics.aperture_mm / 1e3)
    fade = sc.turbulence.sample(n, dt, si, rng) if sc.turbulence.model != "none" else np.ones(n)
    if sc.pointing.jitter_m > 0:
        fade = fade * pointing_ratio(sc, sc.pointing.sample(n, dt, rng))
    from scipy.signal import fftconvolve
    cols_p, cols_i, cols_f = [], [], []
    info = {}
    for j, lam in enumerate(lams):
        chj = sc.channel(wavelength=lam) if (ch is None or nch == 3) else ch
        rx = received(sc, wavelength=lam, ch=chj)
        xj = x if nch == 1 else x[:, j]
        P = sc.tx.drive(xj) * rx["T"]
        k = chj.kernel(dt)
        Pr = fftconvolve(P, k)[:n] if k.size > 1 else P * k[0]
        Pr = Pr * fade + rx["Pb"]
        i = sc.detector.detect(Pr, dt, lam, rng)
        f = lowpass(i, sc.detector.bandwidth_hz, fs)
        cols_p.append(Pr); cols_i.append(i); cols_f.append(f)
        if j == 0:
            info.update(gain=chj.gain, ballistic=chj.gain_ballistic, scattered=chj.gain_scattered,
                        kernel_len=k.size, Pb=rx["Pb"], P1=sc.tx.power_w * chj.gain * rx["T"],
                        rms_delay=chj.rms_delay)
    stack = (lambda L: L[0]) if nch == 1 else (lambda L: np.stack(L, 1))
    p_rx, i_rx, i_f = stack(cols_p), stack(cols_i), stack(cols_f)
    # timing: correlate the (colour-summed) filtered signal with the preamble
    sig = i_f if nch == 1 else i_f.sum(1)
    tmpl = np.repeat(PREAMBLE - PREAMBLE.mean(), sps)
    g0 = guard.shape[0] * sps
    search = np.arange(0, min(8 * sps + 4 * max(info.get("kernel_len", 1), 1), n - g0 - tmpl.size - 1))
    seg = np.array([np.dot(sig[g0 + s: g0 + s + tmpl.size], tmpl) for s in search])
    off = int(search[np.argmax(seg)]) if search.size else 0
    # integrate and dump (central 3/4 of each chip)
    a, b = sps // 8, sps - sps // 8
    def chipify(start_chip, count):
        st = g0 + off + start_chip * sps
        idx = st + np.arange(count)[:, None] * sps + np.arange(a, b)[None, :]
        idx = np.clip(idx, 0, n - 1)
        return i_f[idx].mean(1)
    npre, ntr = pre.shape[0], tr.shape[0]
    y_tr = chipify(npre, ntr)
    y = chipify(npre + ntr, chips.shape[0])
    eq = None
    kind = equalizer_of(sc, scheme)
    if kind != "none":
        known = np.concatenate([pre, tr])
        eq = coding.ChipEqualizer(chipify(0, npre + ntr), known, kind, sc.eq_taps)
        z = eq(chipify(0, npre + ntr + chips.size), past=())
        lo, hi = (float(np.mean(y_tr[tr == v])) if np.any(tr == v) else d for v, d in ((0.0, 0.0), (1.0, 1.0)))
        z = lo + z * (hi - lo)                                               # back to current units
        y_tr, y = z[npre: npre + ntr], z[npre + ntr:]
        info.update(equalizer=kind, eq_weights=eq.w, eq_mse=eq.mse)
    cal = scheme.calibrate(y_tr, labels)
    rs, rb, extra = scheme.decode(y, cal, n_sym=len(syms))
    e, nb = scheme.ber(syms, bits, rs, rb)
    e_out, n_info = None, 0
    if code is not None:
        d = np.zeros(coded.size, np.int8)
        d[perm] = rb[: coded.size]
        e_out, n_info = int(np.sum(code.decode(d) != info_bits)), info_bits.size
        info.update(fec=code.name, code_rate=code.rate)
    t = np.arange(n) * dt
    info.update(si=si, bit_rate=bit_rate, avg_power_tx=float(np.mean(sc.tx.drive(chips))) if nch == 1 else
                sc.tx.power_w / 3, duty=scheme.duty)
    return PDRun(scheme, fs, sps, Rc, t, x, p_rx, i_rx, i_f, fade, off + g0, npre, ntr, y, y_tr, labels, cal,
                 bits, rb, syms, rs, e, nb, extra, info, e_out, n_info)


def monte_carlo_ber(sc, scheme, ranges=None, powers_db=None, n_bits=4000, sps=4, seed=0, progress=None,
                    ctx=None, bit_rate=None):
    """Waveform Monte Carlo BER (after decoding, if a code is on) at several ranges (or Tx power offsets in dB)."""
    out = []
    xs = ranges if ranges is not None else powers_db
    for i, v in enumerate(xs):
        if ctx is not None:
            ctx.check()
        s2 = sc.copy(range_m=float(v)) if ranges is not None else sc.copy()
        if powers_db is not None:
            s2.tx.power_w = sc.tx.power_w * 10 ** (v / 10)
        r = simulate(s2, scheme, n_bits=n_bits, sps=sps, seed=seed + i, bit_rate=bit_rate)
        out.append(r.ber_out)
        if progress is not None:
            progress(i + 1, len(xs))
    return np.array(out)


def ber_vs_range(sc, scheme, ranges, bit_rate=None, faded=True):
    out = []
    for L in ranges:
        rx = received(sc, L)
        out.append(ber_theory(sc, scheme, bit_rate, L, rx=rx, faded=faded))
    return np.array(out)


def max_rate_vs_range(sc, scheme, ranges, target=1e-6, rates=None):
    """Largest bit rate (on a log grid) meeting the target BER at each range (closed form).

    Chip rates above 3x the composite 3 dB bandwidth are not considered: beyond that the closed form
    drifts away from the waveform simulation, by orders of magnitude for some schemes."""
    rates = np.geomspace(1e3, 1e10, 57) if rates is None else rates
    out = []
    for L in ranges:
        rx = received(sc, L)
        B = composite_bandwidth(sc, rx["ch"])
        best = 0.0
        for R in rates:
            if scheme.chip_rate(line_rate(sc, scheme, R)) > 3 * B:
                break
            if chip_ber(sc, scheme, chip_stats(sc, scheme, R, L, rx=rx, B=B)) <= target:
                best = R
            elif best > 0:
                break
        out.append(best)
    return np.array(out)


def max_range(sc, scheme, target=1e-6, bit_rate=None, lo=0.5, hi=500.0):
    f = lambda L: ber_theory(sc, scheme, bit_rate, L, faded=False) - target
    if f(lo) > 0:
        return 0.0
    if f(hi) < 0:
        return hi
    for _ in range(40):
        m = np.sqrt(lo * hi)
        if f(m) > 0:
            hi = m
        else:
            lo = m
    return float(lo)
