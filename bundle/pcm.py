"""Compare equal-duration shared-cache C1 outputs using 16-bit PCM sample units."""

import math
import sys
import wave
from array import array
from pathlib import Path


def pcm(tag, i):
    with wave.open(str(Path(sys.argv[1]) / "shared" / tag / "first" / f"{i:02d}.wav"), "rb") as w:
        assert w.getparams()[:3] == (1, 2, 24000)
        x = array("h", w.readframes(w.getnframes()))
        if sys.byteorder != "little":
            x.byteswap()
        return x


for tag in ["sampler", "layout", "head"]:
    error = signal = n = peak = 0
    individual = []
    for i in range(1, 33):
        a = pcm("base", i)
        b = pcm(tag, i)
        delta = [u - v for u, v in zip(a, b, strict=True)]
        peak = max(peak, max(map(abs, delta)))
        e = sum(v * v for v in delta)
        s = sum(v * v for v in a)
        individual.append(10 * math.log10(s / e) if e else math.inf)
        signal += s
        error += e
        n += len(a)
    print(
        tag,
        "samples",
        n,
        "max abs",
        peak,
        "error RMS",
        round(math.sqrt(error / n), 4),
        "pooled signal / error dB",
        round(10 * math.log10(signal / error), 2) if error else math.inf,
        "min per-prompt dB",
        round(min(individual), 2),
    )
