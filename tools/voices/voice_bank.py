#!/usr/bin/env python3
"""Measure the donated voices online, and pick a few for a character.

  python3 voice_bank.py measure OUT.json [--only NAME,NAME]   reads each clip into memory, saves only numbers
  python3 voice_bank.py pick LIST.json [--pitch low|mid|high] [--pace slow|mid|fast]
                                       [--tone even|mid|lively] [-n 5] [--all]

Voices: Kyutai's voice donations, CC0, https://huggingface.co/kyutai/tts-voices
The numbers can't tell age, accent, warmth or whether someone is a man or a woman. A person picks by ear.
Pace is a count of loudness bumps, about one per syllable: good for ranking voices, not an exact speed.
"""
import argparse
import concurrent.futures
import io
import json
import sys
import time
import urllib.request
import wave

import numpy as np

REPO = "kyutai/tts-voices"
LIST = f"https://huggingface.co/api/models/{REPO}/tree/main/voice-donations?limit=1000"
FILE = f"https://huggingface.co/{REPO}/resolve/main/"
STEP = 0.01                     # seconds between readings
LOW, HIGH = 60, 420             # Hz, the pitch range of adult and child speech
BANDS = {"low": (0, 115), "mid": (115, 165), "high": (165, 999)}    # Hz; fixed, because most donated voices are low
GROUPS = {"pitch": ("pitch_hz", ("low", "mid", "high")),
          "pace": ("bumps_per_s", ("slow", "mid", "fast")),
          "tone": ("pitch_spread_st", ("even", "mid", "lively"))}


class Unclear(ValueError):
    """The clip was read, but there isn't enough speech in it to measure."""


def frames(x, size, hop):
    n = 1 + max(0, (len(x) - size) // hop)
    return x[np.arange(size)[None, :] + hop * np.arange(n)[:, None]]


def pitch(x, rate):
    """Pitch of each voiced moment, by how well the sound repeats itself."""
    size = int(0.05 * rate)
    f = frames(x, size, int(STEP * rate))
    f = f - f.mean(axis=1, keepdims=True)
    win = np.hanning(size)
    n = 2 ** int(np.ceil(np.log2(2 * size)))
    ac = np.fft.irfft(np.abs(np.fft.rfft(f * win, n)) ** 2, n)[:, :size]
    wac = np.fft.irfft(np.abs(np.fft.rfft(win, n)) ** 2, n)[:size]
    power = ac[:, :1] + 1e-12
    norm = ac / power / (wac / wac[0] + 1e-3)
    a, b = int(rate / HIGH), int(rate / LOW)
    loud = np.sqrt((f ** 2).mean(axis=1))
    out = []
    for row, level in zip(norm, loud):
        if level < 0.1 * np.percentile(loud, 95):
            continue
        part = row[a:b]
        best = part.max()
        if best < 0.6:
            continue
        peaks = np.flatnonzero((part[1:-1] >= part[:-2]) & (part[1:-1] > part[2:]) & (part[1:-1] > 0.9 * best)) + 1
        if not len(peaks):
            continue
        k = peaks[0] + a        # the first strong repeat, so not half the true pitch
        y0, y1, y2 = row[k - 1:k + 2]
        d = y0 - 2 * y1 + y2
        out.append(rate / (k + (0.5 * (y0 - y2) / d if d else 0)))
    return np.array(out)


def pitch_again(x, rate):
    """The same pitch by a different route: the note whose overtones add up strongest."""
    f = frames(x, int(0.085 * rate), int(0.02 * rate))
    level = np.sqrt((f ** 2).mean(axis=1))
    f = f[level > np.percentile(level, 70)] * np.hanning(f.shape[1])
    n = 16384
    spec = np.log(np.abs(np.fft.rfft(f, n)) + 1e-6)
    k = np.arange(int(LOW * n / rate), int(HIGH * n / rate))
    return float(np.median(k[sum(spec[:, k * i] for i in range(1, 6)).argmax(axis=1)]) * rate / n)


def loudness(x, rate):
    f = frames(x, int(0.03 * rate), int(STEP * rate))
    return 20 * np.log10(np.sqrt((f ** 2).mean(axis=1)) + 1e-6)


def bumps(db, floor):
    """Loudness peaks that stand 2 dB above the dips beside them."""
    s = np.convolve(np.pad(db, 3, mode="edge"), np.ones(7) / 7, "valid")
    count, low, high = 0, s[0], None
    for v in s:
        if high is None:
            low = min(low, v)
            if v > low + 2 and v > floor:
                high = v
        else:
            high = max(high, v)
            if v < high - 2:
                count, low, high = count + 1, v, None
    return count + (high is not None)


def measure(x, rate):
    x = np.asarray(x, dtype=float)
    p = pitch(x, rate)
    db = loudness(x, rate)
    top, quiet = np.percentile(db, 95), np.percentile(db, 5)
    talking = db > max(top - 25, quiet + 6)
    if len(p) < 50 or talking.sum() < 100:
        raise Unclear("under a second of clear speech")
    spec = (np.abs(np.fft.rfft(frames(x, 2048, 1024) * np.hanning(2048))) ** 2).mean(axis=0)
    hz = np.fft.rfftfreq(2048, 1 / rate)
    level = 10 * np.log10(spec + 1e-12)
    mid = np.median(p)
    return {"seconds": round(len(x) / rate, 1),
            "pitch_hz": round(float(mid), 1),
            "pitch_again_hz": round(pitch_again(x, rate), 1),
            "pitch_spread_st": round(float(12 * np.log2(np.percentile(p, 90) / np.percentile(p, 10))), 1),
            "bumps_per_s": round(float(bumps(db, top - 25) / (talking.sum() * STEP)), 2),
            "talking": round(float(talking.mean()), 2),
            "above_noise_db": round(float(top - quiet), 1),
            "clipped": round(float((np.abs(x) > 0.99).mean()), 5),
            "top_hz": int(hz[np.flatnonzero(level > level.max() - 60)[-1]])}


def problems(m):
    out = []
    if m["above_noise_db"] < 30:
        out.append("background noise")
    if m["clipped"] > 0.0005:
        out.append("distorted")
    if m["top_hz"] < 6000:
        out.append("muffled")
    if m["talking"] < 0.4:
        out.append("mostly silence")
    if not 0.77 < m["pitch_hz"] / m["pitch_again_hz"] < 1.3:
        out.append("pitch unsure")
    return out


def get(url, tries=4):
    for i in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "voice-list"}), timeout=30) as r:
                return r.read()
        except OSError:
            if i == tries - 1:
                raise
            time.sleep(2 ** i)


def read_wav(data):
    with wave.open(io.BytesIO(data)) as w:
        if w.getsampwidth() != 2:
            raise ValueError("not 16-bit")
        x = np.frombuffer(w.readframes(w.getnframes()), "<i2").reshape(-1, w.getnchannels()).mean(axis=1) / 32768
        return x, w.getframerate()


def one(path):
    name = path.rsplit("/", 1)[-1][:-4]
    try:
        m = measure(*read_wav(get(FILE + path)))
        return {"voice": name, "listen": FILE + path, **m, "problems": problems(m)}
    except Unclear as e:
        return {"voice": name, "listen": FILE + path, "error": str(e), "unclear": True}
    except Exception as e:      # one bad clip must be reported, not stop the other 227
        return {"voice": name, "listen": FILE + path, "error": f"{type(e).__name__}: {e}"}


def run(out, only=None):
    paths = sorted(x["path"] for x in json.loads(get(LIST)) if x["path"].endswith(".wav") and "_enhanced" not in x["path"])
    if only:
        paths = [p for p in paths if p.rsplit("/", 1)[-1][:-4] in only]
    if not paths:
        sys.exit("MISS  no voices found")
    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        rows = list(pool.map(one, paths))
    bad = [r for r in rows if "error" in r]
    json.dump({"source": f"https://huggingface.co/{REPO}", "licence": "CC0 (voice-donations)", "voices": rows}, open(out, "w"), indent=1)
    print(f"{len(rows) - len(bad)} of {len(rows)} voices measured; {sum(not r.get('problems') for r in rows if r not in bad)} clean")
    for r in bad:
        print(f"{'skip' if r.get('unclear') else 'MISS'}  {r['voice']}: {r['error']}")
    return 1 if any(not r.get("unclear") for r in bad) or len(bad) > 0.05 * len(rows) else 0


def pick(rows, want, n=5, include_all=False):
    """Voices that fit, nearest the middle of what was asked. Pitch uses fixed bands; pace and tone use thirds of the bank."""
    rows = [r for r in rows if "error" not in r]
    usable = [r for r in rows if include_all or not r["problems"]]
    score = {r["voice"]: 0.0 for r in usable}
    for what, word in want.items():
        key, words = GROUPS[what]
        order = np.sort([r[key] for r in rows])
        third = words.index(word)
        for r in usable:
            if r["voice"] not in score:
                continue
            if what == "pitch":
                lo, hi = BANDS[word]
                if lo <= r[key] < hi:
                    score[r["voice"]] += abs(r[key] - (lo + hi) / 2) / 1000
                else:
                    del score[r["voice"]]
                continue
            place = (np.searchsorted(order, r[key], "left") + np.searchsorted(order, r[key], "right")) / 2 / len(order)
            if not third / 3 <= place <= (third + 1) / 3:
                del score[r["voice"]]
            else:
                score[r["voice"]] += abs(place - (third + 0.5) / 3)
    good = sorted((r for r in usable if r["voice"] in score), key=lambda r: (score[r["voice"]], r["voice"]))
    return good[:n], len(good)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("measure")
    a.add_argument("out")
    a.add_argument("--only", type=lambda s: s.split(","))
    b = sub.add_parser("pick")
    b.add_argument("list")
    for what, (_, words) in GROUPS.items():
        b.add_argument(f"--{what}", choices=words)
    b.add_argument("-n", type=int, default=5)
    b.add_argument("--all", action="store_true", help="include noisy or muffled clips")
    o = ap.parse_args()
    if o.cmd == "measure":
        return run(o.out, o.only)
    want = {w: getattr(o, w) for w in GROUPS if getattr(o, w)}
    got, total = pick(json.load(open(o.list))["voices"], want, o.n, o.all)
    if not got:
        print("MISS  no voice fits all of that; drop one choice")
        return 1
    print(f"{total} fit; showing {len(got)}. Listen before choosing: numbers can't hear age, accent or warmth.")
    for r in got:
        print(f"{r['voice']}  pitch {r['pitch_hz']:.0f} Hz, pace {r['bumps_per_s']:.1f}, tone range {r['pitch_spread_st']:.0f}"
              + (f"  ({', '.join(r['problems'])})" if r["problems"] else "") + f"\n      {r['listen']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
