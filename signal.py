
import sys
import numpy as np
import soundfile as sf
from scipy import signal

# ----------------------------
# Utilities
# ----------------------------
def rms(x, eps=1e-10):
    return np.sqrt(np.mean(x**2) + eps)

def db(x):
    return 20.0 * np.log10(np.maximum(1e-12, x))

def db_to_linear(g_db):
    return 10.0**(g_db / 20.0)

# ----------------------------
# IIR peaking EQ (biquad)
# ----------------------------
def design_peaking(fs, f0, q, gain_db):
    A = db_to_linear(gain_db)
    w0 = 2*np.pi*f0/fs
    alpha = np.sin(w0)/(2*q)
    cosw0 = np.cos(w0)

    b0 = 1 + alpha*A
    b1 = -2*cosw0
    b2 = 1 - alpha*A
    a0 = 1 + alpha/A
    a1 = -2*cosw0
    a2 = 1 - alpha/A

    b = np.array([b0, b1, b2]) / a0
    a = np.array([1.0, a1/a0, a2/a0])
    return b, a

def apply_eq(audio, fs, bands):
    """
    bands: list of dicts {f0, q, gain_db}
    audio: shape (n,) or (n_channels, n)
    """
    mono = False
    if audio.ndim == 2:
        mono = False
        out = np.zeros_like(audio)
        for ch in range(audio.shape[1]):
            xch = audio[:, ch]
            y = xch.copy()
            for band in bands:
                b,a = design_peaking(fs, band['f0'], band['q'], band['gain_db'])
                y = signal.lfilter(b, a, y)
            out[:, ch] = y
        return out
    else:
        y = audio.copy()
        for band in bands:
            b,a = design_peaking(fs, band['f0'], band['q'], band['gain_db'])
            y = signal.lfilter(b, a, y)
        return y

# ----------------------------
# Spectral subtraction noise reduction (basic)
# ----------------------------
def spectral_subtract_denoise(x, fs, n_fft=2048, hop=512, noise_frames=6, beta=0.002):
    """
    Basic spectral subtraction:
    - Estimate noise PSD from first noise_frames frames
    - Subtract noise magnitude (with flooring)
    - Reconstruct with overlap-add
    """
    win = np.hanning(n_fft)
    n_frames = 1 + (len(x) - n_fft) // hop if len(x) >= n_fft else 1
    # pad
    pad = n_fft + hop * max(0, n_frames - 1) - len(x)
    xpad = np.concatenate([x, np.zeros(pad)])
    frames = []
    for i in range(0, len(xpad) - n_fft + 1, hop):
        frame = xpad[i:i+n_fft] * win
        frames.append(np.fft.rfft(frame))
    frames = np.array(frames)  # shape (frames, bins)

    # estimate noise magnitude from first noise_frames
    nb = min(noise_frames, frames.shape[0])
    noise_mag = np.mean(np.abs(frames[:nb]), axis=0)

    # spectral subtract
    out_frames = []
    for k in range(frames.shape[0]):
        mag = np.abs(frames[k])
        phase = np.angle(frames[k])
        sub = mag - noise_mag
        # floor to beta*noise_mag to avoid musical noise
        floor = beta * noise_mag
        mag_sub = np.maximum(sub, floor)
        out_frames.append(mag_sub * np.exp(1j*phase))
    out_frames = np.array(out_frames)

    # istft via overlap-add
    out = np.zeros(len(xpad))
    wsum = np.zeros(len(xpad))
    idx = 0
    for i in range(out_frames.shape[0]):
        spec = out_frames[i]
        frame = np.fft.irfft(spec, n_fft)
        out[idx:idx+n_fft] += frame * win
        wsum[idx:idx+n_fft] += win**2
        idx += hop
    # avoid div by zero
    nz = wsum > 1e-8
    out[nz] /= wsum[nz]
    return out[:len(x)]

# ----------------------------
# RMS Compressor (simple)
# ----------------------------
def compressor(x, fs, threshold_db=-20.0, ratio=3.0, attack_ms=10.0, release_ms=100.0, makeup_gain_db=0.0):
    """
    Simple RMS-based compressor (mono).
    - threshold_db: threshold in dBFS
    - ratio: compression ratio
    - attack_ms, release_ms: smoothing times
    """
    # convert to linear
    threshold = db_to_linear(threshold_db)
    # parameters
    attack_tc = np.exp(-1.0 / ( (attack_ms/1000.0) * fs ))
    release_tc = np.exp(-1.0 / ( (release_ms/1000.0) * fs ))
    out = np.zeros_like(x)
    env = 0.0
    gain_smooth = 1.0
    makeup = db_to_linear(makeup_gain_db)
    for n in range(len(x)):
        cur_abs = abs(x[n])
        # compute RMS envelope via simple one-pole on squared signal
        env = 0.99 * env + 0.01 * (cur_abs**2)
        rms_val = np.sqrt(env + 1e-12)
        if rms_val > threshold:
            desired_gain = (threshold + (rms_val - threshold) / ratio) / (rms_val + 1e-12)
        else:
            desired_gain = 1.0
        if desired_gain < gain_smooth:
            # attack (faster)
            gain_smooth = attack_tc * (gain_smooth - desired_gain) + desired_gain
        else:
            # release
            gain_smooth = release_tc * (gain_smooth - desired_gain) + desired_gain
        out[n] = x[n] * gain_smooth * makeup
    return out

# ----------------------------
# Limiter / Normalize
# ----------------------------
def normalize_and_limit(x, peak_db=-1.0):
    peak_lin = db_to_linear(peak_db)
    cur_peak = np.max(np.abs(x)) + 1e-12
    if cur_peak == 0:
        return x
    gain = peak_lin / cur_peak
    y = x * gain
    # hard clip safety
    y = np.clip(y, -0.9999, 0.9999)
    return y

# ----------------------------
# Full pipeline
# ----------------------------
def enhance_audio(audio, fs,
                  do_denoise=True,
                  eq_bands=None,
                  compress_params=None):
    """
    audio: numpy array shape (n,) or (n, ch)
    eq_bands: list of bands for apply_eq
    compress_params: dict of compressor params
    """
    is_stereo = (audio.ndim == 2 and audio.shape[1] == 2)
    # operate per-channel for denoise/compress for simplicity
    if audio.ndim == 1:
        x = audio
        if do_denoise:
            x = spectral_subtract_denoise(x, fs)
        if eq_bands:
            x = apply_eq(x, fs, eq_bands)
        if compress_params:
            x = compressor(x, fs, **compress_params)
        y = normalize_and_limit(x)
        return y
    else:
        out = np.zeros_like(audio)
        for ch in range(audio.shape[1]):
            x = audio[:,ch]
            if do_denoise:
                x = spectral_subtract_denoise(x, fs)
            if eq_bands:
                x = apply_eq(x, fs, eq_bands)
            if compress_params:
                x = compressor(x, fs, **compress_params)
            out[:,ch] = normalize_and_limit(x)
        return out

# ----------------------------
# Example default params
# ----------------------------
default_eq = [
    {'f0': 120.0, 'q': 0.8, 'gain_db': 3.0},   # low shelf-ish peaking
    {'f0': 1000.0, 'q': 1.0, 'gain_db': -2.0},# reduce low-mids
    {'f0': 6000.0, 'q': 1.2, 'gain_db': 2.0}, # add presence/air
]

default_comp = {
    'threshold_db': -18.0,
    'ratio': 3.0,
    'attack_ms': 8.0,
    'release_ms': 120.0,
    'makeup_gain_db': 1.5
}

# ----------------------------
# Command-line entry
# ----------------------------
def main(argv):
    if len(argv) < 3:
        print("Usage: python audio_enhance.py input.wav output.wav")
        sys.exit(1)
    infile = argv[1]
    outfile = argv[2]
    audio, fs = sf.read(infile)  # preserves channels
    # convert int16 -> float32 if needed (soundfile gives floats by default)
    print(f"Read {infile}: {audio.shape}, {fs} Hz")

    enhanced = enhance_audio(audio, fs,
                             do_denoise=True,
                             eq_bands=default_eq,
                             compress_params=default_comp)

    sf.write(outfile, enhanced, fs)
    print(f"Wrote enhanced audio to {outfile}")

if _name_ == "_main_":
    main(sys.argv)