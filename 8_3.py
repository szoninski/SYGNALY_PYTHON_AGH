import numpy as np
import matplotlib.pyplot as plt
from scipy import signal

# --- Parametry ---
Fs = 360            
N = 1000            
t = np.arange(N) / Fs


hr = 72 / 60                        
beat_period = 1 / hr

def ecg_beat(x):
    # przybliżony kształt uderzenia: P, Q, R, S, T
    p  = 0.10 * np.exp(-((x - 0.200)**2) / (2 * 0.020**2))
    q  = -0.10 * np.exp(-((x - 0.305)**2) / (2 * 0.006**2))
    r  = 1.00 * np.exp(-((x - 0.330)**2) / (2 * 0.008**2))
    s  = -0.15 * np.exp(-((x - 0.355)**2) / (2 * 0.008**2))
    tw = 0.25 * np.exp(-((x - 0.550)**2) / (2 * 0.060**2))
    return p + q + r + s + tw

rng = np.random.default_rng(0)
ecg = np.zeros(N)
for phase in np.arange(0, t[-1] + beat_period, beat_period):
    idx = t - phase
    mask = (idx > 0) & (idx < 0.8)
    ecg[mask] += ecg_beat(idx[mask])
ecg += 0.01 * rng.standard_normal(N)      # lekki szum bazowy

# --- Zniekształcenie: szum gaussowski o odchyleniu std 0.1 ---
xd = ecg + 0.1 * rng.standard_normal(N)

# --- Filtr dolnoprzepustowy (Butterworth, 8 rzędu, f_g = 40 Hz) ---
order = 8
fc = 40
sos = signal.butter(order, fc, btype='lowpass', fs=Fs, output='sos')
y = signal.sosfiltfilt(sos, xd)

# --- Charakterystyka filtru w dB ---
w, H = signal.sosfreqz(sos, worN=4000, fs=Fs)
mag_H_db = 20 * np.log10(np.maximum(np.abs(H), 1e-10))

# --- Widma amplitudowe w dB ---
def spectrum_db(sig):
    X = np.abs(np.fft.rfft(sig)) / (N / 2)
    f = np.fft.rfftfreq(len(sig), 1 / Fs)
    return f, 20 * np.log10(np.maximum(X, 1e-6))

f_e, E = spectrum_db(ecg)
f_d, D = spectrum_db(xd)

# --- Wykresy (układ jak na Fig. 8.3) ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

# lewy: sygnały w czasie nałożone
ax1.plot(t, xd, 'g.-', markersize=3, label='distorted ECG')
ax1.plot(t, y, 'b.-', markersize=3, label='distorted ECG after filtration')
ax1.plot(t, ecg, 'r', label='ECG')
ax1.set_xlabel('t (s)')
ax1.set_ylim(-1.6, 1.5)
ax1.legend(); ax1.grid(True)

# prawy: widma w dB
ax2.plot(f_e, E, 'r', label='ECG')
ax2.plot(w, mag_H_db, 'b', label='filter')
ax2.plot(f_d, D, 'k--', label='distorted ECG')
ax2.set_xlim(0, 180)
ax2.set_ylim(-100, 10)
ax2.set_xlabel('F (Hz)')
ax2.set_ylabel('Magnitude (dB)')
ax2.legend(); ax2.grid(True)

plt.suptitle('8.3 Lowpass filtering of noisy signal')
plt.tight_layout()
plt.show()