"""
Synthetic ECG generator based on the McSharry et al. dynamical model.

Reference:
McSharry PE, Clifford GD, Tarassenko L, Smith LA.
"A Dynamical Model for Generating Synthetic Electrocardiogram Signals"
IEEE Trans Biomed Eng. 2003;50(3):289-294.
"""

from __future__ import annotations
import csv
import numpy as np


class SyntheticECG:
    """
    Prosty generator syntetycznego EKG oparty na modelu McSharry'ego.

    Użycie:
        gen = SyntheticECG(duration_s=10, fs=250, hr_mean_bpm=60)
        out = gen.generate()

        t = out["t"]
        ecg = out["ecg"]
    """

    def __init__(
        self,
        duration_s: float = 10.0,
        fs: float = 250.0,
        seed: int | None = 42,
        # RR / HR
        hr_mean_bpm: float = 60.0,
        hr_std_bpm: float = 5.0,
        f_lf: float = 0.10,
        f_hf: float = 0.25,
        c_lf: float = 0.01,
        c_hf: float = 0.01,
        sigma1: float = 0.5,
        sigma2: float = 1.0,
        # Morphology
        theta_p: float = -np.pi / 3,
        theta_q: float = -np.pi / 12,
        theta_r: float = 0.0,
        theta_s: float = np.pi / 12,
        theta_t: float = np.pi / 2,
        a_p: float = 1.2,
        a_q: float = -5.0,
        a_r: float = 30.0,
        a_s: float = -7.5,
        a_t: float = 0.75,
        b_p: float = 0.25,
        b_q: float = 0.10,
        b_r: float = 0.10,
        b_s: float = 0.10,
        b_t: float = 0.40,
        # Noise / drift
        measurement_noise_std: float = 0.0,
        baseline_amplitude: float = 0.0,
    ):
        """Initialize the object."""
        self.duration_s = float(duration_s)
        self.fs = float(fs)
        self.seed = seed

        self.hr_mean_bpm = float(hr_mean_bpm)
        self.hr_std_bpm = float(hr_std_bpm)
        self.f_lf = float(f_lf)
        self.f_hf = float(f_hf)
        self.c_lf = float(c_lf)
        self.c_hf = float(c_hf)
        self.sigma1 = float(sigma1)
        self.sigma2 = float(sigma2)

        self.theta_i = np.array([theta_p, theta_q, theta_r, theta_s, theta_t], dtype=float)
        self.a_i = np.array([a_p, a_q, a_r, a_s, a_t], dtype=float)
        self.b_i = np.array([b_p, b_q, b_r, b_s, b_t], dtype=float)

        self.measurement_noise_std = float(measurement_noise_std)
        self.baseline_amplitude = float(baseline_amplitude)

        self.rng = np.random.default_rng(seed)

    @staticmethod
    def _wrap_angle(angle):
        """Return wrap angle."""
        return (angle + np.pi) % (2 * np.pi) - np.pi

    def _rr_power_spectrum(self, freqs: np.ndarray) -> np.ndarray:
        """Return rr power spectrum."""
        s_lf = (
            self.sigma1 / np.sqrt(2 * np.pi * self.c_lf**2)
            * np.exp(-((freqs - self.f_lf) ** 2) / (2 * self.c_lf**2))
        )
        s_hf = (
            self.sigma2 / np.sqrt(2 * np.pi * self.c_hf**2)
            * np.exp(-((freqs - self.f_hf) ** 2) / (2 * self.c_hf**2))
        )
        return s_lf + s_hf

    def _generate_rr_process(self, n_samples: int) -> np.ndarray:
        """Return generate rr process."""
        freqs = np.fft.rfftfreq(n_samples, d=1.0 / self.fs)
        spectrum = self._rr_power_spectrum(freqs)

        phases = self.rng.uniform(0, 2 * np.pi, size=freqs.shape)
        phases[0] = 0.0

        complex_spec = np.sqrt(np.maximum(spectrum, 0.0)) * np.exp(1j * phases)
        rr_raw = np.fft.irfft(complex_spec, n=n_samples)

        rr_raw = (rr_raw - np.mean(rr_raw)) / (np.std(rr_raw) + 1e-12)

        rr_mean_s = 60.0 / self.hr_mean_bpm
        rr_std_s = 60.0 * self.hr_std_bpm / (self.hr_mean_bpm ** 2)

        rr_t = rr_mean_s + rr_std_s * rr_raw
        rr_t = np.clip(rr_t, 0.3, 2.0)
        return rr_t

    def _derivatives(self, state: np.ndarray, omega: float, z0: float) -> np.ndarray:
        """Return derivatives."""
        x, y, z = state

        alpha = 1.0 - np.sqrt(x * x + y * y)
        theta = np.arctan2(y, x)
        dtheta = self._wrap_angle(theta - self.theta_i)

        gaussian_terms = self.a_i * dtheta * np.exp(-(dtheta ** 2) / (2.0 * self.b_i ** 2))
        z_dot = -np.sum(gaussian_terms) - (z - z0)

        x_dot = alpha * x - omega * y
        y_dot = alpha * y + omega * x

        return np.array([x_dot, y_dot, z_dot], dtype=float)

    def generate(self) -> dict:
        """Return generate."""
        n = int(round(self.duration_s * self.fs))
        dt = 1.0 / self.fs
        t = np.arange(n) * dt

        rr_t = self._generate_rr_process(n)
        omega_t = 2.0 * np.pi / rr_t

        state = np.array([1.0, 0.0, 0.0], dtype=float)

        x_arr = np.zeros(n, dtype=float)
        y_arr = np.zeros(n, dtype=float)
        z_arr = np.zeros(n, dtype=float)

        for k in range(n):
            omega = omega_t[k]
            z0 = self.baseline_amplitude * np.sin(2.0 * np.pi * self.f_hf * t[k])

            k1 = self._derivatives(state, omega, z0)
            k2 = self._derivatives(state + 0.5 * dt * k1, omega, z0)
            k3 = self._derivatives(state + 0.5 * dt * k2, omega, z0)
            k4 = self._derivatives(state + dt * k3, omega, z0)
            state = state + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)

            x_arr[k], y_arr[k], z_arr[k] = state

        ecg = z_arr.copy()

        if self.measurement_noise_std > 0:
            ecg += self.rng.normal(0.0, self.measurement_noise_std, size=ecg.shape)

        return {
            "t": t,
            "ecg": ecg,
            "rr_t": rr_t,
            "omega_t": omega_t,
            "x": x_arr,
            "y": y_arr,
            "z": z_arr,
        }

    def save_csv(self, path: str, t: np.ndarray, ecg: np.ndarray) -> None:
        """Save csv."""
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["time_s", "ecg"])
            writer.writerows(zip(t, ecg))

    def set_amplitude_scale(self, scale: float) -> None:
        """Scale amplitudes of all waves together."""
        self.a_i *= float(scale)

    def set_qrs_scale(self, scale: float) -> None:
        """Scale QRS amplitudes."""
        scale = float(scale)
        self.a_i[1] *= scale
        self.a_i[2] *= scale
        self.a_i[3] *= scale

    def set_qrs_width_scale(self, scale: float) -> None:
        """Scale QRS widths."""
        scale = float(scale)
        self.b_i[1] *= scale
        self.b_i[2] *= scale
        self.b_i[3] *= scale


if __name__ == "__main__":
    gen = SyntheticECG(
        duration_s=10,
        fs=250,
        hr_mean_bpm=60,
        hr_std_bpm=5,
        measurement_noise_std=0.01,
        baseline_amplitude=0.05,
    )

    out = gen.generate()
    gen.save_csv("synthetic_ecg.csv", out["t"], out["ecg"])
    print("Saved synthetic_ecg.csv")
