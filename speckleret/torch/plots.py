"""Matplotlib helpers for complex fields and reconstruction histories.

Requires the optional matplotlib dependency: pip install "speckleret[plots]".
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import hsv_to_rgb


def complex_to_hsv(z, rmin, rmax, hue_start=0):
    """RGB image of a 2D complex array: hue is phase, value is clipped amplitude."""
    amplitude = np.clip(np.abs(z), rmin, rmax)
    hue = ((np.angle(z, deg=True) + hue_start) % 360) / 360
    saturation = np.full_like(hue, 0.85)
    value = (amplitude - rmin) / (rmax - rmin)
    return hsv_to_rgb(np.dstack((hue, saturation, value)))


def report_convergence_results(results: dict, yscale: str = 'log', key: str = 'pearson_fourier_intens'):
    """Plot one curve per batch item of a retrieval.run() history [iteration, N, C]."""
    plt.figure()
    steps = results.get('iterations')
    steps = None if steps is None else steps.cpu()
    for i in range(results[key].shape[1]):
        values = results[key][:, i, 0].cpu()
        if steps is None:
            plt.plot(values)
        else:
            plt.plot(steps, values)
    plt.yscale(yscale)
    plt.title('Fourier intensity evolution (1 - PCC)')
    plt.ylabel('1 - PCC')
    plt.xlabel('Iteration')
    plt.grid(ls=':')
