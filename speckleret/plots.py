"""Matplotlib helpers (optional dependency: ``pip install "speckleret[plots]"``)."""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import hsv_to_rgb


def complex_to_hsv(z, rmin, rmax, hue_start=0):
    """RGB image of a 2D complex NumPy array: hue is phase, brightness is clipped amplitude."""
    amplitude = np.clip(np.abs(z), rmin, rmax)
    hue = ((np.angle(z, deg=True) + hue_start) % 360) / 360
    saturation = np.full_like(hue, 0.85)
    value = (amplitude - rmin) / (rmax - rmin)
    return hsv_to_rgb(np.dstack((hue, saturation, value)))


def plot_history(history, key='far_nmse', ax=None, label=None):
    """Plot ``history[key]`` against ``history['iteration']`` for every image (channel 0)."""
    ax = plt.gca() if ax is None else ax
    values = history[key].detach().cpu()
    for image in range(values.shape[1]):
        ax.plot(history['iteration'], values[:, image, 0], label=label)
    ax.set_xlabel('Iteration')
    ax.set_ylabel(key)
    return ax
