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


def plot_fields(fields, title=None, threshold=0.05):
    """Amplitude (top row) and phase (bottom row) of 2D fields, one column per field.

    fields: {label: 2D complex tensor or array}, all the same shape. The first one
        is the reference: amplitudes share its scale, and the global phase of every
        other field is aligned to it, for display only. A real field is treated as
        a measured amplitude, with no phase.
    threshold: phase is hidden where the amplitude is below this fraction of its peak.
    """
    arrays = {label: _to_numpy(field) for label, field in fields.items()}
    reference = next(iter(arrays.values()))
    amplitude_max = np.abs(reference).max()
    fig, axes = plt.subplots(2, len(arrays), figsize=(3 * len(arrays), 6), squeeze=False,
                             constrained_layout=True)
    phase = None
    for column, (label, field) in enumerate(arrays.items()):
        amplitude = axes[0, column].imshow(np.abs(field), cmap='gray', vmin=0, vmax=amplitude_max)
        axes[0, column].set_title(label)
        if np.iscomplexobj(field):
            if np.iscomplexobj(reference):
                field = field * np.exp(1j * np.angle(np.vdot(field, reference)))
            visible = np.abs(field) >= threshold * np.abs(field).max()
            phase = axes[1, column].imshow(np.where(visible, np.angle(field), np.nan), cmap='twilight',
                                           vmin=-np.pi, vmax=np.pi)
        else:
            axes[1, column].text(0.5, 0.5, 'not measured', ha='center', va='center',
                                 transform=axes[1, column].transAxes)
        for ax in axes[:, column]:
            ax.set_xticks([]), ax.set_yticks([])
    axes[0, 0].set_ylabel('Amplitude')
    axes[1, 0].set_ylabel('Phase')
    fig.colorbar(amplitude, ax=axes[0], shrink=0.8)
    if phase is not None:
        fig.colorbar(phase, ax=axes[1], shrink=0.8, label='rad')
    if title:
        fig.suptitle(title)
    return fig


def _to_numpy(field):
    return field.detach().cpu().numpy() if hasattr(field, 'detach') else np.asarray(field)


def plot_history(history, key='far_nmse', ax=None, label=None):
    """Plot ``history[key]`` against ``history['iteration']`` for every image (channel 0)."""
    ax = plt.gca() if ax is None else ax
    values = history[key].detach().cpu()
    for image in range(values.shape[1]):
        ax.plot(history['iteration'], values[:, image, 0], label=label)
    ax.set_xlabel('Iteration')
    ax.set_ylabel(key)
    return ax
