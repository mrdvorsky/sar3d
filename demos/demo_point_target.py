import jax.numpy as jnp
from matplotlib.widgets import Slider
import numpy as np

import matplotlib.pyplot as plt


### Generate Data
x = jnp.linspace(-10, 10, 501)[:, None, None]
y = jnp.linspace(-8, 8, 501)[None, :, None]
k0 = (2 * jnp.pi) * jnp.linspace(0.8, 1.2, 51)[None, None, :]

target_x = jnp.array([1.0])
target_y = jnp.array([0.0])
target_z = jnp.array([-5.0])
target_a = jnp.array([1.0])

R_t = jnp.hypot(jnp.hypot(x - target_x, y - target_y), target_z)
S = jnp.exp(-1j * k0 * R_t) / R_t**2


### Plotting
fig, (ax_img, ax_slider) = plt.subplots(2, 1, height_ratios=(0.95, 0.05))
img_handle = ax_img.imshow(
    jnp.real(S[:, :, 0]).T,
    aspect="equal",
    extent=(np.min(x), np.max(x), np.min(y), np.max(y)),
)
def update_fun(f_ind):
    img_handle.set_data(jnp.real(S[:, :, f_ind]).T)

decay_slider = Slider(
    ax=ax_slider,
    label="Freq",
    valmin=0,
    valmax=k0.size - 1,
    valstep=1,
)
decay_slider.on_changed(update_fun)

plt.show()
