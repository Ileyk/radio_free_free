import numpy as np

coordinates = "cartesian"
opaque_objects = []


def density(x, y, z):
    return (np.exp(-30 * (z - 0.123) ** 2) + 0.01) * (1 + 0.2 * x * x)


def temperature(x, y, z):
    return 1.0 + 0.2 * np.cos(3 * z)


def electron_per_baryon(x, y, z):
    return 0.9 + 0.1 * np.sin(z)


def ion_charge2_per_baryon(x, y, z):
    return 1.1 + 0.1 * np.cos(z)
