import numpy as np

coordinates = "cylindrical"
opaque_objects = [
    {"shape": "sphere", "center": (0, 2, 0), "radius": 1},
    {
        "shape": "cylinder",
        "center": (0, 0, 0),
        "radius": 0.8,
        "height": 0.5,
        "axis": (0, 0, 1),
    },
]

def density(R, phi, z):
    return np.where(R<0.8,1,0)

def temperature(R, phi, z):
    return 1.0

def electron_per_baryon(R, phi, z):
    return 1.0

def ion_charge2_per_baryon(R, phi, z):
    return 1.0