import numpy as np


def replace_colors(x, color_dict):
    """Category indices -> colour strings (None for air), for matplotlib voxel plots."""
    x = np.asarray(x).astype(object)
    for k in color_dict:
        x[x == int(k)] = color_dict[k]
    return x


convert_to_color = replace_colors
