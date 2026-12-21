import colorsys
import zlib

from pyservicemaker import osd

UNTRACKED = 0xFFFFFFFFFFFFFFFF
SHADES = ((0.85, 1.0), (0.45, 1.0), (0.95, 0.7), (0.6, 0.8))


def object_color(name, object_id):
    hue = zlib.crc32(name.encode()) % 997 / 997
    if object_id == UNTRACKED:
        s, v = SHADES[0]
    else:
        s, v = SHADES[object_id % len(SHADES)]
        hue = (hue + (object_id * 7 % 5 - 2) * 0.02) % 1.0
    r, g, b = colorsys.hsv_to_rgb(hue, s, v)
    return osd.Color(r, g, b, 1.0)
