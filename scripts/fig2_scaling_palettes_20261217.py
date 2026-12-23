"""Chosen colours (option 3, user 2026-12-17) for Fig. 2d/e and its extended-data figure (2026-12-17). Order: data = 1000TB,100TB,1TB,5TB,20TB; model = S+,B,L,H+,7B.
edge=True: 0.6 pt outline in a darker shade of each fill (fig3 style), needed for light fills on white."""
import colorsys
from matplotlib.colors import to_rgb, to_hex
PALETTES = {
    '3': dict(name='fig3 style: teal / rose', edge=True,
              data=['#d5d9e0', '#bdc7d7', '#bfe3e8', '#8cc6d6', '#4f9cc0'],
              model=['#f6cdd2', '#eca0ad', '#d9707f', '#bc4560', '#8c1d3a']),
}
def dark(h, f=0.72):
    r, g, b = to_rgb(h); hh, l, s = colorsys.rgb_to_hls(r, g, b); return to_hex(colorsys.hls_to_rgb(hh, l * f, s))
