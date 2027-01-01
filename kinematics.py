"""Planar index finger. Complex numbers encode Y + iZ in mm."""
import argparse
from cmath import exp, phase
from math import acos, asin, degrees, radians, remainder, sqrt, tau
from itertools import product

A, B, C = 5.20+1.50j, -4.35+2.03j, 6.20-2j
AB, GUIDE, ROD = 41.64, 4.20, 14.50
L1, L2, L3, DIP = 40, 25, 21, 15
END = 76
EPS = 1e-10


def dot(a, b):
    return (a.conjugate()*b).real


def slider(t, c=C, guide=GUIDE, rod=ROD, side=-1):
    """Lower intersection for palm mounting. Return Z and dZ/dt (mm/rad)."""
    p = c*exp(1j*t)
    y, z = p.real, p.imag
    d = y-guide
    if rod <= 0 or abs(d) > rod:
        raise ValueError("slider cannot reach C")
    h = sqrt(rod**2-d**2)
    if h <= EPS:
        raise ValueError("slider tangency")
    rate = y + side*d*z/h
    if abs(rate) <= EPS:
        raise ValueError("crank dead center")
    return z+side*h, rate


def solve(mcp, ab=AB):
    if not 0 <= mcp <= END:
        raise ValueError("outside MCP scan")
    t = radians(mcp)
    rot = exp(1j*t)
    p = L1*1j*rot
    d = abs(A-p)
    if ab <= 0 or not abs(d-abs(B)) <= ab <= d+abs(B):
        raise ValueError("four-bar cannot close")
    if min(ab-abs(d-abs(B)), d+abs(B)-ab) <= EPS:
        raise ValueError("four-bar tangency")
    k = (d*d+abs(B)**2-ab*ab)/(2*d*abs(B))
    # Negative oriented intersection at extension. Keep this sign until tangency.
    u = phase(A-p)-acos(max(-1, min(1, k)))-phase(B)
    q = degrees(remainder(u-t, tau))
    b = B*exp(1j*u)
    link = p+b-A
    den = dot(link, 1j*b)
    if abs(den) <= EPS:
        raise ValueError("four-bar tangency")
    du = -dot(link, 1j*p)/den
    if min(abs(du), abs(du-1)) <= EPS:
        raise ValueError("stationary output")
    mu = degrees(asin(min(1, abs(den)/(ab*abs(B)))))
    tip = p+1j*exp(1j*u)*(L2+L3*exp(1j*radians(DIP)))
    z, rate = slider(t)
    s = z-slider(0)[0]
    return dict(mcp_deg=mcp, pip_deg=q, stroke_mm=s, slider_z_mm=z,
                tip_y_mm=tip.real, tip_z_mm=tip.imag,
                ab_error_mm=abs(abs(link)-ab),
                rod_error_mm=abs(abs(C*rot-complex(GUIDE,z))-ROD),
                transmission_deg=mu, dz_mm_rad=rate, dpip_dmcp=du-1,
                pip_outside_ref=int(not 0 <= q <= 71.5),
                stroke_outside_ref=int(not 0 <= s <= 7.67))


def scan():
    rows = [solve(i/10) for i in range(END*10+1)]
    for a, b in zip(rows, rows[1:]):
        if not 0 < b['pip_deg']-a['pip_deg'] < 180:
            raise ValueError("branch jump or reversal")
    for r in rows:
        if min(r['dz_mm_rad'], r['dpip_dmcp']) <= 0:
            raise ValueError("nonpositive transmission")
    return rows


def sensitivity(side=-1):
    """Fixed MCP endpoints, independent +/-0.005 mm corner cases."""
    values = []
    for y, z, g, l in product((-.005, .005), repeat=4):
        args = (C+complex(y,z), GUIDE+g, ROD+l, side)
        values.append(slider(radians(END), *args)[0]-slider(0, *args)[0])
    return min(values), max(values)



ZERO = slider(0)[0]
MAX_STROKE = slider(radians(END))[0] - ZERO


def inverse(stroke_mm):
    """Return the original forward pose. stroke_mm is travel from MCP=0."""
    if not 0 <= stroke_mm <= MAX_STROKE:
        raise ValueError(f"expected 0 <= stroke_mm <= {MAX_STROKE!r}")
    if stroke_mm == 0 or stroke_mm == MAX_STROKE:
        return solve(0 if stroke_mm == 0 else END)
    lo, hi = 0.0, float(END)
    for _ in range(54):
        mid = (lo + hi) / 2
        s = slider(radians(mid))[0] - ZERO
        if s == stroke_mm:
            return solve(mid)
        if s < stroke_mm:
            lo = mid
        else:
            hi = mid
    return solve((lo + hi) / 2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mm", help="travel in mm, or 'max'")
    arg = parser.parse_args().mm
    try:
        pose = inverse(MAX_STROKE if arg == "max" else float(arg))
    except ValueError as exc:
        parser.error(str(exc))
    for key in ("stroke_mm", "mcp_deg", "pip_deg", "tip_y_mm", "tip_z_mm"):
        print(key, pose[key])
