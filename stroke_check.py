"""Reconcile the four non-thumb digits with the shared palm-side slider geometry."""
from math import acos, degrees, hypot, radians
from kinematics import A, B, C, GUIDE, ROD, slider, sensitivity

# digit, proximal length, coupler, MCP end angle, reference minimum transmission angle
DIGITS = (("index", 40, 41.64, 76, 51.7), ("middle", 44, 45.54, 78, 48.7),
          ("ring", 41, 42.61, 76, 51.4), ("little", 34, 35.82, 74, 49.5))
REFERENCE = 7.67


def stroke(angle):
    return slider(radians(angle))[0] - slider(0)[0]


def required_angle(travel):
    """Intersect the crank circle with a rod circle, on the extension branch."""
    from cmath import phase
    center = complex(GUIDE, slider(0)[0] + travel)
    if abs(center) == 0:
        raise ValueError("concentric circles")
    cos_beta = (abs(center)**2 + abs(C)**2 - ROD**2) / (2*abs(center)*abs(C))
    if not -1 <= cos_beta <= 1:
        raise ValueError("no real intersection")
    angle = degrees(phase(center) + acos(cos_beta) - phase(C))
    if not -1e-9 <= angle <= 90 + 1e-9 or abs(stroke(angle) - travel) > 1e-7:
        raise ValueError("outside the 0 to 90 degree diagnostic interval")
    return min(90., max(0., angle))


def minimum_angle(length, ab, end):
    """Acute angle between AB and PB from triangle APB. Scan every 0.1 degree."""
    from math import cos, sin
    values = []
    for i in range(10*end + 1):
        theta = radians(i/10)
        ap = hypot(A.real + length*sin(theta), A.imag - length*cos(theta))
        cos_b = (ab*ab + abs(B)**2 - ap*ap)/(2*ab*abs(B))
        if abs(cos_b) >= 1:
            raise ValueError("four-bar open or at tangency")
        values.append(degrees(acos(abs(cos_b))))
    return min(values)


if __name__ == '__main__':
    print("digit     MCP_deg   travel_mm  delta_mm   min_angle_deg   reference_deg")
    for name, length, ab, end, ref in DIGITS:
        mm = stroke(end)
        mu = minimum_angle(length, ab, end)
        print(f"{name:8}  {end:7}  {mm:10.4f}  {mm-REFERENCE:+8.4f}  {mu:14.2f}  {ref:14.1f}")
    print(f"7.67 mm would require {required_angle(REFERENCE):.3f} deg (extrapolated)")
    print(f"Index corner cases: {sensitivity()[0]:.4f} to {sensitivity()[1]:.4f} mm")
