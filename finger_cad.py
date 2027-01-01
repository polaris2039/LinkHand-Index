"""Export a static LinkHand index pose. Dimensions in mm, pins parallel to X."""
import argparse
from cmath import exp, phase
from itertools import combinations
from math import degrees, radians
from pathlib import Path

import cadquery as cq
import kinematics as k

# The plate stack and bores are layout choices, not measured dimensions.
BORE = 1.10
PIN = 1.00
SLIDE = complex(k.GUIDE, k.ZERO)
PIP = k.L1 * 1j
DIP = k.L2 * 1j
TIP = DIP + k.L3 * 1j * exp(1j * radians(k.DIP))


def disk(x, end, p, r):
    return cq.Workplane("YZ", origin=(x, p.real, p.imag)).circle(r).extrude(end - x)


def bar(x, end, p, q, r):
    """Round-ended plate with centers p and q in the YZ plane."""
    m = (p + q) / 2
    return (cq.Workplane("YZ", origin=(x, m.real, m.imag))
            .slot2D(abs(q-p) + 2*r, 2*r, degrees(phase(q-p))).extrude(end-x))


def plate(x, end, rails, holes, slots=()):
    parts = [bar(x, end, *rail) for rail in rails]
    body = parts[0]
    for other in parts[1:]:
        body = body.union(other)
    for p in holes:
        body = body.cut(disk(x-1, end+1, p, BORE))
    for slot in slots:
        body = body.cut(bar(x-1, end+1, *slot))
    return body.val()


def templates():
    """Cache each rigid body in its own rest frame."""
    return {
        "Base": plate(3.5, 5.5, [(0, k.A, 3.25), (k.A, SLIDE-2j, 3.2)],
                      [0, k.A], [(SLIDE, SLIDE+1j*k.MAX_STROKE, BORE)]),
        "Slider": plate(-1.7, 1.7, [(-1j, 1j, 2.4)], [0]),
        "Proximal": plate(-1.7, 1.7, [(0, PIP, 3.6), (0, k.C, 2.65)],
                          [0, PIP, k.C], [(7j, PIP-7j, 1.55)]),
        "Middle_distal": plate(2.1, 4.6, [(0, DIP, 3.45), (DIP, TIP, 3.45),
                                         (0, k.B, 2.55)], [0, k.B],
                               [(6j, DIP-4j, 1.35), (DIP+.21*(TIP-DIP), DIP+.76*(TIP-DIP), 1.25)]),
        "Coupler_AB": plate(6, 7.6, [(0, k.AB, 2.05)], [0, k.AB]),
        "Pushrod_SC": plate(-4, -2.1, [(0, k.ROD, 2)], [0, k.ROD]),
        **{"Pin_"+name: disk(lo, hi, 0, PIN).val()
           for name, lo, hi in [("O", -1.9, 5.7), ("P", -1.9, 4.9),
                                ("A", 3.3, 7.9), ("B", 1.95, 7.9),
                                ("C", -4.3, 1.9), ("S", -4.3, 5.7)]}
    }


def pose(parts, travel):
    row = k.inverse(travel)
    t = radians(row["mcp_deg"])
    u = t + radians(row["pip_deg"])
    p = PIP * exp(1j*t)
    b = p + k.B * exp(1j*u)
    c = k.C * exp(1j*t)
    s = SLIDE + 1j*travel
    tip = p + TIP * exp(1j*u)
    if max(abs(abs(b-k.A)-k.AB), abs(abs(c-s)-k.ROD),
           abs(tip-complex(row["tip_y_mm"], row["tip_z_mm"]))) > 1e-7:
        raise ValueError("pose disagrees with kinematics")
    frames = {"Base": (0, 0), "Slider": (s, 0), "Proximal": (0, t),
              "Middle_distal": (p, u), "Coupler_AB": (k.A, phase(b-k.A)),
              "Pushrod_SC": (s, phase(c-s))}
    pins = dict(O=0, P=p, A=k.A, B=b, C=c, S=s)
    frames.update({"Pin_"+key: (pt, 0) for key, pt in pins.items()})
    return {key: parts[key].moved(cq.Location((0, pt.real, pt.imag), (1, 0, 0), degrees(a)))
            for key, (pt, a) in frames.items()}


def check(solids, travel):
    boxes = {n: item.BoundingBox() for n, item in solids.items()}
    for a, b in combinations(solids, 2):
        x, y = boxes[a], boxes[b]
        if (x.xmax <= y.xmin or y.xmax <= x.xmin or x.ymax <= y.ymin or
                y.ymax <= x.ymin or x.zmax <= y.zmin or y.zmax <= x.zmin):
            continue
        volume = solids[a].intersect(solids[b]).Volume()
        if volume > 1e-6:
            raise ValueError(f"stroke {travel:.6f} mm: {a} / {b} overlap {volume:.8f} mm^3")


def export(solids, path):
    assembly = cq.Assembly(name="LinkHand_Index")
    colors = {"Base": "354A61", "Slider": "F29338", "Proximal": "087F83",
              "Middle_distal": "1A9998", "Coupler_AB": "4666AC", "Pushrod_SC": "D46724"}
    for name, solid in solids.items():
        rgb = bytes.fromhex(colors.get(name, "BCCAD7"))
        assembly.add(solid, name=name, color=cq.Color(*(v/255 for v in rgb)))
    assembly.export(str(path), exportType="STEP")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mm", help="slider travel in mm or max")
    parser.add_argument("--sweep", action="store_true", help="also check 77 poses in 1 deg steps")
    parser.add_argument("-o", "--out", type=Path)
    args = parser.parse_args()
    travel = k.MAX_STROKE if args.mm == "max" else float(args.mm)
    if not 0 <= travel <= k.MAX_STROKE:
        parser.error(f"travel must be between 0 and {k.MAX_STROKE} mm")
    parts = templates()
    for name, shape in parts.items():
        if not shape.isValid() or len(shape.Solids()) != 1 or shape.Volume() <= 0:
            raise ValueError(f"invalid solid: {name}")
    if args.sweep:
        for angle in range(k.END+1):
            s = k.solve(angle)["stroke_mm"]
            check(pose(parts, s), s)
        print(f"{k.END+1} sampled poses passed")
    solids = pose(parts, travel)
    check(solids, travel)
    path = args.out or Path(f"LinkHand_{travel:.4f}mm.step")
    export(solids, path)
    print(f"{path}: {len(solids)} solids, slider travel {travel:.6f} mm")


if __name__ == "__main__":
    main()
