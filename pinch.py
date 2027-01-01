"""Two opposed LinkHand index mechanisms. SI units internally. No hardware I/O."""
import csv
import itertools
import math
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from experiment import MODEL_XML

ROOT = Path(__file__).resolve().parent
START, CLEAR, END = 1.0, 1.3, 3.3
DURATION = 4.2
Z0 = 0.068
SHELF = Z0 - .017 - .003
TRAVEL = .012
MASS_G = (10, 25, 50)
FRICTION = (.25, .5, .9)


def scene(grams, mu, dt, soft_pad=True):
    if min(grams, mu, dt) <= 0:
        raise ValueError('mass, friction and time step must be positive')
    root = ET.fromstring(MODEL_XML)
    root.set('model', 'Opposed index fingers')
    root.find('option').attrib.update(timestep=str(dt), gravity='0 0 -9.81',
                                     cone='elliptic', impratio='10')
    world = root.find('worldbody')
    for elem in list(world):
        if elem.tag != 'light':
            world.remove(elem)
    for tag in ('tendon', 'equality', 'actuator'):
        root.find(tag).clear()
    for side, sign in [('R', 1), ('L', -1)]:
        one = ET.fromstring(MODEL_XML)
        for node in one.iter():
            for key in ('name', 'site', 'joint', 'tendon1'):
                if key in node.attrib:
                    node.set(key, side + '_' + node.get(key))
            if node.tag == 'body':
                node.set('gravcomp', '1')
        base = ET.SubElement(world, 'body', name=side, pos=f'0 {sign*.063} 0',
                             euler='0 0 0' if sign == 1 else '0 0 180')
        for el in one.find('worldbody'):
            if el.tag in ('site', 'body'):
                base.append(el)
        for tag in ('tendon', 'equality', 'actuator'):
            root.find(tag).extend(one.find(tag))
        # Explicit pair coefficients avoid the default max-friction mixing rule.
        pad = base.find(f".//geom[@name='{side}_pad']")
        pad.attrib.update(contype='0', conaffinity='0', rgba='.95 .42 .12 1')
    obj = ET.SubElement(world, 'body', name='object', pos=f'0 0 {Z0}')
    ET.SubElement(obj, 'freejoint', name='free_box')
    ET.SubElement(obj, 'geom', type='box', name='box', size='.012 .013 .017',
                  mass=str(grams*.001), rgba='.91 .58 .16 1')
    shelf = ET.SubElement(world, 'body', name='shelf', mocap='true', pos=f'0 0 {SHELF}')
    ET.SubElement(shelf, 'geom', name='tray', type='box', size='.016 .011 .003',
                  rgba='.45 .54 .65 1')
    contacts = ET.SubElement(root, 'contact')
    for geom, friction in [('R_pad', mu), ('L_pad', mu), ('tray', .6)]:
        ET.SubElement(contacts, 'pair', geom1=geom, geom2='box', condim='6' if soft_pad and geom != 'tray' else '3',
                      friction=f'{friction} {friction} .002 .001 .001',
                      solref='.002 1', solimp='.999 .9999 .001')
    return mj.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))


def smooth(u):
    u = min(1., max(0., u))
    return u*u*(3-2*u)


def run(grams=25, mu=.9, dt=.0001, soft_pad=True):
    m = scene(grams, mu, dt, soft_pad)
    d = mj.MjData(m)
    ids = [m.geom(s).id for s in ('R_pad', 'L_pad', 'tray')]
    obj = d.body('object')
    stride = round(.005/dt)
    if stride < 1 or not math.isclose(stride*dt, .005):
        raise ValueError('dt must divide 5 ms')
    rows, force = [], np.zeros(6)
    minimum = [math.inf, math.inf]
    worst_drop, supported, peak, residual = 0., False, 0., 0.
    for i in range(round(DURATION/dt)+1):
        t = i*dt
        d.ctrl[:] = .004*smooth(min(t/.8, (4.1-t)/.8))
        d.mocap_pos[0, 2] = SHELF - TRAVEL*smooth((t-START)/(CLEAR-START))
        # Positions and contact forces in mj_step refer to the pre-integration state.
        if i % stride == 0:
            q = d.qpos.copy()
        mj.mj_step(m, d)
        normals = [0., 0., 0.]
        for j in range(d.ncon):
            c = d.contact[j]
            mj.mj_contactForce(m, d, j, force)
            other = c.geom1 if c.geom1 in ids else c.geom2
            normals[ids.index(other)] += force[0]
        drop = 1000*(Z0-obj.xpos[2])
        peak = max(peak, *normals[:2])
        if round(CLEAR/dt) <= i <= round(END/dt):
            worst_drop = max(worst_drop, drop)
            supported |= normals[2] > 1e-5
            for k in range(2):
                minimum[k] = min(minimum[k], normals[k])
        if i % stride == 0:
            residual = max(residual, max(abs(d.ten_length*1000-[41.64,14.5]*2)))
            rows.append(dict(time_s=round(t,6), drop_mm=drop, right_N=normals[0],
                             left_N=normals[1], tray_N=normals[2], drive_N=d.actuator_force[0],
                             tray_z_mm=d.mocap_pos[0,2]*1000, **{f'q{k}':v for k,v in enumerate(q)}))
    if any(w.number for w in d.warning) or not math.isclose(d.time,DURATION+dt,abs_tol=1e-8):
        raise RuntimeError('invalid integration')
    if not np.isfinite([list(r.values()) for r in rows]).all():
        raise RuntimeError('non-finite result')
    held = not supported and min(minimum) > 1e-5 and worst_drop <= 2.
    return rows, dict(source='simulation',mass_g=grams,mu=mu,dt_s=dt,condim=6 if soft_pad else 3,held=int(held),
                      max_drop_mm=worst_drop,min_pad_N=min(minimum),tray_loaded=int(supported),
                      peak_pad_N=peak, sampled_residual_mm=residual)


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as f:
        out = csv.DictWriter(f, fieldnames=rows[0])
        out.writeheader()
        out.writerows(rows)


if __name__ == '__main__':
    summary = []
    for mass, friction, step in itertools.product(MASS_G, FRICTION, (.0001,.00005)):
        data, metrics = run(mass, friction, step)
        summary.append(metrics)
        print(metrics, flush=True)
        if step == .0001:
            write_csv(ROOT/f'pinch_{mass}g_{friction}.csv', data)
    # Isolate sensitivity to the contact law. Geometry and tray motion stay fixed.
    for step in (.0001, .00005):
        _, metrics = run(10, .9, step, soft_pad=False)
        summary.append(metrics)
        print(metrics, flush=True)
    write_csv(ROOT/'pinch_summary.csv', summary)
