"""Simulation only. Samples are taken before integration. No device interfaces."""
import csv
import math
from pathlib import Path
from html import escape
from xml.etree import ElementTree as ET
import mujoco as mj

ROOT = Path(__file__).resolve().parent
CASES = ('free', 'block', 'hold')


MODEL_XML = '''<mujoco model="Single index finger | ideal slider">
  <compiler angle="degree"/>
  <option timestep="0.0001" gravity="0 0 0" integrator="implicitfast" iterations="80" tolerance="1e-12"/>
  <default>
    <geom type="capsule" size=".003" contype="0" conaffinity="0" rgba=".14 .4 .51 1"/>
    <site size=".001" rgba=".95 .42 .08 1"/>
    <equality solref=".0005 1" solimp=".999 .999 .001"/>
  </default>
  <worldbody>
    <light pos=".25 -.1 .25" dir="-1 0 -1"/>
    <camera name="side" pos=".18 -.03 .035" xyaxes="0 1 0 0 0 1" fovy="43"/>
    <geom name="stop" type="box" pos="0 -.056 .06" size=".012 .006 .04" contype="1" conaffinity="1" rgba=".83 .55 .20 .75" solref=".002 1" friction=".3 .001 .0001"/>
    <site name="A" pos="0 .0052 .0015"/>
    <body name="proximal">
      <joint name="mcp" type="hinge" axis="1 0 0" damping=".00015"/>
      <geom fromto="0 0 0 0 0 .04" mass=".012"/>
      <site name="C" pos="0 .0062 -.002"/>
      <body name="middle" pos="0 0 .04" axisangle="1 0 0 -0.00113190909476">
        <joint name="pip" type="hinge" axis="1 0 0" damping=".0001" ref="-0.00113190909476"/>
        <geom fromto="0 0 0 0 0 .025" mass=".007"/>
        <site name="B" pos="0 -.00435 .00203"/>
        <body name="distal" pos="0 0 .025" axisangle="1 0 0 15">
          <geom fromto="0 0 0 0 0 .021" mass=".004"/>
          <geom name="pad" type="sphere" pos="0 0 .021" size=".004" mass=".001" contype="1" conaffinity="1" solref=".002 1" friction=".3 .001 .0001" rgba=".09 .6 .48 1"/>
          <site name="tip" pos="0 0 .021"/>
        </body>
      </body>
    </body>
    <body name="slider" pos="0 .00420 -.01636140661634507">
      <joint name="stroke" type="slide" axis="0 0 1"/>
      <geom type="box" size=".003 .003 .004" mass=".008" rgba=".1 .65 .6 1"/>
      <site name="S"/>
    </body>
  </worldbody>
  <tendon>
    <spatial name="AB" width=".0009"><site site="A"/><site site="B"/></spatial>
    <spatial name="SC" width=".0009"><site site="S"/><site site="C"/></spatial>
  </tendon>
  <equality>
    <tendon name="coupler" tendon1="AB"/>
    <tendon name="pushrod" tendon1="SC"/>
  </equality>
  <actuator>
    <position name="motor" joint="stroke" kp="3000" kv="110" ctrllimited="true" ctrlrange="0 .004" forcelimited="true" forcerange="-5 5"/>
  </actuator>
</mujoco>
'''


def command(t):
    u = max(0., min(1., t / 0.8, (2.0 - t) / 0.8))
    return 0.004 * u**2 * (3 - 2*u)


def trial(case, dt=0.0001):
    if case not in CASES:
        raise ValueError(case)
    root = ET.fromstring(MODEL_XML)
    world = root.find('worldbody')
    if case == 'free':
        world.remove(world.find('geom[@name="stop"]'))
    m = mj.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))
    m.opt.timestep = dt
    d = mj.MjData(m)
    stride = round(.005 / dt)
    if stride < 1 or not math.isclose(stride*dt,.005):
        raise ValueError('time step must divide 5 ms')
    trace = []
    first = limit = None
    closure = 0.
    for i in range(round(2.4/dt)+1):
        t = i * dt
        target = command(t)
        d.ctrl[0] = min(target,limit) if limit is not None else target
        # Only the pad and stop can collide. mj_step evaluates contacts at
        # the start of the step and advances qpos. Keep the pre-step state.
        angle, distal, s = d.qpos
        mj.mj_step(m, d)
        if d.ncon and first is None:
            first = t
            if case == 'hold':
                limit = float(s)  # latched for the following step
        err = max(abs(d.ten_length[0]*1000-41.64),abs(d.ten_length[1]*1000-14.50))
        closure = max(closure,err)
        if i % stride == 0:
            tip = d.site('tip').xpos
            trace.append(dict(source='simulation',case=case,time_s=round(t,6),
                goal_mm=target*1000,command_mm=d.ctrl[0]*1000,stroke_mm=s*1000,
                mcp_deg=math.degrees(angle),pip_deg=math.degrees(distal),
                tip_y_mm=tip[1]*1000,tip_z_mm=tip[2]*1000,
                contact=int(d.ncon>0),drive_N=d.actuator_force[0],closure_mm=err))
    if any(w.number for w in d.warning) or not math.isclose(d.time,2.4+dt,abs_tol=1e-9):
        raise RuntimeError('simulation warning or time reset')
    if not all(math.isfinite(float(v)) for r in trace for k,v in r.items() if k not in ('source','case')):
        raise ValueError('non-finite result')
    sample = trace[200]
    return trace,dict(source='simulation',case=case,step_s=dt,first_contact_s=first,
                      stroke_at_1s_mm=sample['stroke_mm'],drive_at_1s_N=sample['drive_N'],
                      peak_link_residual_mm=closure,final_stroke_mm=trace[-1]['stroke_mm'])


def save(name, rows):
    with (ROOT/name).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def draw_comparison(root):
    with (root/'simulation.csv').open(encoding='utf-8',newline='') as f:
        data=list(csv.DictReader(f))
    assert all(r['source']=='simulation' for r in data)
    ink,muted='#153449','#486374'
    scenarios=[('free','无挡块','#007970'),('block','接触后保留原指令','#bb5327'),('hold','接触后保持行程','#5057aa')]
    svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="648" viewBox="0 0 1080 648">',
         '<rect width="1080" height="648" fill="#f6f9fb"/>',
         '<g font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif">']
    def text(x,y,t,size=16,c=ink,w=400,anchor='start'):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{c}" font-weight="{w}" text-anchor="{anchor}">{escape(t)}</text>')
    def path(pts,color,sw=2.5):
        p=' '.join(f'{x:.2f},{y:.2f}' for x,y in pts)
        svg.append(f'<polyline points="{p}" fill="none" stroke="{color}" stroke-linejoin="round" stroke-width="{sw}" stroke-linecap="round"/>')
    text(32,48,'指尖碰到挡块后，滑块还在用力吗？',28,ink,700)
    text(1048,46,'MuJoCo   /   单指仿真',17,muted,500,'end')
    text(34,84,'三个工况都从 0 mm 推进，原计划行程为 4 mm。下图取第 1 秒的状态。',18,muted)
    for i,(case,title,color) in enumerate(scenarios):
        left=30+i*345
        rows=[r for r in data if r['case']==case]
        r=rows[200]
        assert float(r['time_s'])==1.
        svg.append(f'<rect x="{left}" y="112" rx="12" width="329" height="460" fill="#fff" stroke="#dbe5eb"/>')
        text(left+20,151,title,21,color,700)
        def pt(p):return (left+252+2.24*p.real,400-2.24*p.imag)
        if case!='free':
            x,z=pt(complex(-62,100))
            svg.append(f'<rect x="{x}" y="{z}" width="26.88" height="179.2" fill="#ebd9b2" stroke="#b58c41"/>')
            text(x-8,211,'挡块',15,'#8a5f19',400,'end')
        a=math.radians(float(r['mcp_deg']))
        b=a+math.radians(float(r['pip_deg']))
        p=40j*complex(math.cos(a),math.sin(a))
        q=p+25j*complex(math.cos(b),math.sin(b))
        tip=complex(float(r['tip_y_mm']),float(r['tip_z_mm']))
        start=complex(-5.43430533,85.28454972)
        path([pt(0),pt(65j),pt(start)],'#dbe5eb',13)
        path([pt(complex(float(row['tip_y_mm']),float(row['tip_z_mm']))) for row in rows[:201]],'#94acbb',1.4)
        path([pt(0),pt(p),pt(q),pt(tip)],color,14)
        for j in (0,p,q,tip):
            x,y=pt(j)
            svg.append(f'<circle cx="{x}" cy="{y}" r="{7.46 if j==tip else 5}" fill="white" stroke="{color}" stroke-width="3"/>')
        path([(left+17,421),(left+311,421)],'#e0e8ec',1)
        for k,(name,key,unit) in enumerate([('控制指令','command_mm','mm'),('滑块位置','stroke_mm','mm'),('驱动器输出','drive_N','N')]):
            y=459+40*k
            val=float(r[key])
            text(left+19,y,name,17,muted)
            text(left+308,y,('约 0' if abs(val)<.001 else f'{val:.3f}')+' '+unit,19,color if k==2 else ink,600,'end')
    text(33,608,'两组有挡块的手指几乎停在同一位置，驱动器输出却不同。5 N 是人为设定的驱动力上限。',17,ink)
    text(33,633,'浅灰色为初始姿态，细线为指尖轨迹。图中省略滑块和连杆。驱动器输出与指尖接触力是两个不同的量。',15,muted)
    svg.append('</g></svg>')
    (root/'comparison.svg').write_text('\n'.join(svg),encoding='utf-8')


if __name__ == '__main__':
    history,summary = [],[]
    for step in (.0001, .00005):
        for case in CASES:
            rows, result = trial(case,step)
            if step==.0001:
                history.extend(rows)
            summary.append(result)
            print(result)
    save('simulation.csv',history)
    save('summary.csv',summary)
    draw_comparison(ROOT)
