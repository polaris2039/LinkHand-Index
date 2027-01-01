"""Render two logged MuJoCo trajectories side by side. Requires Pillow and ffmpeg."""
import csv
from pathlib import Path
import subprocess
import os
from functools import lru_cache

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pinch import ROOT, scene

W, H = 1600, 900
PW, PH = 752, 486
MUS = (.25, .5)


def load(mu):
    with (ROOT / f'pinch_25g_{mu}.csv').open(encoding='utf-8') as f:
        return [{k:float(v) for k,v in r.items()} for r in csv.DictReader(f)]


class View:
    def __init__(self, mu):
        m = self.m = scene(25, mu, .0001)
        m.vis.global_.offwidth, m.vis.global_.offheight = PW, PH
        m.vis.quality.offsamples = 4
        m.vis.quality.shadowsize = 1024
        m.vis.headlight.ambient[:] = [.38]*3
        m.vis.headlight.diffuse[:] = [.47]*3
        self.d = mj.MjData(m)
        self.render = mj.Renderer(m,height=PH,width=PW)
        self.camera = mj.MjvCamera()
        self.camera.lookat[:] = (0,0,.035)
        self.camera.elevation, self.camera.azimuth = -12, 181
        self.camera.distance = .162
        self.data = load(mu)

    def frame(self, idx):
        r = self.data[idx]
        self.d.qpos[:] = [r[f'q{i}'] for i in range(self.m.nq)]
        self.d.mocap_pos[0,2] = r['tray_z_mm']/1000
        mj.mj_forward(self.m,self.d)
        self.render.update_scene(self.d,camera=self.camera)
        self.render.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = False
        return Image.fromarray(self.render.render())


@lru_cache(None)
def font(size, bold):
    name = 'Bold' if bold else 'Regular'
    return ImageFont.truetype(os.getenv('PINCH_FONT',f'/usr/share/fonts/opentype/noto/NotoSansCJK-{name}.ttc'), size, index=0)


def compose(views, idx, final=False):
    im = Image.new('RGB',(W,H),'#091420')
    draw = ImageDraw.Draw(im)
    white, sub, blue = '#f0f6ff','#a8c1d3','#7de7ef'
    def txt(x,y,s,size,fill=white,bold=False,anchor='lm'):
        draw.text((x,y),s,fill=fill,font=font(size,bold),anchor=anchor)
    t = idx/200
    txt(38,51,'托台下降后，方块还能夹住吗？',39,white,True)
    txt(1550,49,'LinkHand   /   MuJoCo     ·     25 g     ·     1/3 倍速',25,sub,False,'rm')
    for i,v in enumerate(views):
        x=32+i*784
        r=v.data[idx]
        color=['#ffae72','#70e5c6'][i]
        draw.rounded_rectangle((x,106,x+PW,737),20,'#132536')
        txt(x+32,147,f'指尖摩擦系数   {MUS[i]:.2f}',28,color,True)
        if final or 1.3 <= t <= 3.3:
            txt(x+PW-30,147,('落回托台' if r['tray_N']>1e-5 else '悬空'),27,white,True,'rm')
        # Reproject logged joint positions through the same MuJoCo model.
        raw=np.asarray(v.frame(idx))
        grid=Image.new('RGB',(PW,PH),'#0e1e2c')
        g=ImageDraw.Draw(grid)
        for j in range(0,PW,40):
            g.line((j,0,j,PH),fill='#142838')
        for j in range(0,PH,40):
            g.line((0,j,PW,j),fill='#142838')
        fg=Image.fromarray(raw)
        grid.paste(fg, (0,0), Image.fromarray((raw.max(axis=2)>0).astype('uint8')*255))
        im.paste(grid,(x,187))
        txt(x+26,705,'下落',21,sub)
        txt(x+90,705,f"{max(0.,r['drop_mm']):.2f} mm",24,white,True)
        txt(x+380,705,'托台法向力',21,sub)
        txt(x+515,705,f"{r['tray_N']:.3f} N",24,white,True)
    if final:
        txt(40,795,'回看保持阶段  1.3–3.3 s',29,blue,True)
        txt(40,851,'左侧方块下落约 12 mm，右侧全程由双指夹持。结果只适用于这组仿真参数。',26,white)
    else:
        phase=('双指合拢' if t<1 else '托台下降 12 mm' if t<1.3 else '观察 2 秒' if t<3.3 else '双指松开')
        txt(40,790,phase,29,blue,True)
        txt(1555,790,f'仿真时间    {t:.2f}  /  4.20 s',24,sub,False,'rm')
        draw.rounded_rectangle((40,842,1555,850),4,'#29465a')
        draw.rectangle((40+1515*1.3/4.2,842,40+1515*3.3/4.2,850),fill='#32655f')
        pos=40+1515*idx/840
        draw.rounded_rectangle((40,842,pos+1,850),4,blue)
        draw.ellipse((pos-8,838,pos+8,854),fill=white)
    return im


def main():
    views=[View(mu) for mu in MUS]
    out=ROOT/'LinkHand-Pinch.mp4'
    args=['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24',
          '-s',f'{W}x{H}','-r','25','-i','-','-an','-vcodec','libx264','-crf','17',
          '-pix_fmt','yuv420p','-movflags','+faststart',str(out)]
    try:
        with subprocess.Popen(args,stdin=subprocess.PIPE) as proc:
            for i in range(316):
                proc.stdin.write(compose(views,round(i*840/315)).tobytes())
            summary=compose(views,460,True).tobytes()
            for _ in range(75):
                proc.stdin.write(summary)
        if proc.returncode:
            raise RuntimeError('ffmpeg failed')
    finally:
        for view in views:
            view.render.close()


if __name__=='__main__':
    main()
