#!/usr/bin/env python3
"""
Python 粒子光影动画复现版
原理: 用 numpy 向量化生成数千个粒子坐标 -> 按场景公式分布(极光带/星系旋臂/圣诞树锥形/文字蒙版采样)
      -> 加色叠加(splat)到深色渐变背景 -> 高斯模糊混合出辉光 -> 逐帧喂给 ffmpeg 编码 MP4。
用法:
  pip install numpy Pillow   # 还需要系统装有 ffmpeg
  python particle_animation.py --scene aurora --seconds 10 --out aurora.mp4
  python particle_animation.py --scene galaxy --seconds 10 --out galaxy.mp4
  python particle_animation.py --scene tree   --seconds 10 --out tree.mp4
  python particle_animation.py --scene text --text "HELLO" --seconds 6 --out text.mp4
  python particle_animation.py --scene tree --image tree.png   # 只出静帧图
改颜色: 改各场景函数里的 palette / green / gold; 改粒子数: --particles; 改尺寸: --width --height
"""
import argparse, math, subprocess, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

def bg(w, h, top=(4, 6, 24), bottom=(10, 4, 32)):
    t = np.linspace(0, 1, h)[:, None, None]
    arr = np.array(top)[None, None, :] * (1 - t) + np.array(bottom)[None, None, :] * t
    return np.repeat(arr, w, axis=1).astype(np.float32)

def stars(arr, n=500, seed=1):
    r = np.random.default_rng(seed); h, w = arr.shape[:2]
    x = r.integers(0, w, n); y = r.integers(0, h, n)
    arr[y, x] += r.uniform(40, 180, n)[:, None] * np.array([0.8, 0.9, 1.0])
    return arr

def splat(arr, xs, ys, cols, radius=1):
    """把粒子颜色加色叠加到画布,中心全亮、邻域衰减,形成光点。"""
    h, w = arr.shape[:2]
    xi = np.clip(xs.astype(int), 0, w - 1); yi = np.clip(ys.astype(int), 0, h - 1)
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            fall = 1.0 if dx == 0 and dy == 0 else 0.35
            np.add.at(arr, (np.clip(yi + dy, 0, h - 1), np.clip(xi + dx, 0, w - 1)), cols * fall)
    return arr

def finish(arr):
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    return Image.blend(img, img.filter(ImageFilter.GaussianBlur(6)), 0.45)  # 辉光

def aurora(w, h, t=0.0, n=5600):
    """极光: 3条正弦波带,粒子沿带分布,颜色绿->蓝->紫。t 推进相位即流动。"""
    arr = stars(bg(w, h), 450, 3); r = np.random.default_rng(7)
    u = r.random(n); band = r.choice(3, n); xs = u * w
    ys = h * (0.30 + 0.16 * band) + np.sin(u * 9 + band * 1.7 + t * 1.6) * h * 0.075 + r.normal(0, h * 0.035, n)
    cols = np.zeros((n, 3), np.float32)
    for i, c in enumerate([(40, 230, 170), (60, 170, 255), (170, 90, 255)]):
        m = band == i; cols[m] = np.array(c) * r.uniform(0.7, 1.6, (m.sum(), 1))
    return finish(splat(arr, xs, ys, cols))

def galaxy(w, h, t=0.0, n=6500):
    """星系: 半径开方分布保证中心密,角度随半径扭转成旋臂,内暖外冷。"""
    arr = stars(bg(w, h, (3, 4, 18), (16, 6, 36)), 600, 5); r = np.random.default_rng(11)
    R = min(w, h) * 0.46; rad = np.sqrt(r.random(n)) * R
    ang = r.choice(3, n) * (2 * math.pi / 3) + rad / R * 2.6 + t * 0.25 + r.normal(0, 0.16, n)
    xs = w / 2 + np.cos(ang) * rad * 1.55; ys = h / 2 + np.sin(ang) * rad * 0.72
    mix = np.clip(rad / R, 0, 1)[:, None]
    cols = (np.array([255, 205, 140]) * (1 - mix) + np.array([110, 170, 255]) * mix) * r.uniform(0.6, 1.5, (n, 1))
    return finish(splat(arr, xs, ys, cols.astype(np.float32)))

def tree(w, h, t=0.0, n=5200):
    """圣诞树: v 从树顶到树底,横向半宽随 v 线性变宽=锥形;12%粒子染金色当装饰灯。"""
    arr = stars(bg(w, h, (3, 10, 20), (6, 20, 26)), 400, 9); r = np.random.default_rng(13)
    v = r.random(n) ** 0.8
    xs = w / 2 + r.uniform(-1, 1, n) * v * w * 0.20
    ys = h * 0.14 + v * h * 0.68 + r.normal(0, 3, n)
    cols = np.tile(np.array([50, 230, 150], np.float32), (n, 1)) * r.uniform(0.7, 1.6, (n, 1))
    cols[r.random(n) > 0.88] = [255, 200, 80]
    img = finish(splat(arr, xs, ys, cols)); d = ImageDraw.Draw(img)
    cx, cy, R = w / 2, h * 0.11, 26; pts = []
    for i in range(10):
        rr = R if i % 2 == 0 else R * 0.45; a = -math.pi / 2 + i * math.pi / 5
        pts.append((cx + rr * math.cos(a), cy + rr * math.sin(a)))
    d.polygon(pts, fill=(255, 220, 120))
    return img

def text_points(text, w, h, n):
    """把文字渲染成蒙版,采样亮像素坐标作为粒子目标点(Logo/文字揭示的核心)。"""
    mask = Image.new("L", (w, h), 0); d = ImageDraw.Draw(mask)
    size = int(h * 0.32)
    while size > 10:
        try: font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", size)
        except OSError: font = ImageFont.load_default(); break
        if d.textlength(text, font=font) < w * 0.86: break
        size -= 8
    tw = d.textlength(text, font=font)
    d.text(((w - tw) / 2, h * 0.34), text, font=font, fill=255)
    ys, xs = np.nonzero(np.asarray(mask) > 128)
    r = np.random.default_rng(21); idx = r.choice(len(xs), n, replace=True)
    return xs[idx].astype(np.float32), ys[idx].astype(np.float32)

def make_text_scene(text):
    cache = {}
    def scene(w, h, t=0.0, n=6000):
        if (w, h, n) not in cache:
            tx, ty = text_points(text, w, h, n); r = np.random.default_rng(23)
            cache[(w, h, n)] = (tx, ty, r.uniform(0, w, n), r.uniform(0, h, n))
        tx, ty, sx, sy = cache[(w, h, n)]
        k = min(1.0, t / 2.5); k = 1 - (1 - k) ** 3          # 缓动汇聚
        xs = sx + (tx - sx) * k; ys = sy + (ty - sy) * k
        cols = np.tile(np.array([120, 220, 255], np.float32), (n, 1)) * (0.6 + 0.9 * k)
        return finish(splat(stars(bg(w, h), 400, 5), xs, ys, cols))
    return scene

SCENES = {"aurora": aurora, "galaxy": galaxy, "tree": tree}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", choices=[*SCENES, "text"], default="aurora")
    ap.add_argument("--text", default="HELLO")
    ap.add_argument("--seconds", type=float, default=10)
    ap.add_argument("--width", type=int, default=1280); ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--fps", type=int, default=20); ap.add_argument("--particles", type=int, default=6000)
    ap.add_argument("--out", default="particle.mp4"); ap.add_argument("--image", default="")
    a = ap.parse_args()
    fn = make_text_scene(a.text) if a.scene == "text" else SCENES[a.scene]
    if a.image:
        fn(a.width, a.height, t=2.0, n=a.particles).save(a.image); print("saved", a.image); return
    proc = subprocess.Popen(["ffmpeg", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{a.width}x{a.height}", "-r", str(a.fps), "-i", "-", "-an",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-preset", "medium", a.out],
        stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for f in range(int(a.fps * a.seconds)):
        proc.stdin.write(np.asarray(fn(a.width, a.height, t=f / a.fps, n=a.particles)).tobytes())
    proc.stdin.close(); proc.wait()
    print("saved", a.out, "rc", proc.returncode)
    sys.exit(proc.returncode)

if __name__ == "__main__":
    main()
