#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
生成一个"四边形选点"网页，帮你在视频帧上点选 4 个顶点，得到 --quad 坐标。

用法：
    # 从视频取第 0 帧生成选点网页
    python scripts/pick_quad.py --video /mnt/t-1/video.mp4 --frame 0 --out pick_quad.html

    # 也可以直接给一张帧图片
    python scripts/pick_quad.py --image first_frame.png --out pick_quad.html

然后打开生成的 HTML（VS Code 里右键 → Open Preview，或下载到本地浏览器打开），
按  1 左上 → 2 右上 → 3 右下 → 4 左下  的顺序点击 4 个点，
页面会实时显示坐标，并生成类似下面的命令，可直接复制：

    --quad 960 0 1920 0 1920 1080 960 1080 --size 960 1080
"""

import argparse
import base64
import os

import cv2


def parse_args():
    p = argparse.ArgumentParser(description="生成四边形选点网页")
    p.add_argument("--video", "-v", help="输入 MP4 路径")
    p.add_argument("--image", "-i", help="或直接给一张 PNG/JPG 帧")
    p.add_argument("--frame", type=int, default=0, help="取第几帧（默认 0）")
    p.add_argument("--out", "-o", default="pick_quad.html", help="输出 HTML 路径")
    return p.parse_args()


def main():
    args = parse_args()

    if args.image:
        frame = cv2.imread(args.image)
        if frame is None:
            raise SystemExit(f"无法读取图片: {args.image}")
    elif args.video:
        cap = cv2.VideoCapture(args.video)
        cap.set(cv2.CAP_PROP_POS_FRAMES, args.frame)
        ok, frame = cap.read()
        cap.release()
        if not ok:
            raise SystemExit(f"无法读取视频第 {args.frame} 帧: {args.video}")
    else:
        raise SystemExit("请提供 --video 或 --image")

    ok, buf = cv2.imencode(".png", frame)
    if not ok:
        raise SystemExit("编码帧失败")
    data_url = "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode()

    html = HTML_TEMPLATE.replace("__DATA_URL__", data_url)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(html)

    print(f"已生成: {os.path.abspath(args.out)}")
    print("打开该 HTML，按 左上→右上→右下→左下 顺序点击 4 个点即可得到 --quad 命令。")


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="zh">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>四边形选点工具</title>
<style>
  body { font-family: -apple-system, "Segoe UI", sans-serif; margin: 20px; color: #222; }
  h2 { margin-bottom: 4px; }
  .tip { color: #666; margin-top: 0; }
  #wrap { position: relative; display: inline-block; line-height: 0; }
  canvas { border: 1px solid #ccc; display: block; cursor: crosshair; }
  #info {
    margin: 12px 0; padding: 10px; background: #f4f4f4; border-radius: 6px;
    font-family: ui-monospace, monospace; font-size: 14px; white-space: pre-wrap;
    word-break: break-all;
  }
  button { margin-right: 8px; padding: 7px 14px; font-size: 14px; cursor: pointer; }
  button:disabled { opacity: 0.4; cursor: not-allowed; }
</style>
</head>
<body>
<h2>四边形选点工具</h2>
<p class="tip">按顺序点击 4 个点：<b>1 左上 → 2 右上 → 3 右下 → 4 左下</b>（选完 4 点自动停止）</p>

<div id="wrap">
  <canvas id="cv"></canvas>
</div>

<div id="info">加载中…</div>

<button onclick="reset()">重新选点</button>
<button id="copy" onclick="copyCmd()" disabled>复制 --quad 命令</button>

<script>
const IMG_SRC = "__DATA_URL__";
const img = new Image();
let pts = [];

const cv = document.getElementById('cv');
const ctx = cv.getContext('2d');

img.onload = () => {
  cv.width = img.naturalWidth;
  cv.height = img.naturalHeight;
  const maxW = Math.min(window.innerWidth - 60, 1400);
  if (img.naturalWidth > maxW) {
    cv.style.width = maxW + 'px';
    cv.style.height = Math.round(img.naturalHeight * maxW / img.naturalWidth) + 'px';
  }
  redraw();
  updateInfo();
};
img.src = IMG_SRC;

function toImageCoords(e) {
  const rect = cv.getBoundingClientRect();
  const x = Math.round((e.clientX - rect.left) * (img.naturalWidth / rect.width));
  const y = Math.round((e.clientY - rect.top) * (img.naturalHeight / rect.height));
  return [x, y];
}

cv.addEventListener('click', (e) => {
  if (pts.length >= 4) return;
  pts.push(toImageCoords(e));
  redraw();
  updateInfo();
});

function redraw() {
  ctx.drawImage(img, 0, 0);
  const lw = Math.max(2, img.naturalWidth / 400);
  if (pts.length > 1) {
    ctx.beginPath();
    ctx.moveTo(pts[0][0], pts[0][1]);
    for (let i = 1; i < pts.length; i++) ctx.lineTo(pts[i][0], pts[i][1]);
    if (pts.length === 4) ctx.closePath();
    ctx.strokeStyle = '#00ff00';
    ctx.lineWidth = lw;
    ctx.stroke();
  }
  const colors = ['#ff0000', '#00aa00', '#0000ff', '#ff8800'];
  const r = Math.max(4, img.naturalWidth / 200);
  for (let i = 0; i < pts.length; i++) {
    const [x, y] = pts[i];
    ctx.beginPath();
    ctx.arc(x, y, r, 0, 2 * Math.PI);
    ctx.fillStyle = colors[i];
    ctx.fill();
    ctx.strokeStyle = '#fff';
    ctx.lineWidth = 2;
    ctx.stroke();
    ctx.fillStyle = '#fff';
    ctx.font = Math.max(16, Math.round(img.naturalWidth / 60)) + 'px sans-serif';
    ctx.fillText(String(i + 1), x + r + 4, y - r - 4);
  }
}

function dist(a, b) {
  return Math.hypot(a[0] - b[0], a[1] - b[1]);
}

function updateInfo() {
  const el = document.getElementById('info');
  if (pts.length < 4) {
    el.textContent = '已选 ' + pts.length + '/4 个点（顺序：1左上 2右上 3右下 4左下）\\n已选坐标：\\n' +
      pts.map((p, i) => '  ' + (i + 1) + ': (' + p[0] + ', ' + p[1] + ')').join('\\n');
    return;
  }
  const [tl, tr, br, bl] = pts;
  const W = Math.round((dist(tr, tl) + dist(br, bl)) / 2);
  const H = Math.round((dist(bl, tl) + dist(br, tr)) / 2);
  const quad = pts.flat().join(' ');
  window._cmd = '--quad ' + quad + ' --size ' + W + ' ' + H;
  el.textContent = window._cmd;
  document.getElementById('copy').disabled = false;
}

function reset() {
  pts = [];
  window._cmd = null;
  document.getElementById('copy').disabled = true;
  redraw();
  updateInfo();
}

function copyCmd() {
  if (!window._cmd) return;
  if (navigator.clipboard && navigator.clipboard.writeText) {
    navigator.clipboard.writeText(window._cmd).then(() => {
      alert('已复制到剪贴板：\\n' + window._cmd);
    }).catch(() => {
      prompt('复制失败，请手动复制：', window._cmd);
    });
  } else {
    prompt('请手动复制：', window._cmd);
  }
}
</script>
</body>
</html>
"""


if __name__ == "__main__":
    main()
