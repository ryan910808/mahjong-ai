"""在回放時自動截圖，把底下「自己手牌」每一種牌面存成一張範本圖，並做出一張編號總表 contact.png。
用法：先在遊戲裡開啟回放並按播放，然後
    python collect_tiles.py 127.0.0.1:5565 120        # 裝置名稱、收集秒數（可省略，預設 90 秒）
可以跑很多次（不同局的回放），已收集過的牌不會重複存。
只讀取畫面，不做任何點擊。
"""
import io
import os
import sys
import time

import numpy as np
from PIL import Image, ImageDraw

RAW_DIR = "tiles_raw"
TILE_W, TILE_H = 86, 96        # 範本統一大小
HAND_Y = 930                   # 手牌列用來找牌邊界的那一行
DIFF_THRESHOLD = 8.5           # 容許位移後，平均像素差小於它就當作同一種牌（實測：同一種牌 ≤7.1，不同牌 ≥10.3）


def cream_mask(arr):
    return (arr.min(axis=-1) > 205) & (abs(arr[..., 0] - arr[..., 1]) < 30) & (abs(arr[..., 1] - arr[..., 2]) < 40)


def hand_tiles(img):
    """回傳 [(x座標, 範本圖)]：底下手牌列每張牌的位置與裁切圖（已統一大小）。"""
    arr = np.array(img.convert("RGB")).astype(int)
    xs = np.where(cream_mask(arr[HAND_Y]))[0]
    out, pos = [], 0
    while True:
        nxt = xs[xs >= pos]
        if len(nxt) == 0:
            break
        x0 = int(nxt[0])
        pos = x0 + 93
        if x0 + 90 >= arr.shape[1]:
            continue
        col = cream_mask(arr[880:1062, x0 + 3])            # 左邊緣沒有圖案，用來找這張牌的上緣（被點起的牌會比較高）
        ys = np.where(col)[0]
        if len(ys) < 60:
            continue
        top = 880 + int(ys.min())
        crop = img.convert("RGB").crop((x0 + 2, top + 2, x0 + 2 + TILE_W, top + 2 + TILE_H))
        c = np.array(crop).astype(int)
        yellow = ((c[..., 0] > 200) & (c[..., 1] > 150) & (c[..., 2] < 90)).sum()
        if yellow > 25:                                     # 有游標/箭頭蓋在牌上，不要
            continue
        out.append((x0, crop))
    return out


def diff(a, b, r=3):
    """容許上下左右各位移 r 像素後的最小平均像素差（裁切位置有 1~2 像素誤差也能認出同一種牌）"""
    a = np.array(a).astype(np.float32)
    b = np.array(b).astype(np.float32)
    h, w, _ = a.shape
    core = a[r:h - r, r:w - r]
    best = 1e9
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            best = min(best, float(np.abs(core - b[r + dy:h - r + dy, r + dx:w - r + dx]).mean()))
    return best


def load_library():
    lib = []
    if os.path.isdir(RAW_DIR):
        for fn in sorted(os.listdir(RAW_DIR)):
            if fn.endswith(".png"):
                lib.append((fn, Image.open(os.path.join(RAW_DIR, fn)).convert("RGB")))
    return lib


def add_frame(img, lib):
    new = 0
    for _, crop in hand_tiles(img):
        if all(diff(crop, t) > DIFF_THRESHOLD for _, t in lib):
            fn = f"tile_{len(lib):03d}.png"
            os.makedirs(RAW_DIR, exist_ok=True)
            crop.save(os.path.join(RAW_DIR, fn))
            lib.append((fn, crop))
            new += 1
    return new


def contact_sheet(lib, path="contact.png", cols=10):
    cw, ch = TILE_W + 10, TILE_H + 26
    rows = (len(lib) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * cw, max(rows, 1) * ch), (40, 60, 50))
    d = ImageDraw.Draw(sheet)
    for i, (fn, t) in enumerate(lib):
        x, y = (i % cols) * cw + 5, (i // cols) * ch + 20
        sheet.paste(t, (x, y))
        d.text((x + 2, y - 16), f"#{int(fn[5:8])}", fill=(255, 255, 0))
    sheet.save(path)


def main():
    import adbtool
    dev = sys.argv[1] if len(sys.argv) > 1 else None
    seconds = float(sys.argv[2]) if len(sys.argv) > 2 else 90
    devs = adbtool.dedupe(adbtool.reconnect())
    if dev is None:
        if len(devs) != 1:
            sys.exit(f"請指定裝置，例如：python collect_tiles.py {devs[0] if devs else '127.0.0.1:5565'} 120")
        dev = devs[0]
    lib = load_library()
    print(f"已有 {len(lib)} 種牌，開始收集 {seconds:.0f} 秒（請確認回放正在播放）……")
    t0, frames = time.time(), 0
    while time.time() - t0 < seconds:
        img = Image.open(io.BytesIO(adbtool.screencap(dev)))
        frames += 1
        n = add_frame(img, lib)
        if n:
            print(f"  第 {frames} 張畫面：新增 {n} 種，目前共 {len(lib)} 種")
        time.sleep(0.3)
    contact_sheet(lib)
    print(f"完成：共 {len(lib)} 種牌，總表已存成 contact.png（範本在 {RAW_DIR} 資料夾）")


if __name__ == "__main__":
    main()
