"""錄製牌局畫面：您照平常的方式玩（手動打牌），工具在旁邊每 0.5 秒截一次圖，畫面有明顯變化才存檔，
最後做成編號縮圖總表，讓我看出「輪到打牌 / 吃碰槓按鈕 / 結算畫面 / 繼續按鈕」各長什麼樣。
只讀取畫面，不做任何點擊。

用法：python record_frames.py 127.0.0.1:5565 600      # 裝置位址、錄製秒數（預設 300 秒）
輸出：frames\f0001.png ...（完整畫面）與 sheet_01.png, sheet_02.png ...（每張 20 格縮圖總表）
"""
import io
import os
import sys
import time

import numpy as np
from PIL import Image, ImageDraw

OUT = "frames"
CHANGE = 4.0        # 與上一張存下的畫面平均差異超過這個值才存
THUMB = (256, 144)


def is_new(prev_small, img):
    small = np.array(img.convert("RGB").resize((96, 54))).astype(np.int16)
    if prev_small is None or float(np.abs(small - prev_small).mean()) > CHANGE:
        return True, small
    return False, prev_small


def make_sheets(files, per_sheet=20, cols=5):
    pages = []
    for p in range(0, len(files), per_sheet):
        chunk = files[p:p + per_sheet]
        rows = (len(chunk) + cols - 1) // cols
        sheet = Image.new("RGB", (cols * (THUMB[0] + 8), rows * (THUMB[1] + 24)), (30, 30, 30))
        d = ImageDraw.Draw(sheet)
        for k, fn in enumerate(chunk):
            x, y = (k % cols) * (THUMB[0] + 8) + 4, (k // cols) * (THUMB[1] + 24) + 20
            sheet.paste(Image.open(os.path.join(OUT, fn)).convert("RGB").resize(THUMB), (x, y))
            d.text((x, y - 16), fn.replace(".png", ""), fill=(255, 255, 0))
        name = f"sheet_{p // per_sheet + 1:02d}.png"
        sheet.save(name)
        pages.append(name)
    return pages


def main():
    import adbtool
    dev = sys.argv[1] if len(sys.argv) > 1 else None
    seconds = float(sys.argv[2]) if len(sys.argv) > 2 else 300
    devs = adbtool.dedupe(adbtool.reconnect())
    if dev is None:
        if len(devs) != 1:
            sys.exit(f"請指定裝置，例如：python record_frames.py {devs[0] if devs else '127.0.0.1:5565'} 600")
        dev = devs[0]
    os.makedirs(OUT, exist_ok=True)
    n, prev, t0 = 0, None, time.time()
    print(f"開始錄製 {seconds:.0f} 秒，請照平常的方式玩（您手動打牌）。要提早結束請按 Ctrl+C。")
    try:
        while time.time() - t0 < seconds:
            img = Image.open(io.BytesIO(adbtool.screencap(dev)))
            new, prev = is_new(prev, img)
            if new:
                n += 1
                img.convert("RGB").save(os.path.join(OUT, f"f{n:04d}.png"))
                if n % 10 == 0:
                    print(f"  已存 {n} 張畫面")
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("已手動結束錄製。")
    files = sorted(f for f in os.listdir(OUT) if f.endswith(".png"))
    pages = make_sheets(files)
    print(f"完成：共 {len(files)} 張畫面，縮圖總表：{', '.join(pages)}")


if __name__ == "__main__":
    main()
