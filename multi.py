"""一次替所有在線的模擬器各開一個 bot 視窗。
用法：python multi.py            （試跑，不點擊）
      python multi.py --live     （實跑；只要輸入一次 CONFIRM）
其他參數（--model、--save-turns）會原樣傳給每個 bot。每個模擬器的紀錄分開存：logs\\results_<裝置>.csv
"""
import subprocess
import sys

import adbtool


def main():
    extra = [a for a in sys.argv[1:]]
    devs = adbtool.dedupe(adbtool.reconnect())
    if not devs:
        sys.exit("找不到任何在線的模擬器。")
    print("找到裝置：", ", ".join(devs))
    if "--live" in extra:
        print("將對以上每一個模擬器『真的點擊』。同桌的人都必須知道這是機器人。")
        if input("確認請輸入 CONFIRM 並按 Enter：").strip() != "CONFIRM":
            sys.exit("已取消。")
        extra.append("--confirmed")
    flags = subprocess.CREATE_NEW_CONSOLE if sys.platform == "win32" else 0
    for d in devs:
        subprocess.Popen([sys.executable, "bot.py", "--dev", d] + extra, creationflags=flags)
        print("已啟動：", d)
    print("每個 bot 在自己的視窗執行；關掉該視窗或在裡面按 Ctrl+C 就停止。")


if __name__ == "__main__":
    main()
