"""一行指令截圖：python snap.py 檔名
例：python snap.py replay_late   →  在目前資料夾產生 replay_late.png
裝置位址與 adb 位置可在下面修改。"""
import subprocess
import sys

DEVICE = "127.0.0.1:5575"
ADB = r"C:\platform-tools\adb.exe"


def run(*args):
    r = subprocess.run([ADB, "-s", DEVICE, *args], capture_output=True, text=True)
    if r.returncode != 0:
        print("ADB 指令失敗：", r.stderr.strip() or r.stdout.strip())
        print("請確認 BlueStacks 開著，並先在 C:\\platform-tools 執行：adb connect", DEVICE)
        sys.exit(1)
    return r.stdout


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else "shot"
    run("shell", "screencap", "-p", "/sdcard/_snap.png")
    run("pull", "/sdcard/_snap.png", f"{name}.png")
    print(f"已儲存 {name}.png")


if __name__ == "__main__":
    main()
