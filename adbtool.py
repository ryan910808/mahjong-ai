"""ADB 小工具：自動連線 / 重連 BlueStacks，並截圖。以後不用再手動 adb connect。

用法（在任何資料夾都行）：
    python adbtool.py                    重新連線，列出所有在線裝置，並各截一張圖 (dev_<裝置名>.png)
    python adbtool.py snap 檔名          重新連線後，截一張圖存成 檔名.png（只有一個裝置在線時自動選它）
    python adbtool.py snap 檔名 裝置名   指定裝置
BlueStacks 重開、重開機後，直接再執行同一行就好，位址換了也會自動找。
"""
import os
import re
import shutil
import socket
import subprocess
import sys

ADB_CANDIDATES = [r"C:\platform-tools\adb.exe", r"C:\Program Files\BlueStacks_nxt\HD-Adb.exe"]
CONF_CANDIDATES = [r"C:\ProgramData\BlueStacks_nxt\bluestacks.conf",
                   r"C:\ProgramData\BlueStacks_nxt_cn\bluestacks.conf"]
_adb_path = None


def get_adb():
    global _adb_path
    if _adb_path is None:
        for p in ADB_CANDIDATES:
            if os.path.exists(p):
                _adb_path = p
                break
        else:
            _adb_path = shutil.which("adb")
        if not _adb_path:
            sys.exit("找不到 adb.exe。請確認 C:\\platform-tools\\adb.exe 存在。")
    return _adb_path


def run(args, device=None, timeout=30):
    cmd = [get_adb()] + (["-s", device] if device else []) + list(args)
    try:
        return subprocess.run(cmd, capture_output=True, timeout=timeout)
    except subprocess.TimeoutExpired:          # 卡住就當作失敗，不要讓整個程式當掉
        return subprocess.CompletedProcess(cmd, -1, b"", b"timeout")


def port_open(port, host="127.0.0.1", wait=1.0):
    try:
        with socket.create_connection((host, port), timeout=wait):
            return True
    except OSError:
        return False


def text(args, device=None):
    r = run(args, device)
    return (r.stdout or b"").decode("utf-8", "ignore")


def bluestacks_ports():
    """從 BlueStacks 設定檔讀出各個實例的 ADB 連接埠（讀不到就回傳空清單）。"""
    ports = set()
    for p in CONF_CANDIDATES:
        if os.path.exists(p):
            with open(p, encoding="utf-8", errors="ignore") as f:
                ports |= {int(x) for x in re.findall(r'adb_port="(\d+)"', f.read())}
    return sorted(ports)


def parse_devices(out):
    res = []
    for line in out.splitlines()[1:]:
        parts = line.split()
        if len(parts) == 2:
            res.append((parts[0], parts[1]))
    return res


def devices():
    return parse_devices(text(["devices"]))


def reconnect():
    """啟動 adb、連上所有 BlueStacks 實例、清掉失效連線。回傳在線裝置名稱清單。"""
    run(["start-server"])
    ports = [p for p in bluestacks_ports() if port_open(p)]     # 只連真的有在聽的連接埠
    for port in ports:
        run(["connect", f"127.0.0.1:{port}"], timeout=10)
    ds = devices()
    for name, state in ds:
        if state == "offline" and ":" in name:
            run(["disconnect", name])
    if any(state == "offline" for _, state in devices()):      # 還有失效的 → 整個重啟一次
        run(["kill-server"])
        run(["start-server"])
        for port in ports:
            run(["connect", f"127.0.0.1:{port}"], timeout=10)
    return [name for name, state in devices() if state == "device"]


def dedupe(devs):
    """BlueStacks 會把同一個模擬器登記兩次：emulator-N 與 127.0.0.1:(N+1)。只留 127.0.0.1 那個。"""
    out = []
    for d in devs:
        m = re.fullmatch(r"emulator-(\d+)", d)
        if m and f"127.0.0.1:{int(m.group(1)) + 1}" in devs:
            continue
        out.append(d)
    return out


def screencap(device):
    r = run(["exec-out", "screencap", "-p"], device, timeout=20)
    if not r.stdout.startswith(b"\x89PNG"):
        raise RuntimeError(f"裝置 {device} 截圖失敗：{(r.stderr or b'').decode('utf-8', 'ignore')[:200]}")
    return r.stdout


def screen_size(device):
    m = re.search(r"(\d+)x(\d+)", text(["shell", "wm", "size"], device))
    return (int(m.group(1)), int(m.group(2))) if m else None


def safe(name):
    return re.sub(r"[^0-9A-Za-z]+", "_", name)


def main():
    args = sys.argv[1:]
    devs = dedupe(reconnect())
    if not devs:
        sys.exit("沒有在線的裝置。請確認 BlueStacks 開著、ADB 選項已開啟，再執行一次。")
    if args and args[0] == "snap":
        name = args[1] if len(args) > 1 else "shot"
        dev = args[2] if len(args) > 2 else None
        if dev is None:
            if len(devs) > 1:
                print("有多個在線裝置，請指定其中一個：")
                for d in devs:
                    print(f"   python adbtool.py snap {name} {d}")
                sys.exit(1)
            dev = devs[0]
        with open(f"{name}.png", "wb") as f:
            f.write(screencap(dev))
        print(f"已儲存 {name}.png（裝置：{dev}，解析度：{screen_size(dev)}）")
    else:
        print("在線裝置：")
        for d in devs:
            fn = f"dev_{safe(d)}.png"
            with open(fn, "wb") as f:
                f.write(screencap(d))
            print(f"   {d}   解析度 {screen_size(d)}   已截圖 → {fn}")


if __name__ == "__main__":
    main()
