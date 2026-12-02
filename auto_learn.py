"""自動學習（防守）：bot 每打完一把會呼叫 after_hand()；累積的「有結算的把數」比上次訓練多 50 把，
就在背景啟動 learn_danger.py 重新訓練（不會卡住 bot）。新模型要通過 learn_danger.py 裡的檢查
（交叉驗證比手寫危險度準）才會寫出 danger_model.json，bot 會自動換上；沒通過就維持舊的。
全程不需要傳任何資料給別人。紀錄在 logs\\auto_learn_log.txt。"""
import json
import os
import subprocess
import sys
import time

import learn_danger as LD

EVERY = 50           # 每多 50 把就重訓一次
MIN_HANDS = 150      # 少於這個把數不訓練
LOCK_SECS = 900      # 訓練鎖：避免多個 bot 同時訓練


def _state_path(logs):
    return os.path.join(logs, "auto_learn_state.json")


def _read_state(logs):
    try:
        return json.load(open(_state_path(logs), encoding="utf-8"))
    except Exception:
        return {"hands": 0}


def after_hand(logs="logs", model_path="danger_model.json", force=False):
    """回傳一行說明文字（有啟動訓練才回傳），沒事回傳 None。任何錯誤都吞掉，不能影響打牌。"""
    try:
        lock = os.path.join(logs, "auto_learn.lock")
        if os.path.exists(lock) and time.time() - os.path.getmtime(lock) < LOCK_SECS:
            return None
        n = len(LD.load_hands(logs))
        st = _read_state(logs)
        if not force and (n < MIN_HANDS or n - st.get("hands", 0) < EVERY):
            return None
        open(lock, "w").write(str(time.time()))
        json.dump({"hands": n, "time": time.strftime("%Y-%m-%d %H:%M:%S")}, open(_state_path(logs), "w", encoding="utf-8"))
        here = os.path.dirname(os.path.abspath(__file__))
        out = open(os.path.join(logs, "auto_learn_log.txt"), "a", encoding="utf-8")
        out.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} 開始訓練（{n} 把）=====\n")
        out.flush()
        cmd = [sys.executable, "-I", "-c",
               f"import sys,os; sys.path.insert(0, {here!r}); sys.argv=['learn_danger.py','--logs',{logs!r},'--out',{model_path!r}]; "
               f"import learn_danger; learn_danger.main(); "
               f"os.remove({lock!r}) if os.path.exists({lock!r}) else None"]
        subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT, cwd=os.getcwd())
        return f"自動學習：已累積 {n} 把，背景重新訓練防守模型（結果看 {logs}\\auto_learn_log.txt）"
    except Exception as e:
        return f"（自動學習失敗：{e}）"


if __name__ == "__main__":
    print(after_hand(force="--force" in sys.argv) or "還不需要訓練")
