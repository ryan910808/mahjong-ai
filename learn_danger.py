"""對手危險度學習（自動學習循環的第一個學習指令）

資料來源：bot.py 實戰時寫的 logs\\decisions*.jsonl
  - kind="discard"：我每次打牌時的局面（手牌、牌河、對手副露、剩牌數、打了哪張）
  - kind="settlement"：每一把結束時四家攤開的牌、每家最後聽什麼牌（waits）

學什麼：「我打出這張牌，這個對手最後是不是正聽這張？」（＝這張對他來說危不危險）
  標準答案：該對手結算時的聽牌表（waits）。對手更早之前的牌型只能靠最後的牌推測，所以標準答案有雜訊，但量夠就能看出趨勢。
模型：邏輯迴歸（numpy，約 20 個權重）。特徵：對手副露組數、剩牌數、對手牌河張數、這張牌的類型（字牌/老頭/2,8/中張）、
  是不是對手打過的牌（現物）、筋牌、對手副露花色、場上還剩幾張...
驗證：依「把」分成 5 份交叉驗證（同一把牌的資料不會同時出現在訓練與驗證），和現在 bot 用的手寫危險度比 AUC 與 log loss。
採用條件：比手寫危險度的 AUC 高至少 0.01、log loss 也比較低，才寫出 danger_model.json；否則只印報告、不採用。

用法：python learn_danger.py                 （讀 logs 資料夾裡全部 decisions*.jsonl）
      python learn_danger.py --logs 資料夾    （指定資料夾）
      python learn_danger.py --since "2026-11-24 12:00"   （只用這個時間之後的紀錄，例如新版 bot 開始的時間）
"""
import argparse
import glob
import json
import os
import random
from collections import defaultdict
from datetime import datetime

import numpy as np

import danger_ml as DML

NAMES, NID, FEATURES = DML.NAMES, DML.NID, DML.FEATURES


# ------------------------------------------------------------------ 資料
def load_hands(folder, since=None):
    """回傳 list of hand = {"discards": [...], "settle": {...}}，只保留有結算紀錄的把"""
    hands = {}
    for f in sorted(glob.glob(os.path.join(folder, "decisions*.jsonl"))):
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if since is not None:
                    try:
                        ts = datetime.strptime(f"{r.get('date', '')} {r.get('time', '')}", "%Y-%m-%d %H:%M:%S")
                    except ValueError:
                        continue
                    if ts < since:
                        continue
                key = (os.path.basename(f), r.get("session"), r.get("hand_no"))
                h = hands.setdefault(key, {"discards": [], "settle": None})
                if r.get("kind") == "discard" and r.get("action") in NID:
                    h["discards"].append(r)
                elif r.get("kind") == "settlement":
                    h["settle"] = r
    return [h for h in hands.values() if h["settle"] and h["discards"]]


def features(rec, t, seat):
    """我打出牌 t 時，對手 seat（1~3）的特徵向量；全部只用打牌當下看得到的資訊（算法在 danger_ml.py，和 bot 實戰共用）"""
    ponds = rec.get("ponds") or [[], [], [], []]
    pond = [NID[n] for n in ponds[seat] if n in NID]
    om = {int(k): v for k, v in (rec.get("opp_melds") or {}).items()}
    melds = [NID[n] for n in om.get(seat, []) if n in NID]
    seen = sum(1 for p in ponds for n in p if NID.get(n) == t) + sum(1 for n in rec.get("hand", []) if NID.get(n) == t)
    for s2, v in om.items():
        seen += sum(1 for n in v if NID.get(n) == t)
    return DML.feat(t, set(pond), len(pond), melds, rec.get("wall"), max(0, 4 - seen))


def baseline(rec, t, seat):
    """現在 bot 用的手寫危險度（rule_agent.danger 的單一對手版本），數字越大越危險"""
    ponds = rec.get("ponds") or [[], [], [], []]
    om = {int(k): v for k, v in (rec.get("opp_melds") or {}).items()}
    melds = [NID[n] for n in om.get(seat, []) if n in NID]
    groups = len(melds) // 3
    wall = rec.get("wall")
    dl = None if wall is None else max(0, wall - 16)
    end = 0.0 if dl is None or dl > 12 else min(1.5, (12 - dl) / 12 * 1.5)
    thr = {0: 0.0, 1: 0.0, 2: 0.0, 3: 0.4, 4: 1.5}.get(groups, 3.0) + end
    seen = sum(1 for p in ponds for n in p if NID.get(n) == t) + sum(1 for n in rec.get("hand", []) if NID.get(n) == t)
    for v in om.values():
        seen += sum(1 for n in v if NID.get(n) == t)
    rem = max(0, 4 - seen)
    if rem <= 0 or t in {NID[n] for n in ponds[seat] if n in NID}:
        return 0.0
    if t >= 27:
        b = 0.45
    else:
        p = t % 9
        b = 0.45 if p in (0, 8) else 0.75 if p in (1, 7) else 1.0
        suits = {x // 9 for x in melds if x < 27}
        if len(suits) == 1:
            b *= 1.5 if (t // 9) in suits else 0.7
    return thr * b * min(1.0, 0.35 + rem / 4.0)


def build(hands):
    X, y, B, H = [], [], [], []
    for hi, h in enumerate(hands):
        waits = h["settle"].get("waits") or [[], [], [], []]
        for rec in h["discards"]:
            t = NID[rec["action"]]
            for seat in (1, 2, 3):
                if seat >= len(waits):
                    continue
                X.append(features(rec, t, seat))
                B.append(baseline(rec, t, seat))
                y.append(1.0 if rec["action"] in waits[seat] else 0.0)
                H.append(hi)
    return np.array(X), np.array(y), np.array(B), np.array(H)


# ------------------------------------------------------------------ 模型
def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def fit(X, y, l2=1.0, iters=60):
    """邏輯迴歸，牛頓法（IRLS）"""
    w = np.zeros(X.shape[1])
    for _ in range(iters):
        p = sigmoid(X @ w)
        g = X.T @ (p - y) + l2 * w
        Hm = (X * (p * (1 - p))[:, None]).T @ X + l2 * np.eye(len(w))
        step = np.linalg.solve(Hm, g)
        w -= step
        if np.abs(step).max() < 1e-6:
            break
    return w


def auc(score, y):
    """AUC：隨機抽一個『真的聽這張』與一個『沒聽』的樣本，前者分數較高的機率（0.5 = 亂猜）"""
    pos, neg = score[y == 1], score[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    order = np.argsort(np.concatenate([pos, neg]), kind="mergesort")
    ranks = np.empty(len(order))
    allv = np.concatenate([pos, neg])[order]
    i = 0
    r = np.empty(len(allv))
    while i < len(allv):
        j = i
        while j + 1 < len(allv) and allv[j + 1] == allv[i]:
            j += 1
        r[i:j + 1] = (i + j) / 2.0 + 1
        i = j + 1
    ranks[order] = r
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def logloss(p, y):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def calibrate(b, y):
    """手寫危險度不是機率，先用一個簡單的邏輯迴歸（只有 2 個參數）把它換成機率才能比 log loss"""
    Z = np.stack([np.ones_like(b), b], 1)
    w = fit(Z, y, l2=1e-3)
    return w


def cross_validate(X, y, B, H, k=5, seed=0):
    ids = sorted(set(H.tolist()))
    rng = random.Random(seed)
    rng.shuffle(ids)
    fold = {h: i % k for i, h in enumerate(ids)}
    fo = np.array([fold[h] for h in H])
    ps, pb, ys = [], [], []
    for f in range(k):
        tr, te = fo != f, fo == f
        if te.sum() == 0 or y[tr].sum() == 0:
            continue
        w = fit(X[tr], y[tr])
        ps.append(sigmoid(X[te] @ w))
        wb = calibrate(B[tr], y[tr])
        pb.append(sigmoid(wb[0] + wb[1] * B[te]))
        ys.append(y[te])
    ps, pb, ys = np.concatenate(ps), np.concatenate(pb), np.concatenate(ys)
    return {"auc_model": auc(ps, ys), "auc_base": auc(pb, ys), "ll_model": logloss(ps, ys), "ll_base": logloss(pb, ys),
            "ll_const": logloss(np.full_like(ys, ys.mean()), ys)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", default="logs")
    ap.add_argument("--since", default=None)
    ap.add_argument("--out", default="danger_model.json")
    ap.add_argument("--min-hands", type=int, default=30)
    ap.add_argument("--min-pos", type=int, default=100, help="「對手正聽這張」的樣本至少要幾筆才肯採用（太少只是雜訊）")
    a = ap.parse_args()
    since = datetime.strptime(a.since, "%Y-%m-%d %H:%M") if a.since else None
    hands = load_hands(a.logs, since)
    print(f"可用的把數（有結算紀錄）：{len(hands)}")
    if len(hands) < a.min_hands:
        print(f"資料太少（少於 {a.min_hands} 把），先不訓練。請多打一些。")
        return
    X, y, B, H = build(hands)
    print(f"樣本數 {len(y)}（每筆 = 我打出一張牌 × 一個對手），其中「對手正聽這張」{int(y.sum())} 筆（{100 * y.mean():.1f}%）")
    cv = cross_validate(X, y, B, H)
    print(f"交叉驗證  AUC：新模型 {cv['auc_model']:.3f}｜手寫危險度 {cv['auc_base']:.3f}｜（0.5 = 亂猜）")
    print(f"          log loss：新模型 {cv['ll_model']:.4f}｜手寫危險度 {cv['ll_base']:.4f}｜只猜平均 {cv['ll_const']:.4f}（越低越好）")
    w = fit(X, y)
    print("學到的權重（正 = 越危險）：")
    for n, v in sorted(zip(FEATURES, w), key=lambda kv: -abs(kv[1])):
        print(f"  {n:<16s} {v:+.2f}")
    better = cv["auc_model"] >= cv["auc_base"] + 0.01 and cv["ll_model"] < cv["ll_base"]
    if better and int(y.sum()) < a.min_pos:
        print(f"→ 看起來有比手寫準，但「對手正聽」的樣本只有 {int(y.sum())} 筆（要 {a.min_pos} 筆以上）太少，可能只是運氣，先不採用")
        return
    if better:
        mid = (X[:, 6] == 0) & (X[:, 7] == 0) & (X[:, 8] == 0) & (X[:, 9] == 0) & (X[:, 10] == 0)   # 中張、不是現物
        p_ref = float(sigmoid(X[mid] @ w).mean()) if mid.any() else float(y.mean())
        if os.path.exists(a.out):                                     # 舊模型留一份備份
            try:
                import shutil
                shutil.copyfile(a.out, a.out + ".prev")
            except OSError:
                pass
        json.dump({"features": FEATURES, "weights": [float(v) for v in w], "p_ref": p_ref, "hands": len(hands), "samples": int(len(y)),
                   "cv": cv, "trained": datetime.now().strftime("%Y-%m-%d %H:%M:%S")},
                  open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print(f"→ 比手寫危險度準，已寫出 {a.out}（bot 會自動換上）")
    else:
        print("→ 沒有明顯比手寫危險度準，不採用（資料再多一些再試）")


if __name__ == "__main__":
    main()
