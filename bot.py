"""麻將機器人 v1：看畫面 → 決定 → （試跑只印出決定 / 實跑才真的點擊）

用法（在 C:\\platform-tools，並已啟動 (venv)）：
    python bot.py                    試跑模式：只印出它「會」怎麼做，完全不點擊
    python bot.py --live             實跑模式：真的點擊（開始前要輸入 CONFIRM）
可選參數：  --dev 127.0.0.1:5575     指定裝置（預設自動偵測，只有一個裝置時）
            --model best.pt          指定模型（預設 best.pt；找不到或沒裝 torch 時改用規則式玩家）

只在「您自己手動進房、牌局已開始」之後才啟動。同桌的人都知道這是機器人才可以使用 --live。
任何時候按 Ctrl+C 立刻停止。
"""
import argparse
import csv
import datetime
import json
import io
import os
import random
import sys
import time

import numpy as np
from PIL import Image

import auto_learn as AL
import chi_choice as C
import danger_ml as DML
import counter as CN
import melds_opp as MO
import mjlogic as L
import ponds as P
import recognizer as R
import settle as ST
import vision as V

NAME2ID = {n: i for i, n in enumerate(R.NAMES)}
TAP_MIN_GAP = 0.35         # 兩次點擊之間至少隔幾秒
FAST_DISCARD = True        # 打牌時直接「連點兩下」（舉起 + 打出一次完成，不再等畫面確認舉起的牌）；設 False 就恢復舊的「舉起 → 確認 → 打出」
DOUBLE_TAP_GAP = 0.08      # 連點兩下之間隔幾秒
MAX_TAPS_PER_MIN = 40      # 一分鐘內點擊超過這個數就自動停止（防失控）
STABLE_FRAMES = 2          # 連續幾張畫面讀到一樣的結果才行動
ALERT_AFTER = 90           # 看不懂的畫面超過幾秒就發出聲音提醒


# ---------------------------------------------------------------- 裝置（截圖 / 點擊）
class Device:
    def __init__(self, serial):
        import adbtool
        self.adbtool, self.serial = adbtool, serial

    def screen(self):
        return Image.open(io.BytesIO(self.adbtool.screencap(self.serial)))

    def tap(self, x, y):
        x += random.randint(-5, 5)
        y += random.randint(-5, 5)
        self.adbtool.run(["shell", "input", "tap", str(int(x)), str(int(y))], self.serial)

    def double_tap(self, x, y, gap=0.08):
        """同一個位置連點兩下（在同一個 adb 指令裡完成，兩下之間只隔很短的時間）"""
        x += random.randint(-5, 5)
        y += random.randint(-5, 5)
        t = f"input tap {int(x)} {int(y)}"
        self.adbtool.run(["shell", f"{t}; sleep {gap}; {t}"], self.serial)


# ---------------------------------------------------------------- 玩家（模型或規則式）
def load_agent(model_path):
    try:
        import torch
        from policy import Net, PolicyAgent
        net = Net()
        net.load_state_dict(torch.load(model_path, map_location="cpu"))
        net.eval()
        print(f"已載入模型 {model_path}")
        return PolicyAgent(net, sample=False)
    except Exception as e:                                  # 沒有 torch / 找不到模型
        from heuristic import HeuristicAgent
        print(f"（無法載入模型：{type(e).__name__}，改用規則式玩家）")
        return HeuristicAgent(call_prob=1.0)


def counts_of(names):
    c = [0] * 34
    for n in names:
        if n in NAME2ID:
            c[NAME2ID[n]] += 1
    return c


def group_melds(names):
    """副露牌依序分組：4 張一樣的視為槓，其餘 3 張一組（碰 / 吃）。"""
    groups, i = [], 0
    while i < len(names):
        if i + 4 <= len(names) and len(set(names[i:i + 4])) == 1:
            groups.append(names[i:i + 4])
            i += 4
        else:
            groups.append(names[i:i + 3])
            i += 3
    return groups


def counts_and_melds(hand):
    return hand_info(hand)[0], hand_info(hand)[2]


def hand_info(hand):
    counts = counts_of([n for n, _, _ in hand["concealed"]])
    melds = group_melds(fix_unknown([n for g in hand["melds"] for n in g]))
    return counts, len(melds), melds


def build_obs(hand, pond_counts=None, offered=None, self_kong=False, opp_melds=None, wall=None):
    """把讀到的畫面轉成模型的 347 維輸入：自己的手牌與副露、四家牌河、被問的牌。
    還讀不到的（對手副露、剩餘牌數、花牌）填預設值。"""
    from engine import OBS_DIM
    v = np.zeros(OBS_DIM, np.float32)
    counts, _, melds = hand_info(hand)
    v[:34] = np.array(counts) / 4
    for g in melds:
        for name in g:
            if name in NAME2ID:
                v[170 + NAME2ID[name]] += 0.25
    if pond_counts is not None:
        for seat in range(4):
            v[34 + 34 * seat: 68 + 34 * seat] = np.array(pond_counts[seat]) / 4
    if opp_melds:
        for seat, names in opp_melds.items():
            for name in names:
                if name in NAME2ID:
                    v[170 + 34 * seat + NAME2ID[name]] += 0.25
    v[306] = (wall / 144.0) if wall is not None else 0.5
    if offered is not None:
        v[308 + offered] = 1.0
    v[342] = 1.0 if self_kong else 0.0
    return v


def fix_unknown(names):
    """對手副露裡讀不出的牌（'?'）：同一組裡其他牌都一樣就是碰 / 槓，補成同一張；其餘維持 '?'（不計入）。"""
    res = []
    for g in group_melds(names):
        known = {n for n in g if n != "?"}
        res += [next(iter(known)) if (len(known) == 1 and len(g) >= 3) else n for n in g]
    return res


def opp_counts(opp_melds):
    c = [0] * 34
    for names in (opp_melds or {}).values():
        for n in fix_unknown(names):
            if n in NAME2ID:
                c[NAME2ID[n]] += 1
    return c


def remaining_tiles(counts, melds, pond_counts, opp_melds=None):
    """每種牌還沒看到的張數 = 4 - 自己手上 - 自己副露 - 四家牌河 - 其他三家的副露"""
    seen = list(counts)
    for g in melds:
        for name in g:
            if name in NAME2ID:
                seen[NAME2ID[name]] += 1
    if pond_counts is not None:
        for seat in range(4):
            for t in range(34):
                seen[t] += pond_counts[seat][t]
    oc = opp_counts(opp_melds)
    # 被吃、被碰走的那張牌，牌河裡還留著記錄（牌河只增不減），副露裡又算了一次：同一張牌被扣兩次。
    # 實戰紀錄 4880 次判斷裡有 655 次某種牌合計超過 4 張，扣掉重複後降到 131 次。每組副露（含我自己的）把被叫來的那張扣回去。
    pond_tot = [0] * 34
    if pond_counts is not None:
        for seat in range(4):
            for t in range(34):
                pond_tot[t] += pond_counts[seat][t]
    groups_ = [g for g in melds]
    for names in (opp_melds or {}).values():
        groups_ += group_melds(fix_unknown(names))
    used = [0] * 34
    for g in groups_:
        ks = [NAME2ID[n] for n in g if n in NAME2ID]
        if not ks:
            continue
        if len(set(ks)) == 1:
            k = ks[0]
        else:
            k = next((x for x in ks if pond_tot[x] - used[x] > 0), None)
        if k is not None and pond_tot[k] - used[k] > 0:
            used[k] += 1
    return [max(0, 4 - seen[t] - oc[t] + used[t]) for t in range(34)]


# ---------------------------------------------------------------- 防守：估算每家的威脅、每張牌的危險度
DRAW_AT = 16               # 剩牌 16 張時流局
FOLD_WITHIN = 14           # 距離流局 14 張以內 = 剩牌 30 張（流局在剩 16 張）：沒聽牌（或聽牌但只剩 3 張以內能胡）就找安全牌下車
DEF_MULT = 1.0             # 防守力道倍率
REM1_W = 0.5               # 只剩 1 張的牌算幾張有效牌


def draws_left(wall):
    """距離流局還剩幾張牌可以摸（全場合計）；不知道剩牌數時回傳 None"""
    return None if wall is None else max(0, wall - DRAW_AT)


def threat_level(opp_melds, wall):
    """回傳 (總威脅, {座位: 威脅})。每家的威脅 = 副露造成的威脅 + 快流局造成的威脅。
    十六張麻將副露 3 組以下通常離聽牌還很遠，所以副露只有 3 組以上才計入（3 組 0.4、4 組 1.5、5 組 3）；
    越接近流局，每一家（不管有沒有副露）都越可能已經聽牌：距離流局 12 張內開始，到流局前升到 1.5。"""
    dl = draws_left(wall)
    end = 0.0 if dl is None or dl > 12 else min(1.5, (12 - dl) / 12 * 1.5)
    per = {}
    for seat in (1, 2, 3):
        names = (opp_melds or {}).get(seat, [])
        m = len(group_melds([n for n in names if n != "?"])) if names else 0
        per[seat] = {0: 0.0, 1: 0.0, 2: 0.0, 3: 0.4, 4: 1.5}.get(m, 3.0) + end
    return sum(per.values()), per


KEEP_TRIPLET = True        # 聽牌時不拆三張一樣的牌（除非拆完聽雙面）
LAST_DRAW_WALL = 20        # 剩牌 20 張以內：打完這張自己大概沒牌可以摸了，聽牌時除非那張很安全，否則直接找安全牌下車
ABANDON_TENPAI = True      # 聽牌但能胡的牌只剩 1 張時，如果「先拆掉聽牌、換成進張很多的 1 向聽」預估更容易胡，就先放棄聽牌轉牌


def _abandon_tenpai(counts, n_melds, rem, free, k_stay, wall):
    """回傳 (牌編號, 說明) 或 None。用簡單的機率估計：留著聽牌 = 剩下的摸牌次數內摸到那 k 張；
    轉牌 = 先在前一半摸牌次數內摸到進聽的牌（X 張），再在後一半摸牌次數內摸到轉牌後新的聽牌（平均 w 張）。"""
    dl = draws_left(wall)
    D = 12 if dl is None else dl / 4.0                 # 我自己還能摸幾張
    if D < 4:
        return None
    U = max(1.0, float(sum(rem)))
    p_stay = 1 - (1 - k_stay / U) ** D
    opts = L.discard_options(counts, n_melds)
    cands = []
    for t, sh in opts.items():
        if sh == 1 and R.NAMES[t] in free:
            c2 = counts[:]
            c2[t] -= 1
            cands.append((L.ukeire(c2, n_melds, rem)[1], t))
    cands.sort(reverse=True)
    best = None
    for X, t in cands[:3]:
        if X < 8:
            continue
        c2 = counts[:]
        c2[t] -= 1
        tot = 0.0
        wsum = 0.0
        for u in range(34):
            if rem[u] <= 0:
                continue
            c2[u] += 1
            if L.shanten(c2, n_melds) < 1:
                _, tb = L.best_discards(c2, n_melds, rem)
                w = max((v for _, v in tb.values()), default=0)
                tot += rem[u]
                wsum += rem[u] * w
            c2[u] -= 1
        if tot <= 0 or wsum <= 0:
            continue
        w = wsum / tot
        p_sw = (1 - (1 - X / U) ** (D / 2)) * (1 - (1 - w / U) ** (D / 2))
        if p_sw > p_stay * 1.3 and p_sw - p_stay > 0.03 and (best is None or p_sw > best[0]):
            best = (p_sw, t, X, w)
    if best is None:
        return None
    p_sw, t, X, w = best
    return t, (f"聽牌但能胡的牌只剩 {max(1, round(k_stay))} 張（預估還能胡 {p_stay:.0%}），先放棄聽牌、打 {R.NAMES[t]} 轉牌："
               f"進聽的牌有 {X:g} 張、轉完平均聽 {w:.1f} 張（預估能胡 {p_sw:.0%}）")


def should_fold(smin, best_outs, wall):
    """快流局、而且自己沒聽牌（或聽牌但能胡的張數很少）→ 下車打安全牌"""
    dl = draws_left(wall)
    if dl is None or dl > FOLD_WITHIN:
        return False
    return smin >= 1 or (smin == 0 and best_outs <= 3)


USE_ML_DANGER = True       # 用自己學出來的危險度模型（danger_model.json）；沒有模型或想關掉就用手寫危險度
MODEL_PATH = "danger_model.json"
_ML = {"model": None, "mtime": None, "checked": 0.0, "ctx": {"wall": None, "melds": {}}, "cache": {}}


def ml_model():
    """讀取（或每 30 秒檢查一次是否換了新的）danger_model.json"""
    if not USE_ML_DANGER:
        return None
    now = time.time()
    if now - _ML["checked"] > 30:
        _ML["checked"] = now
        try:
            mt = os.path.getmtime(MODEL_PATH)
        except OSError:
            mt = None
        if mt != _ML["mtime"]:
            _ML["mtime"] = mt
            _ML["model"] = DML.load(MODEL_PATH) if mt else None
            if _ML["model"]:
                i = _ML["model"].info
                print(f"[防守模型] 載入 danger_model.json（{i.get('hands')} 把資料訓練，{i.get('trained')}）")
    return _ML["model"]


def set_danger_context(wall, opp_melds):
    _ML["ctx"] = {"wall": wall, "melds": {k: [DML.NID[n] for n in v if n in DML.NID] for k, v in (opp_melds or {}).items()}}
    _ML["cache"] = {}


def _ml_rel(model, t, seat, pond_counts, rem_t):
    key = (t, seat, rem_t, int(sum(pond_counts[seat])) if pond_counts is not None else 0)
    r = _ML["cache"].get(key)
    if r is None:
        pc = pond_counts[seat] if pond_counts is not None else [0] * 34
        pset = {x for x in range(34) if pc[x] > 0}
        f = DML.feat(t, pset, int(sum(pc)), _ML["ctx"]["melds"].get(seat, []), _ML["ctx"]["wall"], rem_t)
        r = _ML["cache"][key] = model.rel(f)
    return r


WAIT_DANGER = False        # 用「靠這張牌聽牌需要的搭子牌還剩幾張」算數牌的危險度（自己手上、牌河、所有副露都扣掉）；False = 用舊的簡單版


def wait_factor(t, rem):
    """對手靠這張數牌 t 聽牌的「可能性」：能讓他聽 t 的牌型（兩面 / 邊張 / 嵌張 / 對碰 / 單騎）各自需要的搭子牌還剩幾張，乘起來加總，
    再除以『所有牌都還剩 4 張的中張』的總和（56）。例如 7條 自己拿了三張、只剩 1 張 → 靠 67、79 聽 8條 的牌型很少 → 8條 比較安全。"""
    p = t % 9
    def r(d):
        return rem[t + d] if 0 <= p + d <= 8 else 0
    s = r(-2) * r(-1) + r(-1) * r(1) + r(1) * r(2) + rem[t] * (rem[t] - 1) / 2.0 + 0.5 * rem[t]
    return min(1.0, s / 56.0)


def danger(t, rem, pond_counts, opp_melds, per):
    """打出牌 t 的危險度（0 = 絕對安全）。已經在某個高威脅對手的牌河裡的牌（現物）算安全；
    場上已經看不到其他張（rem = 0）時沒有人能用它胡牌；中張比邊張、字牌危險。
    有 danger_model.json（自己學的）時，「這家對這張牌有多危險」改用模型算；威脅大小（誰才需要防）仍照原本的規則。"""
    if rem[t] <= 0:
        return 0.0
    model = ml_model()
    d = 0.0
    for seat, thr in per.items():
        if thr <= 0:
            continue
        if pond_counts is not None and pond_counts[seat][t] > 0:
            continue                                   # 現物
        if model is not None:
            d += thr * _ml_rel(model, t, seat, pond_counts, rem[t])
            continue
        if t < 27 and WAIT_DANGER:
            d += thr * wait_factor(t, rem)
            continue
        if t >= 27:
            base = 0.45
        else:
            p = t % 9
            base = 0.45 if p in (0, 8) else 0.75 if p in (1, 7) else 1.0
        d += thr * base * min(1.0, 0.35 + rem[t] / 4.0)
    return d


from functools import lru_cache


@lru_cache(maxsize=100000)
def _groups(c, i=0):
    """手牌最多能湊出幾組（順子 / 刻子 / 搭子 / 對子都算一組），不含副露"""
    c = list(c)
    while i < 34 and c[i] == 0:
        i += 1
    if i >= 34:
        return 0
    c[i] -= 1
    best = _groups(tuple(c), i)                      # 這張當孤張
    c[i] += 1
    if c[i] >= 3:
        c[i] -= 3
        best = max(best, 1 + _groups(tuple(c), i))
        c[i] += 3
    if c[i] >= 2:
        c[i] -= 2
        best = max(best, 1 + _groups(tuple(c), i))
        c[i] += 2
    if i < 27:
        p = i % 9
        if p + 2 <= 8 and c[i + 1] and c[i + 2]:
            c[i] -= 1; c[i + 1] -= 1; c[i + 2] -= 1
            best = max(best, 1 + _groups(tuple(c), i))
            c[i] += 1; c[i + 1] += 1; c[i + 2] += 1
        for a in (1, 2):
            if p + a <= 8 and c[i + a]:
                c[i] -= 1; c[i + a] -= 1
                best = max(best, 1 + _groups(tuple(c), i))
                c[i] += 1; c[i + a] += 1
    return best


@lru_cache(maxsize=200000)
def _groups_lex(c, i=0):
    """拆牌：先讓『完整的順子 / 刻子』最多，同樣多時再讓搭數最多。回傳 (完整組數, 搭數)。
    搭數：順子 / 刻子 / 兩面搭 / 對子各 1，邊張和嵌張 0.5。例：4456萬 → 456 + 孤張 4（算 1 搭），不拆成 44 + 56（算 2 搭）。"""
    c = list(c)
    while i < 34 and c[i] == 0:
        i += 1
    if i >= 34:
        return (0, 0.0)
    c[i] -= 1
    best = _groups_lex(tuple(c), i)                         # 這張當孤張
    c[i] += 1

    def add(r, ds, du):
        return (r[0] + ds, r[1] + du)
    if c[i] >= 3:
        c[i] -= 3; best = max(best, add(_groups_lex(tuple(c), i), 1, 1.0)); c[i] += 3
    if c[i] >= 2:
        c[i] -= 2; best = max(best, add(_groups_lex(tuple(c), i), 0, 1.0)); c[i] += 2
    if i < 27:
        p = i % 9
        if p + 2 <= 8 and c[i + 1] and c[i + 2]:
            c[i] -= 1; c[i + 1] -= 1; c[i + 2] -= 1
            best = max(best, add(_groups_lex(tuple(c), i), 1, 1.0))
            c[i] += 1; c[i + 1] += 1; c[i + 2] += 1
        for a_ in (1, 2):
            if p + a_ <= 8 and c[i + a_]:
                w = 1.0 if (a_ == 1 and 1 <= p <= 6) else 0.5
                c[i] -= 1; c[i + a_] -= 1
                best = max(best, add(_groups_lex(tuple(c), i), 0, w))
                c[i] += 1; c[i + a_] += 1
    return best


def _groups2(c, eye=False, i=0):
    """能用的搭數（先湊最多完整順刻，再算搭）：順子 / 刻子 / 兩面搭 / 每一對都算 1 搭，邊張和嵌張算半搭"""
    return _groups_lex(tuple(c))[1]


def blocks_enough(counts, n_melds):
    """搭子夠了：副露 + 順刻 + 搭子（含眼睛）已經有 6 搭（胡牌要 5 組 + 1 個眼睛），不需要再靠進張增加搭子"""
    return n_melds + _groups2(tuple(counts)) >= 6


def keep_value(t, counts, rem):
    """向聽和有效牌都並列時，用來決定先打哪張：數值越小越先打。
    有對子或刻子的牌留著；三元牌（中發白）能做台，比一般字牌值錢；字牌如果場上已經絕張或只剩 1 張，
    根本湊不成刻子，價值最低；數牌孤張依位置：邊張（1、9）< 2、8 < 中張（3~7，發展性最高）。"""
    v = 0.0
    if t >= 27:
        v = 2.0 if t >= 31 else 1.0
        if counts[t] < 2:
            if rem[t] <= 0:
                v = 3.0                      # 場上已經打光的孤張字牌 = 永遠安全的牌，留著後面當安全牌（模擬 600 場：+6.3 ±6.1）
            else:
                v *= 0.3 if rem[t] == 1 else 1.0
    else:
        p = t % 9
        v = 1.0 if p in (0, 8) else 1.6 if p in (1, 7) else 2.2
    if counts[t] >= 2:
        v += 3.0 * (counts[t] - 1)
    return v


def _iso_tile(counts, t):
    """孤張：只有 1 張，且旁邊（±2 以內同花色）沒有任何牌，字牌只要 1 張就算"""
    return counts[t] == 1 and (t >= 27 or not any(0 <= (t % 9) + d <= 8 and counts[t + d] > 0 for d in (-2, -1, 1, 2)))


def _safer_of(allowed, rem, pond_counts):
    """在價值並列的牌裡，挑牌面比較安全的（現物、場上已絕張、邊張 / 字牌比中張安全）。三家都當作有威脅來比較；沒有差別就原樣回傳"""
    if len(allowed) < 2:
        return allowed, None
    ld = {t: danger(t, rem, pond_counts, None, {1: 1.0, 2: 1.0, 3: 1.0}) for t in allowed}
    lo = min(ld.values())
    if lo < max(ld.values()):
        return [t for t in allowed if ld[t] <= lo + 1e-9], lo
    return allowed, None


def _residual_after_sets(counts):
    """先湊出最多的完整順子 / 刻子（同樣多時，選剩下的牌搭數最多的拆法），回傳『沒被用在完整面子裡的牌』的張數表"""
    best = [None]

    def rec(c, res, i, ns):
        while i < 34 and c[i] == 0:
            i += 1
        if i >= 34:
            if best[0] is not None and ns < best[0][0][0]:
                return
            key = (ns, _groups2(tuple(res)))
            if best[0] is None or key > best[0][0]:
                best[0] = (key, list(res))
            return
        if c[i] >= 3:
            c[i] -= 3; rec(c, res, i, ns + 1); c[i] += 3
        if i < 27 and i % 9 <= 6 and c[i + 1] and c[i + 2]:
            c[i] -= 1; c[i + 1] -= 1; c[i + 2] -= 1
            rec(c, res, i, ns + 1)
            c[i] += 1; c[i + 1] += 1; c[i + 2] += 1
        c[i] -= 1; res[i] += 1
        rec(c, res, i, ns)
        res[i] -= 1; c[i] += 1

    rec(list(counts), [0] * 34, 0, 0)
    return best[0][1] if best[0] else list(counts)


def _cluster_size(res, t):
    """t 所在的『牌群』有幾張：同花色、彼此相距 2 以內的牌連成一群（已經湊成完整面子的牌不算）。
    >= 3 張的牌群（246萬、889條、133萬）很有彈性，不拆；只有 2 張的牌群（46筒、68筒）才是可以先拆的弱搭。"""
    if t >= 27:
        return res[t]
    base = (t // 9) * 9
    seen, stack, total = {t % 9}, [t % 9], 0
    while stack:
        p = stack.pop()
        total += res[base + p]
        for d in (-2, -1, 1, 2):
            q = p + d
            if 0 <= q <= 8 and q not in seen and res[base + q] > 0:
                seen.add(q)
                stack.append(q)
    return total


def _dup_dapai(counts, t):
    """t 是不是「重複搭」的一部分：手上有一個兩張牌的搭（兩面 / 邊張 / 嵌張）包含 t，而且它等的牌，另一個不重疊的搭也等得到
    （例：56萬 + 89萬：89 只等 7，56 等 4、7，所以 89 是重複搭，拆掉 89 之後來 7 還是可以吃 56）。"""
    if t >= 27:
        return False
    base, p = (t // 9) * 9, t % 9
    def waits(a, b):
        if b - a == 1:
            return {w for w in (a - 1, b + 1) if 0 <= w <= 8}
        return {a + 1}                                   # 嵌張 a, a+2
    for dq in (-2, -1, 1, 2):
        q = p + dq
        if not (0 <= q <= 8 and counts[base + q] > 0):
            continue
        a, b = min(p, q), max(p, q)
        w1 = waits(a, b)
        if not w1:
            continue
        for x in range(9):
            for dy in (1, 2):
                y = x + dy
                if y > 8 or {x, y} & {a, b}:
                    continue
                if counts[base + x] > 0 and counts[base + y] > 0 and w1 <= waits(x, y):
                    return True
    return False


def sane_wall(wall, tracker, hand, mtrack, log=print):
    """剩牌數讀數的合理性檢查：用牌河裡打出的牌數推算大概還剩幾張（開局 79 張，每打一張牌摸一張，吃碰不摸，花牌補牌 / 槓會多摸），
    讀數和推算差太多（讀成 19 其實是 59 之類）就當作讀不到，防守邏輯（快流局下車）才不會被誤觸發。"""
    if wall is None:
        return None
    try:
        disc = sum(sum(r) for r in tracker.counts)
        claims = sum(len(group_melds(fix_unknown(v))) for v in mtrack.names.values()) + len(hand.get("melds", []))
        est = 79 - (disc - claims)
    except Exception:
        return wall
    if est - 26 <= wall <= est + 12:
        return wall
    log(f"（剩牌讀數 {wall} 和牌河推算的約 {est} 張差太多，當作讀不到）")
    return None


def decide_discard(agent, hand, pond_counts, opp_melds=None, wall=None):
    """1) 候選 = 打了之後向聽數最小的牌（對手很危險且自己還很遠時，放寬到多 1）；
    2) 分數 = 有效牌張數 − 權重 × 危險度（威脅越大，越重視安全）；
    3) 分數並列時才讓模型挑（會參考牌河、對手副露、牌牆剩餘張數）。回傳 (牌名, (x, y), 說明)。"""
    counts, n_melds, melds = hand_info(hand)
    rem = remaining_tiles(counts, melds, pond_counts, opp_melds)
    set_danger_context(wall, opp_melds)
    threat, per = threat_level(opp_melds, wall)
    rem_eff = [REM1_W if r == 1 else r for r in rem]          # 只剩 1 張的牌算半張（例如卡嵌張的最後一張，幾乎等不到；模擬 600 場：+2.5 ±1.9）
    smin, table = L.best_discards(counts, n_melds, rem_eff)
    greyed_x = {x for _, x in hand.get("greyed", [])}                 # 被遊戲壓暗、這回合不能打的牌（吃牌後的食替限制）
    free = {n for n, x, _ in hand["concealed"] if x not in greyed_x}   # 還有至少一張能打的牌名
    cand = {t: u for t, (_, u) in table.items() if R.NAMES[t] in free}
    note = ""
    if not cand:                                                        # 向聽最小的打法都被禁：改看所有能打的牌
        opts = L.discard_options(counts, n_melds)
        smin = min(sh for t, sh in opts.items() if R.NAMES[t] in free)
        for t, sh in opts.items():
            if sh == smin and R.NAMES[t] in free:
                c2 = counts[:]
                c2[t] -= 1
                cand[t] = L.ukeire(c2, n_melds, rem)[1]
        note = "，最佳打法被遊戲禁止，改打次佳"
    elif len(cand) < len(table):
        note = "，已避開被壓暗不能打的牌"
    if threat >= 3 and smin >= 2:                      # 自己還很遠、別人真的很危險（例如有人已副露 4~5 組）→ 才考慮「慢一步但安全」的牌
        opts = L.discard_options(counts, n_melds)
        for t, sh in opts.items():
            if sh == smin + 1 and t not in cand and R.NAMES[t] in free:
                c2 = counts[:]
                c2[t] -= 1
                cand[t] = L.ukeire(c2, n_melds, rem)[1]
        note += "，對手威脅高、改看安全度"
    last_call = wall is not None and wall <= LAST_DRAW_WALL      # 快流局了：打完這張之後自己大概沒有牌可以摸了
    if smin == 0 and (max(cand.values()) <= 0 or last_call):   # 聽牌，但要的牌都絕張（不可能胡）、或快流局不會再摸牌：除非打出去的牌確定很安全，否則直接找最安全的牌下車
        pool = [t for t in L.discard_options(counts, n_melds) if R.NAMES[t] in free]
        per_d = per if threat > 0 else {1: 1.0, 2: 1.0, 3: 1.0}
        dg_ = {t: danger(t, rem, pond_counts, opp_melds, per_d) for t in pool}
        lo_ = min(dg_.values())
        safest = [t for t in pool if dg_[t] <= lo_ + 1e-9]
        keep_ = [t for t in safest if t in cand]              # 一樣安全時，優先打不拆聽牌牌型的
        tid = (keep_ or safest)[0] if len(keep_ or safest) == 1 else min(keep_ or safest, key=lambda t: keep_value(t, counts, rem))
        name = R.NAMES[tid]
        cands = [(x, y) for n, x, y in hand["concealed"] if n == name and x not in greyed_x]
        if cands:
            return name, cands[-1], ((f"剩牌 {wall} 張、快流局了，聽牌也不再硬撐" if last_call else "聽的牌已經全部絕張、不可能胡了") + f" → 打最安全的牌 {name}（危險度 {dg_[tid]:.1f}" +
                                     ("，現物或已絕張）" if dg_[tid] == 0 else "）"))
    if ABANDON_TENPAI and smin == 0 and 0 < max(cand.values()) <= 1.0:
        ab = _abandon_tenpai(counts[:], n_melds, rem_eff, free, max(cand.values()), wall)
        if ab is not None:
            tid, why_ = ab
            name = R.NAMES[tid]
            cands = [(x, y) for n, x, y in hand["concealed"] if n == name and x not in greyed_x]
            if cands:
                return name, cands[-1], why_
    if should_fold(smin, max(cand.values()), wall):
        opts_all = L.discard_options(counts, n_melds)
        pool = [t for t in opts_all if R.NAMES[t] in free]
        sc = {t: -10.0 * danger(t, rem, pond_counts, opp_melds, per) - (opts_all[t] - smin) + 0.01 * cand.get(t, 0) for t in pool}
        tid = max(sc, key=sc.get)
        name = R.NAMES[tid]
        dg = danger(tid, rem, pond_counts, opp_melds, per)
        cands = [(x, y) for n, x, y in hand["concealed"] if n == name and x not in greyed_x]
        return name, cands[-1], (f"再 {draws_left(wall)} 張流局、向聽 {smin}（有效牌 {max(cand.values())} 張）→ 下車打安全牌，"
                                 f"危險度 {dg:.1f}" + ("（現物或已絕張）" if dg == 0 else ""))
    trip_note = ""
    if smin == 0 and KEEP_TRIPLET:                      # 聽牌時：除非拆掉三張一樣的牌之後是聽雙面頭，否則不要打掉三張一樣的（留著先聽單吊，之後摸到好牌還能轉成雙面；拆了又放槍很可惜）
        def _kinds(t):
            c2 = counts[:]
            c2[t] -= 1
            return sum(1 for w_ in range(34) if rem[w_] > 0 and L.shanten([c2[i] + (1 if i == w_ else 0) for i in range(34)], n_melds) == -1)
        keep_ = [t for t in cand if counts[t] != 3 or _kinds(t) >= 2]
        if keep_ and len(keep_) < len(cand):
            cand = {t: cand[t] for t in keep_}
            trip_note = "，不拆三張一樣的牌（除非聽雙面）"
            note += trip_note
    w = 1.5 * DEF_MULT * threat * (0.5 if smin <= 1 else 1.0)       # 離聽牌近就多往前衝；防守只在威脅大時才明顯影響
    score = {t: u - w * danger(t, rem, pond_counts, opp_melds, per) for t, u in cand.items()}
    best = max(score.values())
    allowed = [t for t, sc in score.items() if sc >= best - 1e-6]
    if smin in (1, 2):                                   # 搭子夠、離聽牌 1~2 向聽：先打比較危險的孤張，留下比較安全的孤張（海底見過、對手打過的牌）
        def _iso(t):
            return counts[t] == 1 and (t >= 27 or not any(0 <= (t % 9) + d <= 8 and counts[t + d] > 0 for d in (-2, -1, 1, 2)))
        pool_t = [t for t, sc in score.items() if sc >= best - 1.0 - 1e-6]      # 有效牌只差 1 張以內也算（模擬 600 場：+17.3 ±19.7，放槍率 0.190→0.180）
        iso = [t for t in pool_t if _iso(t)]
        if iso:
            ld = {t: danger(t, rem, pond_counts, None, {1: 1.0, 2: 1.0, 3: 1.0}) for t in iso}   # 不管對手有沒有副露，都當作每家都有威脅來比較牌面安全度
            top_d = max(ld.values())
            if top_d > 0 and min(ld.values()) < top_d:
                allowed = [t for t in iso if ld[t] >= top_d - 1e-9]
                note += f"，搭子夠了先跑較危險的孤張（危險度 {top_d:.1f}），留較安全的孤張"
    if smin >= 1 and not blocks_enough(counts, n_melds):     # 搭子不夠：優先打孤張（只看打了不讓向聽變差的牌），孤張之間再依分數挑
        u0_ = _groups2(tuple(counts))
        def _floater(t):                                 # 多餘的牌：拿掉它搭數完全沒少（例如 6 7 8 8 8 9 萬 裡多出來的 9萬），價值又低的一樣先打，不一定要完全沒有鄰居
            c3_ = counts[:]; c3_[t] -= 1
            return t < 27 and counts[t] == 1 and u0_ - _groups2(tuple(c3_)) <= 1e-9
        iso_c = [t for t in cand if _iso_tile(counts, t) or _floater(t)]
        if iso_c:
            kvi = {t: (0.0 if (t >= 27 and rem[t] <= 0) else keep_value(t, counts, rem)) for t in iso_c}   # 已經打光的孤張字牌：搭子不夠時它對進攻完全沒用，最先打（「留著當安全牌」只在搭子夠的時候才做）        # 孤張之間：牌的價值最低的先打（邊張 < 2、8 < 中張；字牌依剩幾張、三元牌比風牌值錢）
            lo_i = min(kvi.values())
            allowed = [t for t in iso_c if kvi[t] <= lo_i + 1e-9]
            note += "，搭子不夠：優先打孤張，挑價值最低的"
    if smin >= 1 and blocks_enough(counts, n_melds):   # 搭子夠了：孤張的有效牌不重要，先打最危險的孤張，留安全牌（留久了會變成危險牌，等別家聽牌才打就晚了）
        opts_k = L.discard_options(counts, n_melds)
        u0 = _groups2(tuple(counts))
        def _loss(t):
            c3 = counts[:]; c3[t] -= 1
            return u0 - _groups2(tuple(c3))
        res_ = _residual_after_sets(counts)
        def _win(t):                                     # 這張牌所在的牌群有幾張（先扣掉完整面子）：>= 3 代表它是三張以上的搭（889條、246萬、133萬），不要拆
            return _cluster_size(res_, t) if res_[t] > 0 else 99
        iso_all = [t for t in cand if opts_k.get(t) == smin and _iso_tile(counts, t)]
        pool_l = [t for t in cand if opts_k.get(t) == smin and not _iso_tile(counts, t) and _loss(t) > 1e-9 and n_melds + u0 - _loss(t) >= 5.5]
        weak_lo = min((_loss(t) for t in pool_l), default=None)         # 最弱的搭（邊張 / 嵌張 0.5）永遠先拆；重複搭只在「同樣弱」的搭之間當優先順序，不能拿來拆比較強的兩面搭 / 對子
        dupc = [t for t in pool_l if weak_lo is not None and _loss(t) <= weak_lo + 1e-9 and _dup_dapai(counts, t)]
        if not iso_all and dupc:                         # 搭子多了：先拆「重複搭」（拆掉之後要等的牌一樣還有別的搭在等），不管它在多大的牌群裡
            lo_d = min(_loss(t) for t in dupc)
            allowed = [t for t in dupc if _loss(t) <= lo_d + 1e-9]
            note += "，搭子夠了：先拆重複搭（拆掉後要等的牌還有別的搭在等）"
        elif not iso_all:                                  # 沒有孤張：搭子多了就拆最弱的「兩張牌的搭」（68筒、邊張、嵌張先拆；三張以上的搭不拆），打了之後搭數還要夠 6
            ls = {t: _loss(t) for t in cand if opts_k.get(t) == smin and _win(t) <= 2 and n_melds + u0 - _loss(t) >= 5.5}   # 嵌張 / 邊張算半搭：拆掉一個弱搭最多少 0.5，這樣算還是可以拆
            if ls:
                lo_l = min(ls.values())
                allowed = [t for t, v in ls.items() if v <= lo_l + 1e-9]
                note += f"，搭子夠了：拆最弱的兩張搭（只少 {lo_l:g} 搭），不拆三張以上的搭"
        if iso_all:
            ld2 = {t: danger(t, rem, pond_counts, None, {1: 1.0, 2: 1.0, 3: 1.0}) for t in iso_all}
            top2 = max(ld2.values())
            if top2 > 0 and min(ld2.values()) < top2:
                allowed = [t for t in iso_all if ld2[t] >= top2 - 1e-9]
                note += f"，搭子夠了：先跑最危險的孤張（危險度 {top2:.1f}），留較安全的孤張"
            else:
                allowed = iso_all
                note += "，搭子夠了：先打孤張，不拆現成的搭子"
    if len(allowed) == 1:
        tid = allowed[0]
        why = f"向聽 {smin}，有效牌 {cand[tid]:g} 張" + note + (f"，危險度 {danger(tid, rem, pond_counts, opp_melds, per):.1f}" if threat else "")
    else:
        if smin == 0:                                                # 已經聽牌：進張並列時不用看下一步，直接打最安全的牌（真正有威脅的對手先比，再比一般牌面安全度）
            dl0 = {t: danger(t, rem, pond_counts, opp_melds, per) for t in allowed}
            if min(dl0.values()) < max(dl0.values()):
                allowed = [t for t in allowed if dl0[t] <= min(dl0.values()) + 1e-9]
                note += "，聽牌並列：打最安全的牌"
            if len(allowed) > 1:
                allowed, _lo0 = _safer_of(allowed, rem, pond_counts)
                if _lo0 is not None:
                    note += "，聽牌並列：打最安全的牌"
        la = {}
        for t in (allowed if smin > 0 else []):                      # 並列時往後多看一步：打完後「下一步」的進張品質
            c2 = counts[:]
            c2[t] -= 1
            la[t] = L.lookahead(c2, n_melds, rem)
        top = max(la.values()) if la else 0
        if top > 0 and sum(1 for v in la.values() if v >= top) < len(allowed):
            allowed = [t for t in allowed if la[t] >= top]
            if len(allowed) == 1:
                tid = allowed[0]
                name = R.NAMES[tid]
                cands = [(x, y) for n, x, y in hand["concealed"] if n == name and x not in greyed_x]
                return name, cands[-1], f"向聽 {smin}，有效牌並列，往後多看一步後 {name} 最好（下一步進張品質 {top}）" + note
        kv = {t: keep_value(t, counts, rem) for t in allowed}
        lowest = min(kv.values())
        low = [t for t in allowed if kv[t] <= lowest + 1e-9]
        if len(low) == 1:
            tid = low[0]
            why = f"向聽 {smin}，{len(allowed)} 種並列，依牌的價值先打 {R.NAMES[tid]}" + note
        else:
            low, _lo = _safer_of(low, rem, pond_counts)          # 所有判斷都分不出高下、原本要交給模型隨便挑：先挑牌面比較安全的（模擬 600 場：+6.3 ±9.0，胡牌率 0.243→0.252）
            if len(low) == 1:
                tid = low[0]
                name = R.NAMES[tid]
                cands = [(x, y) for n, x, y in hand["concealed"] if n == name and x not in greyed_x]
                return name, cands[-1], f"向聽 {smin}，{len(allowed)} 種並列，價值也一樣，挑牌面比較安全的 {name}（危險度 {_lo:.1f}）" + note
            mask = np.zeros(34, bool)
            mask[low] = True
            tid = int(agent.discard(build_obs(hand, pond_counts, opp_melds=opp_melds, wall=wall), mask))
            why = f"向聽 {smin}，{len(low)} 種價值也並列，由模型挑" + note
    name = R.NAMES[tid]
    cands = [(x, y) for n, x, y in hand["concealed"] if n == name and x not in greyed_x]
    return name, cands[-1], why


def win_tiles(counts, m):
    """手牌（張數除以 3 餘 1）目前聽哪些牌：加上那張後向聽 -1 的牌編號清單"""
    out = []
    for x in range(34):
        if counts[x] >= 4:
            continue
        c = counts[:]
        c[x] += 1
        if L.shanten(c, m) == -1:
            out.append(x)
    return out


def own_turn_kong(counts, m, melds):
    """自己回合的槓（暗槓 / 加槓）：槓等於『把那張牌拿走，再多摸一張』。
    只有拿走之後離胡牌的距離（向聽數）不比現在最好的打法更差，才槓。
    回傳 (牌編號或 None, 說明)。"""
    opts = L.discard_options(counts, m)
    before = min(opts.values())
    tenpai = before <= 0                                     # 已經聽牌（加槓、暗槓後摸的牌可以自摸；只有明槓不行）
    best_w = 0
    if tenpai:
        for d, sv in opts.items():
            if sv == before:
                c = counts[:]
                c[d] -= 1
                best_w = max(best_w, len(win_tiles(c, m)))
    pons = {NAME2ID[g[0]] for g in melds if len(g) == 3 and len(set(g)) == 1 and g[0] in NAME2ID}
    worst = None
    for t in range(34):
        if counts[t] == 4:                                   # 暗槓：四張都在手上
            c = counts[:]
            c[t] -= 4
            s = L.shanten(c, m + 1)
            kind = "暗槓"
            if tenpai and len(win_tiles(c, m + 1)) < best_w:
                worst = f"暗槓 {R.NAMES[t]} 會讓聽的牌變少，已經聽牌不槓"
                continue
        elif counts[t] >= 1 and t in pons:                   # 加槓：已經碰了，手上又有第四張
            if tenpai:                                       # 加槓後摸的牌可以自摸（只有「明槓」不行）：只要加完還聽同樣的牌就槓，否則不槓
                c = counts[:]
                c[t] -= 1
                w_after = len(win_tiles(c, m))
                if w_after >= best_w and w_after > 0:
                    return t, f"加槓 {R.NAMES[t]}：已經聽牌，加完還是聽 {w_after} 種牌，加槓後多摸一張還能自摸"
                worst = f"加槓 {R.NAMES[t]} 會讓聽的牌變少或不再聽牌，不槓"
                continue
            c = counts[:]
            c[t] -= 1
            s = L.shanten(c, m)
            kind = "加槓"
        else:
            continue
        if s <= before:
            return t, f"{kind} {R.NAMES[t]}：向聽 {before} → {s}，不會拆壞牌型"
        worst = f"{kind} {R.NAMES[t]} 會讓向聽 {before} → {s}（拆到順子或搭子）"
    return None, worst or "沒有可槓的牌"


@lru_cache(maxsize=100000)
def _sets(c, i=0):
    """手牌最多能湊出幾組完整的順子 / 刻子（不含搭子、對子）"""
    c = list(c)
    while i < 34 and c[i] == 0:
        i += 1
    if i >= 34:
        return 0
    c[i] -= 1
    best = _sets(tuple(c), i)                        # 這張不用
    c[i] += 1
    if c[i] >= 3:
        c[i] -= 3
        best = max(best, 1 + _sets(tuple(c), i))
        c[i] += 3
    if i < 27 and i % 9 <= 6 and c[i + 1] and c[i + 2]:
        c[i] -= 1; c[i + 1] -= 1; c[i + 2] -= 1
        best = max(best, 1 + _sets(tuple(c), i))
        c[i] += 1; c[i + 1] += 1; c[i + 2] += 1
    return best


def in_set(counts, x):
    """牌 x 是否已經在手上一組完整的順子 / 刻子裡"""
    if counts[x] >= 3:
        return True
    if x < 27:
        p = x % 9
        for a in (-2, -1, 0):
            if 0 <= p + a and p + a + 2 <= 8 and all(counts[x + a + i] >= 1 for i in range(3)):
                return True
    return False


PON_EQUAL = True        # 向聽沒變也碰（還沒聽牌時）。想關掉就改成 False
CHI_MIN_OUTS = 8        # 吃完還沒聽牌時，最佳打法的有效牌至少要這麼多張，否則牌型太死不吃


def _load_champion():
    """若 bot.py 旁邊有 champion.json（autotune.py 調出來的數字），就套用；沒有就用上面的預設值"""
    global FOLD_WITHIN, DEF_MULT, REM1_W, CHI_MIN_OUTS
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "champion.json")
    if not os.path.exists(p):
        return
    try:
        q = json.load(open(p, encoding="utf-8")).get("params", {})
        # fold_within 固定用上面設定的 14（剩牌 30 張下車），不讓 champion.json 蓋掉
        DEF_MULT = float(q.get("def_mult", DEF_MULT))
        REM1_W = float(q.get("rem1_w", REM1_W))
        CHI_MIN_OUTS = int(q.get("chi_outs", CHI_MIN_OUTS))
        print(f"[champion.json] 套用 {q}")
    except Exception as e:
        print("[champion.json] 讀取失敗，使用預設值：", e)


_load_champion()


def offer_ok(hand, buttons, offered, seat):
    """被打出的牌和畫面上的按鈕對不對得上（讀錯箭頭指的牌時，這裡會擋下來）：
    有「碰」→ 我手上要有 2 張以上；有「槓」→ 3 張以上；有「吃」→ 一定是上家打的數牌"""
    if offered is None:
        return False
    counts, _, _ = hand_info(hand)
    if "pon" in buttons and counts[offered] < 2:
        return False
    if "kong" in buttons and counts[offered] < 3:
        return False
    if "chi" in buttons and (seat != 3 or offered >= 27):
        return False
    if "chi" in buttons and "pon" not in buttons and not C.feasible_los(counts, offered):
        return False                                   # 出現「吃」就一定吃得到：手上要有能和它組成順子的兩張牌，否則一定是讀錯了被打出的牌
    return True


def _improve_kinds(counts, m, rem):
    """還沒摸牌時，有幾「種」牌摸到會讓向聽數變小（洞的數量，不看張數）"""
    base = L.shanten(counts, m)
    n = 0
    for t in range(34):
        if rem[t] <= 0:
            continue
        counts[t] += 1
        if L.shanten(counts, m) < base:
            n += 1
        counts[t] -= 1
    return n


PON_EQ_HOLES = 3           # 離聽牌只差 1 向聽、碰了向聽沒變：碰完能進聽的牌要比不碰多至少這麼多「種」才碰


@lru_cache(maxsize=100000)
def _best_ryan(c, i=0):
    """手牌拆成 (完整順子 / 刻子數, 兩面搭數)，先求順刻子多、再求兩面搭多；兩面搭 = 相鄰兩張且兩端都能成順子（23 ~ 78）"""
    c = list(c)
    while i < 34 and c[i] == 0:
        i += 1
    if i >= 34:
        return (0, 0)
    c[i] -= 1
    best = _best_ryan(tuple(c), i)                       # 這張當廢牌 / 其他搭
    c[i] += 1
    def up(r, a, b):
        return (r[0] + a, r[1] + b)
    if c[i] >= 3:
        c[i] -= 3
        best = max(best, up(_best_ryan(tuple(c), i), 1, 0))
        c[i] += 3
    if i < 27 and i % 9 <= 6 and c[i + 1] and c[i + 2]:
        c[i] -= 1; c[i + 1] -= 1; c[i + 2] -= 1
        best = max(best, up(_best_ryan(tuple(c), i), 1, 0))
        c[i] += 1; c[i + 1] += 1; c[i + 2] += 1
    if i < 27 and 1 <= i % 9 <= 6 and c[i + 1]:           # 兩面搭：23、34、45、56、67、78
        c[i] -= 1; c[i + 1] -= 1
        best = max(best, up(_best_ryan(tuple(c), i), 0, 1))
        c[i] += 1; c[i + 1] += 1
    return best


PON_NO_DEAD_LEFTOVER = True   # 不碰「拆掉順子、剩嵌張 / 邊張」的牌：3445 碰 4、1233 碰 3、7789 碰 7 這類


def _dead_leftover(counts, t):
    """手上正好有一對 t，而且 t 還和另外兩張組成順子；碰掉這一對之後，剩下那兩張只剩嵌張或邊張（醜搭）→ True。
    例：3445 碰 4 剩 35、1233 碰 3 剩 12、7789 碰 7 剩 89。剩下是兩面（如 2344 碰 4 剩 23）或還有別的牌能湊（如 34455 碰 4 還有 55）就不算。"""
    if t >= 27 or counts[t] != 2:
        return False
    p = t % 9
    def n(d):
        return counts[t + d] if 0 <= p + d <= 8 else 0
    if not ((n(-1) and n(1)) or (n(-2) and n(-1)) or (n(1) and n(2))):
        return False                                   # 這對不在順子裡
    left = {d: n(d) for d in (-2, -1, 1, 2)}
    if max(left.values()) >= 2:
        return False                                   # 還有對子 / 刻子可以湊
    for d in (-2, 1):                                  # 相鄰兩張（不經過 t）：有兩面搭就不算醜
        if left[d] and left[d + 1] and 1 <= p + d <= 6:
            return False
    return True                                        # 剩下全是孤張 / 嵌張 / 邊張：3445 碰 4、1233 碰 3、7789 碰 7、67789 碰 7


from functools import lru_cache as _lru


@_lru(maxsize=50000)
def _units_gen(c, i=0):
    """寬鬆算搭：不要求先湊最多完整順子，任何拆法裡搭數最多的那種（3455 算 34 + 55 = 2 搭，順子 / 刻子 / 兩面 / 對子各 1，邊張 / 嵌張 0.5）。
    只拿來判斷「手上搭子是不是已經夠了」，不拿來算向聽。"""
    c = list(c)
    while i < 34 and c[i] == 0:
        i += 1
    if i >= 34:
        return 0.0
    c[i] -= 1
    best = _units_gen(tuple(c), i)
    c[i] += 1
    if c[i] >= 3:
        c[i] -= 3; best = max(best, 1.0 + _units_gen(tuple(c), i)); c[i] += 3
    if c[i] >= 2:
        c[i] -= 2; best = max(best, 1.0 + _units_gen(tuple(c), i)); c[i] += 2
    if i < 27:
        p = i % 9
        if p + 2 <= 8 and c[i + 1] and c[i + 2]:
            c[i] -= 1; c[i + 1] -= 1; c[i + 2] -= 1
            best = max(best, 1.0 + _units_gen(tuple(c), i))
            c[i] += 1; c[i + 1] += 1; c[i + 2] += 1
        for a_ in (1, 2):
            if p + a_ <= 8 and c[i + a_]:
                w = 1.0 if (a_ == 1 and 1 <= p <= 6) else 0.5
                c[i] -= 1; c[i + a_] -= 1
                best = max(best, w + _units_gen(tuple(c), i))
                c[i] += 1; c[i + a_] += 1
    return best


def _pon_breaks_run(counts, t, m, sa):
    """碰 t（手上正好一對）會拆掉手上現成的順子時，回傳「不碰的理由」，可以碰回傳 None。
    - 剩下的兩張變成嵌張 / 邊張（3445 碰 4、1233 碰 3、7789 碰 7）：一律不碰
    - 剩下的牌裡有現成的刻子（344555 碰 4 還有 555）：可以碰，等於白賺一組
    - 剩下是對子（34455 碰 4 剩 55）：碰完搭數沒變多，除非碰完聽牌，否則不碰\n    - 剩下是兩面搭（2344 碰 4 剩 23）：搭子還不夠（<6 搭）才碰；搭子夠了就不需要拆順子去碰"""
    if t >= 27 or counts[t] != 2:
        return None
    p = t % 9
    def n(d):
        return counts[t + d] if 0 <= p + d <= 8 else 0
    in_run = (n(-1) and n(1)) or (n(-2) and n(-1)) or (n(1) and n(2))
    if not in_run:
        return None
    if _dead_leftover(counts, t):
        return "會拆掉手上現成的順子，剩下的兩張變成嵌張 / 邊張（醜搭）"
    if max(n(-2), n(-1), n(1), n(2)) >= 3:
        return None
    if max(n(-2), n(-1), n(1), n(2)) >= 2 and sa > 0:      # 34455 碰 4 剩 55：碰完還是同樣兩搭、沒有多一搭 → 除非碰完聽牌，否則不碰
        return "會拆掉手上現成的順子，碰完搭數沒有變多（除非碰聽，否則不碰）"
    c2 = list(counts); c2[t] -= 2
    if (m + 1) + _groups2(tuple(c2)) <= m + _groups2(tuple(counts)) + 1e-9 and sa > 0:   # 56778 碰 7：567 + 78 兩面 → 777 + 56 兩面 + 孤張 8，搭數沒有增加，只是把雙頭搭拆掉，不碰
        return "會拆掉手上現成的順子（雙頭搭），碰完搭數沒有增加，不碰"
    if blocks_enough(tuple(counts), m) or m + _units_gen(tuple(counts)) >= 6:      # 3455 這種「34 + 55」兩搭也算（寬鬆算法），已經夠搭就不用碰
        return "會拆掉手上現成的順子，而且搭子已經夠了（不需要靠碰來湊搭）"
    return None


def decide_prompt(hand, buttons, offered, seat, wall=None):
    """依牌理決定要點哪個按鈕。offered = 被打出的牌編號（看不出來是 None），seat = 誰打的（相對座位）。
    回傳 (按鈕名稱, 說明)。吃碰只有在『向聽數變小』時才接受；槓一律接受。"""
    counts, m, _ = hand_info(hand)
    my_turn = sum(counts) % 3 == 2
    if my_turn and "kong" in buttons and "pon" not in buttons and "chi" not in buttons:
        _, melds_ = counts_and_melds(hand)
        t_, why_ = own_turn_kong(counts, m, melds_)
        return ("kong", why_) if t_ is not None else ("pass", "不槓：" + why_)
    if offered is None:
        return "pass", "看不出被打出的是哪一張，保守起見過"
    t = offered
    s_before = L.shanten(counts, m)
    if counts[t] >= 3 and seat == 3 and t >= 27:           # 手上已有三張字牌（刻子），上家打出第四張：碰了沒有用，一律不碰
        return "pass", f"手上已有三張 {R.NAMES[t]}，上家打的第四張不需要碰"
    if "pon" in buttons and counts[t] >= 3 and "kong" not in buttons:   # 手上已有三張（現成的刻子）：只有碰完「完整面子變多」或「向聽變小」才碰
        c3 = counts[:]                                                    # 例：78999 碰 9 → 789 + 副露 999，面子 1 → 2，要碰；7999 碰 9 → 剩 79（嵌張），面子沒變多，不碰
        c3[t] -= 2
        sa3 = min(L.discard_options(c3, m + 1).values())
        if sa3 >= s_before and _sets(tuple(c3)) + 1 <= _sets(tuple(counts)):
            return "pass", f"手上已有三張 {R.NAMES[t]}（現成的刻子），碰了只剩一張孤張、完整面子沒有變多、向聽沒有變小，不碰"
    if "kong" in buttons and counts[t] >= 3:
        if s_before <= 0:                                  # 已經聽牌：明槓後摸的牌不能自摸，不槓（刻子留著就好）
            return "pass", f"已經聽牌，明槓 {R.NAMES[t]} 後摸的牌不能自摸，不槓"
        ck = counts[:]
        ck[t] -= 3
        s_kong = L.shanten(ck, m + 1)                      # 槓完（多摸一張補牌）離胡牌的向聽數
        cp = counts[:]
        cp[t] -= 2
        s_pon = min(L.discard_options(cp, m + 1).values())   # 只碰的話，打完一張後的向聽數
        if s_kong <= s_before and s_kong <= s_pon:
            return "kong", f"手上有三張 {R.NAMES[t]}，明槓：向聽 {s_before} → {s_kong}（只碰是 {s_pon}），不會拆壞牌型"
        # 槓會拆到順子 / 搭子（比只碰差）→ 不槓，往下看要不要碰
    best = None                                            # (向聽, 按鈕, 說明)
    pon_skip = None
    if "pon" in buttons and counts[t] >= 2:
        c = counts[:]
        c[t] -= 2
        sa = min(L.discard_options(c, m + 1).values())
        other_pairs = sum(1 for x in range(34) if x != t and counts[x] >= 2)          # 手上除了這對以外，還有沒有別的對子 / 刻子可以當眼睛
        ryan_left = _best_ryan(tuple(c))[1]                                          # 碰掉這對之後，剩下的牌有幾個兩面搭
        keep_eye = s_before <= 1 and other_pairs == 0 and ryan_left >= 2             # 只有「一個眼睛 + 兩個兩面搭」這種漂亮牌型才不碰掉眼睛；剩下的搭是嵌張 / 邊張（醜搭）就可以碰                                # 已經接近聽牌（一摸聽 / 一吃聽）而且這是唯一的眼睛：不要碰掉
        if sa < s_before or (sa == s_before and not keep_eye and (t >= 31 or (PON_EQUAL and s_before >= 1))):   # 向聽沒變、離聽牌還遠時也碰：碰等於憑空多拿一張牌（模擬 600 場胡牌率 0.243→0.250）；接近聽牌時不碰掉唯一的眼睛
            ok_pon = True
            if sa == s_before == 0:                              # 已經聽牌、碰了還是聽牌：只有碰完能胡的牌變多才碰，否則留著不碰（碰了只是少一張暗牌、多露一組，沒有好處）
                rem_h = [max(0, 4 - x) for x in counts]
                rem_h[t] = max(0, rem_h[t] - 1)
                w_stay = 0
                for u in range(34):
                    if rem_h[u] > 0:
                        counts[u] += 1
                        if L.shanten(counts, m) < 0:
                            w_stay += rem_h[u]
                        counts[u] -= 1
                w_pon = 0
                for d_, sh_ in L.discard_options(c, m + 1).items():
                    if sh_ == 0:
                        c2_ = c[:]
                        c2_[d_] -= 1
                        w_pon = max(w_pon, L.ukeire(c2_, m + 1, rem_h)[1])
                if w_pon <= w_stay:
                    ok_pon = False
                    pon_skip = f"已經聽牌，碰 {R.NAMES[t]} 後能胡的牌沒有變多（{w_stay} → {w_pon} 張），不碰"
            if sa == s_before and s_before == 1 and PON_EQ_HOLES > 0 and seat == 3:       # 只限上家打的牌；其他家打的照原本的規則
                rem_h = [max(0, 4 - x) for x in counts]
                rem_h[t] = max(0, rem_h[t] - 1)
                k_stay = _improve_kinds(counts[:], m, rem_h)
                k_pon = 0
                for d_, sh_ in L.discard_options(c, m + 1).items():
                    if sh_ == sa:
                        c2_ = c[:]
                        c2_[d_] -= 1
                        k_pon = max(k_pon, _improve_kinds(c2_, m + 1, rem_h))
                if k_pon < k_stay + PON_EQ_HOLES:
                    ok_pon = False
                    pon_skip = f"碰 {R.NAMES[t]} 向聽沒變（已經 {s_before} 向聽），能進聽的牌只從 {k_stay} 種變 {k_pon} 種（要多 {PON_EQ_HOLES} 種以上才碰），不碰"
            if PON_NO_DEAD_LEFTOVER:
                why_no = _pon_breaks_run(counts, t, m, sa)
                if why_no:
                    ok_pon = False
                    pon_skip = f"碰 {R.NAMES[t]} {why_no}，不碰"
            if ok_pon:
                best = (sa, "pon", f"碰 {R.NAMES[t]}：向聽 {s_before} → {sa}" + ("（向聽沒變，但碰等於多拿一張牌、加快成牌）" if sa == s_before else ""))
    if "chi" in buttons and seat == 3 and 0 <= t < 27:
        pos = t % 9
        for a_, b_ in ((-2, -1), (-1, 1), (1, 2)):
            if 0 <= pos + a_ <= 8 and 0 <= pos + b_ <= 8 and counts[t + a_] > 0 and counts[t + b_] > 0:
                c = counts[:]
                c[t + a_] -= 1
                c[t + b_] -= 1
                sa = min(L.discard_options(c, m + 1).values())
                if sa > 0:
                    if _sets(tuple(c)) + 1 <= _sets(tuple(counts)):
                        continue                           # 吃完完整的順子 / 刻子沒有變多（等於拆掉現成的順子換一組，牌型變醜）：不吃
                                                           # （手上有兩張 3萬、兩張 4萬 時，拿一張出來吃 345，234 還在，不算拆）
                    _, tb_ = L.best_discards(c, m + 1, [max(0, 4 - x) for x in counts])
                    if max((u for _, u in tb_.values()), default=0) < CHI_MIN_OUTS:
                        continue                           # 吃完有效牌太少：不吃
                if sa < s_before and (best is None or sa < best[0]):
                    best = (sa, "chi", f"吃 {R.NAMES[t]}：向聽 {s_before} → {sa}")
    if best:
        dl = draws_left(wall)
        if dl is not None and dl <= FOLD_WITHIN and best[0] > 0:
            return "pass", f"再 {dl} 張流局，吃碰後仍沒聽牌（向聽 {best[0]}），不叫牌、保持安全"
        return best[1], best[2]
    if pon_skip:
        return "pass", pon_skip
    return "pass", f"{R.NAMES[t]} 對牌型沒有幫助（向聽 {s_before}），不吃不碰"


# ---------------------------------------------------------------- 主迴圈
def signature(kind, info):
    if kind == "settlement":
        return ("settlement",)
    if kind == "prompt":
        return ("prompt", tuple(sorted(info["buttons"])))
    if kind == "chi_choice":
        return ("chi_choice", tuple(n for n, _, _ in info["hand"]["concealed"]))
    h = info["hand"]
    return (kind, tuple(n for n, _, _ in h["concealed"]), tuple(map(tuple, h["melds"])), h["uncertain"])


class Recorder:
    """把每一把的結果記在 logs\\results.csv，並在畫面上顯示累計勝率；也可存下畫面供之後分析。"""

    FIELDS = ["時間", "模型", "第幾把", "結果", "打牌次數", "碰", "吃", "槓"]

    def __init__(self, model_name, save_turns=False, tag=""):
        os.makedirs("logs", exist_ok=True)
        self.path = os.path.join("logs", f"results{'_' + tag if tag else ''}.csv")
        self.session = datetime.datetime.now().strftime("%Y%m%d_%H%M%S") + (f"_{tag}" if tag else "")
        self.model = model_name
        self.save_turns = save_turns
        self.dir = os.path.join("logs", self.session)
        os.makedirs(self.dir, exist_ok=True)
        if not os.path.exists(self.path):
            with open(self.path, "w", newline="", encoding="utf-8-sig") as f:
                csv.writer(f).writerow(self.FIELDS)
        self.dec_path = os.path.join("logs", f"decisions{'_' + tag if tag else ''}.jsonl")
        self.n = 0
        self.stat = {"win": 0, "dealin": 0, "other_win": 0, "draw": 0}
        self.reset_hand()

    def decision(self, **kw):
        """每一步決策存成一行 JSON（logs\\decisions*.jsonl），供賽後分析：哪一把、手牌、打了什麼、為什麼。"""
        kw = {"date": datetime.datetime.now().strftime("%Y-%m-%d"), "time": datetime.datetime.now().strftime("%H:%M:%S"), "session": self.session, "hand_no": self.n + 1, **kw}
        try:
            with open(self.dec_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(kw, ensure_ascii=False) + "\n")
        except OSError:
            pass

    def reset_hand(self):
        self.h = {"discards": 0, "pon": 0, "chi": 0, "kong": 0}

    def note(self, key):
        self.h[key] += 1

    def turn_frame(self, img):
        if self.save_turns and self.h["discards"] % 3 == 0:
            img.convert("RGB").save(os.path.join(self.dir, f"turn_{self.n + 1:03d}_{self.h['discards']:02d}.jpg"), quality=85)

    def stuck_frame(self, img):
        self.stuck = getattr(self, "stuck", 0) + 1
        if self.stuck <= 20:
            img.convert("RGB").save(os.path.join(self.dir, f"stuck_{self.stuck:02d}.jpg"), quality=90)

    def misread_frame(self, img, tag):
        """舉起的牌和預期不符時，把『點之前』和『點之後』的畫面都存下來（logs\\<時間>\\misread_XX_*.jpg），供事後檢查讀錯哪張"""
        self.misread = getattr(self, "misread", 0) + (1 if tag == "before" else 0)
        if self.misread <= 30:
            img.convert("RGB").save(os.path.join(self.dir, f"misread_{self.misread:02d}_{tag}.jpg"), quality=90)

    def finish_hand(self, img, outcome):
        self.n += 1
        if outcome["me"] == "win":
            res = "我胡牌"
            self.stat["win"] += 1
        elif outcome["me"] == "dealin":
            res = "我放槍"
            self.stat["dealin"] += 1
        elif outcome["others_win"]:
            res = "別人胡牌"
            self.stat["other_win"] += 1
        else:
            res = "流局"
            self.stat["draw"] += 1
        with open(self.path, "a", newline="", encoding="utf-8-sig") as f:
            csv.writer(f).writerow([datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"), self.model, self.n, res,
                                    self.h["discards"], self.h["pon"], self.h["chi"], self.h["kong"]])
        img.convert("RGB").save(os.path.join(self.dir, f"settle_{self.n:03d}.jpg"), quality=85)
        s = self.stat
        rate = 100.0 * s["win"] / self.n
        msg = (f"第 {self.n} 把：{res}（打 {self.h['discards']} 張，碰 {self.h['pon']} 吃 {self.h['chi']} 槓 {self.h['kong']}）"
               f"｜累計 胡 {s['win']} / 放槍 {s['dealin']} / 別人胡 {s['other_win']} / 流局 {s['draw']}，胡牌率 {rate:.0f}%")
        self.reset_hand()
        return msg


def beep():
    try:
        import winsound
        winsound.Beep(1000, 400)
    except Exception:
        print("\a", end="")


def run(dev, agent, live, max_steps=None, sleep=0.15, log=print, rec=None):
    rec = rec or Recorder("test")
    _print = log
    def log(msg):                                        # 畫面上印的每一行，同時存進 logs\\<時間>\\console.txt，不用從視窗複製
        _print(msg)
        try:
            with open(os.path.join(rec.dir, "console.txt"), "a", encoding="utf-8") as f_:
                f_.write(f"{time.strftime('%H:%M:%S')} {msg}\n")
        except Exception:
            pass
    temps = R.load_templates("templates")
    ui = V.load_ui()
    taps, tap_times = 0, []
    last_sig, same, acted_sig, last_tap = None, 0, None, 0.0
    other_since = None
    retries = {}
    last_diag = 0.0
    tracker = P.PondTracker()
    mtrack = MO.MeldTracker()
    digits = CN.load_digits()
    wtrack = CN.WallTracker()
    last_own = []                       # 這把我最後一次看到的全部牌（暗牌＋副露），結算時用來認出『哪一列是我』
    wall = None
    pending_chi = None
    chi_forbid = None                   # 剛吃完牌：被吃的那種牌（食替）這回合不能打，遊戲會把它壓暗；萬一壓暗沒讀到，這裡再保險一次
    chi_tries = 0
    step = 0

    def tap(x, y, why):
        nonlocal taps, last_tap
        now = time.time()
        tap_times[:] = [t for t in tap_times if now - t < 60]
        if len(tap_times) >= MAX_TAPS_PER_MIN:
            log("!! 一分鐘內點擊太多次，自動停止（防失控）")
            raise SystemExit(1)
        wait = TAP_MIN_GAP - (now - last_tap)
        if wait > 0:
            time.sleep(wait)
        if live:
            dev.tap(x, y)
        tap_times.append(time.time())
        last_tap = time.time()
        taps += 1
        log(f"  {'點擊' if live else '[試跑] 會點擊'} ({x}, {y})：{why}")

    while max_steps is None or step < max_steps:
        step += 1
        t_loop = time.time()
        img = dev.screen()
        t_cap = time.time() - t_loop
        kind, info = V.classify_screen(img, temps, ui)
        sig = signature(kind, info)
        same = same + 1 if sig == last_sig else 1
        last_sig = sig
        if acted_sig is not None and sig != acted_sig and same >= STABLE_FRAMES:
            acted_sig = None                      # 畫面已經變了（我打完牌、輪到別人）→ 清掉「已處理」標記；
            retries.clear()                       # 否則下一輪摸到跟上一輪打出的同一張時，手牌看起來和上一輪一樣，會被誤判成「這手我做過了」而不出牌
        if kind == "other":
            other_since = other_since or time.time()
            waited = time.time() - other_since
            h = info["hand"]
            n_c = len(h["concealed"])
            # 輪到別人打牌時等幾秒是正常的；只有「手牌讀不出來」或「張數看起來該輪到我卻沒動作」才算可疑
            suspicious = h["uncertain"] > 0 or n_c == 0 or n_c % 3 == 2
            if (waited > 8 and suspicious or waited > 45) and time.time() - last_diag > 15:
                unk = "；".join(f"第 {i + 1} 張最像 {n}（差距 {d:.0f}，與第二名只差 {m:.0f}）" for i, n, d, m in h.get("unknown", []))
                log(f"?? 已等 {waited:.0f} 秒：暗牌 {len(h['concealed'])} 張、副露 {len(h['melds'])} 組、讀不出 {h['uncertain']} 張 {unk}")
                rec.stuck_frame(img)
                last_diag = time.time()
            if waited > ALERT_AFTER:
                log("?? 看不懂的畫面已超過 90 秒，請查看（可能斷線、彈窗或輪到我但讀不出牌）")
                beep()
                other_since = time.time()
        else:
            other_since = None
        retry_ok = kind == "chi_choice" and sig == acted_sig and time.time() - last_tap > 3.0 and chi_tries < 3
        if same < STABLE_FRAMES or (sig == acted_sig and not retry_ok):
            time.sleep(sleep)
            continue

        if kind == "settlement":
            x, y, _ = info["continue"]
            log("結算畫面")
            try:                                                 # 讀四家最後攤開的牌（供自動學習用）
                if ST.is_settlement(img):
                    rows_, win_ = ST.read_settlement(img)
                    me_ = 0                                              # 結算畫面第一列一定是自己；之後依序是 下家、對家、上家
                    waits_ = [ST.waits_of(r_, i_ == win_) for i_, r_ in enumerate(rows_)]
                    rec.decision(kind="settlement", rows=[[t["name"] for t in r_] for r_ in rows_], winner_row=win_,
                                 deal_in_row=ST.deal_in_row(img), me_row=me_, waits=waits_, own_last=last_own,
                                 opp_melds=mtrack.names,
                                 ponds=[[R.NAMES[t] for t in range(34) for _ in range(tracker.counts[sd][t])] for sd in range(4)])
            except Exception as e_:                              # 讀結算失敗不能影響主流程
                log(f"（結算牌讀取失敗：{e_}）")
            last_own = []
            log(rec.finish_hand(img, V.read_outcome(img)))
            try:
                _mn = [n for v in mtrack.names.values() for n in v]
                log(tracker.summary() + f"；別家副露共 {len(_mn)} 張，讀不出來 {_mn.count('?')} 張")
            except Exception as e_:
                log(f"（牌河統計失敗：{type(e_).__name__}）")
            msg_ = AL.after_hand()                               # 累積夠多把就在背景重新訓練防守模型
            if msg_:
                log(msg_)
            tracker.reset()
            mtrack.reset()
            wtrack.reset()
            wall = None
            tap(x, y, "繼續")
            acted_sig = sig
            time.sleep(2.0)
        elif kind == "prompt":
            hand = V.read_hand(img, temps)
            prev_counts = [row[:] for row in tracker.counts]
            tracker.observe(img, temps, hand_info(hand)[0])
            mtrack.update(MO.read_opp_melds(img, temps))
            ld = P.last_discard(img, temps)
            offered, seat = (ld[1], ld[0]) if ld else (None, None)
            time.sleep(0.25)                                     # 牌剛打出來可能還在飛 / 箭頭剛出現：等一下再讀一次，兩次不一樣就以後面（牌停好之後）那次為準
            try:
                img_b = dev.screen()
                ld_b = P.last_discard(img_b, temps)
                if ld_b and ld_b[1] is not None and (ld_b[1], ld_b[0]) != (offered, seat):
                    log(f"（第一次讀到 {R.NAMES[offered] if offered is not None else '?'}，牌停好後再讀是 {R.NAMES[ld_b[1]]}，以後者為準）")
                    rec.misread_frame(img, "offer_first")
                    rec.misread_frame(img_b, "offer_second")
                    ld, img = ld_b, img_b
                    offered, seat = ld_b[1], ld_b[0]
                tracker.observe(img_b, temps, hand_info(hand)[0])      # 牌停好之後再投一次票
            except Exception as e_:
                log(f"  （二次讀取失敗：{type(e_).__name__}）")
            if offered is not None and not offer_ok(hand, info["buttons"], offered, seat):
                log(f"（箭頭讀到的牌 {R.NAMES[offered]}（座位 {seat}）和按鈕 {info['buttons']} 對不上，當作沒讀到，重新判斷）")
                rec.misread_frame(img, "offer")
                offered, seat = None, None
            for attempt in range(5):                             # 按鈕剛跳出時，打出的牌可能還在飛、箭頭還沒出現：多等幾次
                if offered is not None:
                    break
                inc = [(sd, t) for sd in range(4) for t in range(34)
                       if tracker.counts[sd][t] > prev_counts[sd][t]]
                if "chi" in info["buttons"] and "pon" not in info["buttons"]:
                    inc = [x for x in inc if x[0] == 3]
                inc = [x for x in inc if offer_ok(hand, info["buttons"], x[1], x[0])]
                if len(inc) == 1:
                    seat, offered = inc[0]
                    log(f"（沒看到箭頭，由牌河比對推得被打出的是 {R.NAMES[offered]}）")
                    break
                time.sleep(0.4)
                img = dev.screen()
                tracker.observe(img, temps, hand_info(hand)[0])
                ld = P.last_discard(img, temps)
                if ld and ld[1] is not None and offer_ok(hand, info["buttons"], ld[1], ld[0]):
                    offered, seat = ld[1], ld[0]
                    log(f"（第 {attempt + 2} 次讀取才看到被打出的牌 {R.NAMES[offered]}）")
            if offered is None:
                log("?? 重試 5 次仍看不出被打出的牌，存下畫面供檢查")
                rec.stuck_frame(img)
            wall = sane_wall(wtrack.update(CN.read_remaining(img, digits)), tracker, hand, mtrack, log)
            btn, why = decide_prompt(hand, info["buttons"], offered, seat, wall)
            x, y, _ = info["buttons"][btn]
            log(f"出現按鈕 {sorted(info['buttons'])} → 選 {btn}（{why}）")
            rec.decision(kind="prompt", action=btn, buttons=sorted(info["buttons"]), offered=R.NAMES[offered] if offered is not None else None,
                         from_seat=seat, why=why, wall=wall, hand=[n for n, _, _ in hand["concealed"]], melds=hand["melds"])
            if btn in ("pon", "chi", "kong"):
                rec.note(btn)
            pending_chi = offered if btn == "chi" else None
            chi_forbid = R.NAMES[offered] if (btn == "chi" and offered is not None) else None
            chi_tries = 0
            tap(x, y, btn)
            acted_sig = sig
            time.sleep(0.6)
        elif kind == "chi_choice":
            hand = info["hand"]
            counts, m, melds = hand_info(hand)
            n = C.detect_n(img)
            t = pending_chi
            los = C.feasible_los(counts, t) if t is not None else []
            if t is None and n is not None:
                t, los = C.infer_offered(counts, C.read_box_tiles(img, temps, n))
                if t is not None:
                    log(f"（沒記到被打出的牌，由框內的牌反推是 {R.NAMES[t]}）")
            if n is None and len(los) in (2, 3):                    # 框數偵測不到時，用「可以吃的組合數」當框數
                n = len(los)
            if t is None or n is None or len(los) != n:
                chi_tries += 1
                rd = C.read_box_tiles(img, temps, n) if n else []
                log(f"?? 吃法選擇畫面：框數 {n}、可吃組合 {len(los)} 種，對不上，保守起見按 X 取消")
                log(f"   框內讀到：{[[R.NAMES[r] if r is not None else '?' for r in ids] for ids in rd]}；暗牌 {len(hand['concealed'])} 張、讀不出 {hand['uncertain']} 張；記到的被打出牌：{R.NAMES[t] if t is not None else '無'}")
                rec.stuck_frame(img)
                x, y = info["x"]
                chi_forbid = None
                tap(x, y, "取消（X）")
            else:
                rem = remaining_tiles(counts, melds, tracker.counts, mtrack.names)
                class _First:
                    def discard(self, o, mk):
                        return int(np.where(mk)[0][0])

                def _plan(c_after, lo_):                       # 吃完之後，bot 實際會打哪張（用同一套打牌判斷模擬），以及那張的危險度
                    nm = [R.NAMES[x] for x in range(34) for _ in range(c_after[x])]
                    h_ = {"melds": list(hand["melds"]) + [[R.NAMES[lo_ + k] for k in range(3)]],
                          "concealed": [(n_, i_ * 100, 990) for i_, n_ in enumerate(nm)], "greyed": [], "uncertain": 0, "unknown": []}
                    nm_, _, _ = decide_discard(_First(), h_, tracker.counts, mtrack.names, wall)
                    tid_ = NAME2ID[nm_]
                    return tid_, danger(tid_, rem, tracker.counts, None, {1: 1.0, 2: 1.0, 3: 1.0})

                lo, why = C.choose(counts, m, t, rem, los, plan_fn=_plan)
                idx = los.index(lo)
                reads = C.read_box_tiles(img, temps, n)[idx]
                want = {lo, lo + 1, lo + 2}
                bad = [r for r in reads if r is not None and r not in want]
                if len(bad) >= 2:
                    chi_tries += 1
                    log(f"?? 第 {idx + 1} 個框裡的牌（{[R.NAMES[r] if r is not None else '?' for r in reads]}）和預期不符，按 X 取消")
                    x, y = info["x"]
                    chi_forbid = None
                    tap(x, y, "取消（X）")
                else:
                    x = C.box_starts(n)[idx] + C.BOX_W // 2
                    log(f"吃法選擇（{n} 種）→ 選第 {idx + 1} 個：{why}")
                    rec.decision(kind="chi_choice", action="-".join(R.NAMES[lo + k] for k in range(3)), options=n, why=why,
                                 hand=[nm for nm, _, _ in hand["concealed"]])
                    chi_tries += 1
                    tap(x, C.CENTER_Y, f"選擇吃法 {'-'.join(R.NAMES[lo + k] for k in range(3))}")
            acted_sig = sig
            time.sleep(0.7)
        elif kind == "my_turn":
            hand = info["hand"]
            tracker.observe(img, temps, hand_info(hand)[0])
            mtrack.update(MO.read_opp_melds(img, temps))
            wall = sane_wall(wtrack.update(CN.read_remaining(img, digits)), tracker, hand, mtrack, log)
            if chi_forbid:
                gx_ = {x_ for _, x_ in hand.get("greyed", [])}
                extra_ = [(n_, x_) for n_, x_, _ in hand["concealed"] if n_ == chi_forbid and x_ not in gx_]
                if extra_ and len(extra_) < len(hand["concealed"]):
                    hand["greyed"] = list(hand.get("greyed", [])) + extra_
                    log(f"（剛吃完牌，{chi_forbid} 這回合不能打，已排除）")
                chi_forbid = None
            name, (x, y), why = decide_discard(agent, hand, tracker.counts, mtrack.names, wall)
            opp = "；".join(f"{ {1: '下家', 2: '對家', 3: '上家'}[sd] }副露 {' '.join(v)}" for sd, v in mtrack.names.items() if v)
            log(f"輪到我打牌（剩牌 {wall if wall is not None else '?'}{'；' + opp if opp else ''}），手牌：{' '.join(n for n, _, _ in hand['concealed'])}{('；自己副露：' + ' | '.join(' '.join(g) for g in hand['melds'])) if hand.get('melds') else ''} → 打 {name}（{why}）")
            last_own = [n for n, _, _ in hand["concealed"]] + [n for g in hand["melds"] for n in g]
            rec.turn_frame(img)
            rec.decision(kind="discard", action=name, why=why, wall=wall, hand=[n for n, _, _ in hand["concealed"]],
                         melds=hand["melds"], opp_melds=mtrack.names,
                         ponds=[[R.NAMES[t] for t in range(34) for _ in range(tracker.counts[sd][t])] for sd in range(4)])
            t_ana = time.time() - t_loop
            if FAST_DISCARD:
                now = time.time()                                # 連點兩下：舉起 + 打出
                wait = TAP_MIN_GAP - (now - last_tap)
                if wait > 0:
                    time.sleep(wait)
                if live:
                    dev.double_tap(x, y, DOUBLE_TAP_GAP)
                tap_times.extend([time.time(), time.time()])
                last_tap = time.time()
                taps += 2
                log(f"  {'連點兩下' if live else '[試跑] 會連點兩下'} ({x}, {y})：打出 {name}")
                rec.note("discards")
                if live and name in R.NAMES:
                    tracker.own_discard(R.NAMES.index(name))
                acted_sig = sig
                time.sleep(0.5)
                if live:                                          # 補刀：如果牌只舉起來沒打出去（第二下點空了），再點一次舉起的牌
                    try:
                        h3 = V.read_hand(dev.screen(), temps)
                        up = [xx for n, xx, yy in h3["concealed"] if yy < 960]
                        if len(up) == 1:
                            tap(up[0], 930, f"補點打出 {name}")
                    except Exception as e_:
                        log(f"  （連點後檢查失敗：{type(e_).__name__}）")
                time.sleep(0.2)
                log(f"  （本手耗時：截圖 {t_cap:.2f}s、讀牌與判斷 {t_ana:.2f}s、全程 {time.time() - t_loop:.2f}s）")
                continue
            tap(x, y, f"舉起 {name}")
            for _wait in range(5):                               # 等牌真的舉起來（動畫約 0.3~0.8 秒）才確認，最多等約 1.5 秒
                time.sleep(0.3)
                img2 = dev.screen()
                h2 = V.read_hand(img2, temps)
                raised_all = [(n, xx) for n, xx, yy in h2["concealed"] if yy < 960]
                if raised_all:
                    break
            raised = [n for n, _ in raised_all]
            # 舉起的牌如果剛好讀成 ?（舉起時位置偏移），改用位置判斷：只有一張被舉起、而且就在我點的位置
            same_spot = len(raised_all) == 1 and abs(raised_all[0][1] - x) <= 50 and raised_all[0][0] in (name, "?")
            if raised == [name] or same_spot or not live:
                tap(x, 930, f"打出 {name}")
                rec.note("discards")
                if live and name in R.NAMES:
                    tracker.own_discard(R.NAMES.index(name))
                acted_sig = sig
            else:
                retries[sig] = retries.get(sig, 0) + 1
                log(f"  舉起的牌是 {raised}，不是 {name}，這次不打，重新判斷（第 {retries[sig]} 次）")
                if retries[sig] == 1:
                    rec.misread_frame(img, "before")
                    rec.misread_frame(img2, "after")
                rec.stuck_frame(img2)
                if retries[sig] >= 3:
                    log("!! 同一手牌連續 3 次舉錯牌，先停手，請查看畫面")
                    beep()
                    acted_sig = sig
            time.sleep(0.6)
            log(f"  （本手耗時：截圖 {t_cap:.2f}s、讀牌與判斷 {t_ana:.2f}s、全程 {time.time() - t_loop:.2f}s）")
        time.sleep(sleep)
    return taps


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--live", action="store_true")
    p.add_argument("--dev", default=None)
    p.add_argument("--model", default="best.pt")
    p.add_argument("--confirmed", action="store_true", help="（由 multi.py 使用）已經確認過 CONFIRM")
    p.add_argument("--save-turns", action="store_true", help="每隔幾次打牌存下畫面（供辨識牌河時校準用，會佔硬碟）")
    args = p.parse_args()

    import adbtool
    devs = adbtool.dedupe(adbtool.reconnect())
    serial = args.dev or (devs[0] if len(devs) == 1 else None)
    if serial is None:
        sys.exit("請用 --dev 指定裝置。目前在線：" + (", ".join(devs) or "（沒有）"))

    if args.live and not args.confirmed:
        print("=" * 60)
        print("即將『真的點擊』遊戲畫面，自動幫您打牌、吃碰槓、按繼續。")
        print("只有在同桌的人都知道這是機器人時才可以使用。按 Ctrl+C 可隨時停止。")
        print("=" * 60)
        if input("確認請輸入 CONFIRM 並按 Enter：").strip() != "CONFIRM":
            sys.exit("沒有輸入 CONFIRM，已取消。")
    else:
        print("【試跑模式】只印出決定，不會點擊。要真的點擊請加 --live。")

    agent = load_agent(args.model) if os.path.exists(args.model) else load_agent("__missing__")
    print(f"裝置：{serial}。開始監看畫面……（Ctrl+C 停止）")
    try:
        run(Device(serial), agent, args.live, rec=Recorder(args.model, args.save_turns, tag=serial.replace(':', '_').replace('-', '_') if args.dev else ""))
    except KeyboardInterrupt:
        print("\n已停止。")


if __name__ == "__main__":
    main()
