"""台灣 16 張麻將引擎 v4（對照「鬥陣歡樂城」玩法頁的規則與台數表）

牌編號：0-8 萬、9-17 筒、18-26 條、27-30 東南西北、31-33 中發白；牆裡的花牌編號 34-41（春夏秋冬梅蘭菊竹）。
副露：('chi', 起始牌) / ('pon', 牌) / ('mk', 牌) 明槓（含加槓） / ('ck', 牌) 暗槓
動作（call）：0 過 / 1 碰 / 2,3,4 吃(CHI_PATTERNS) / 5 槓

v4 相對 v3 新增 / 修正（依玩法頁）：
  行牌禁制：吃碰後不能槓牌；吃上家的牌後不能打出「吃進的牌與另一端的牌」（食替）；明槓 / 加槓後補的牌不能自摸（暗槓可以，算槓上開花）；
           剩牌 20 張以內不能吃、碰、明槓（可暗槓 / 加槓；能胡就胡）；上家打的牌不能明槓（只能碰）；過水（沒摸牌前不能吃碰同一張牌）
  流程：補花從莊家開始；每局有莊家、風圈、連莊數（預設隨機抽，也可指定）；搶槓；八仙過海、七搶一
  台數：照台數表（莊家 / 連 N 拉 N 共 2N 台，莊家胡或被胡都要算）；平胡、獨聽、三 / 四 / 五暗坎、嚦咕嚦咕、花槓、海底撈月 / 撈魚 ...
  暫未實作：天聽 / 地聽 / 眼牌（需要「報聽」動作）、配牌花胡（機率極低）、過水胡
  不確定的計法（需用實戰結算畫面核對）：三元台 / 風台與大三元、大四喜是否另外疊加（這裡採「各自相加」）
"""
import random
import numpy as np

NUM_TILES = 34
OBS_DIM = 347          # 34 手牌 + 4*34 牌河 + 4*34 副露 + 2 + 34 被問的牌 + 1 自己槓牌旗標 + 4 花牌數
BASE, TAI = 300, 100   # 實際牌桌：底 300、每台 100（3:1）
CHI_PATTERNS = ((-2, -1), (-1, 1), (1, 2))
FLOWER_NAMES = ["春", "夏", "秋", "冬", "梅", "蘭", "菊", "竹"]     # 座位風 = 編號 % 4（東：春梅、南：夏蘭、西：秋菊、北：冬竹）
NO_CALL_WALL = 20      # 剩牌 20 張以內不能吃碰明槓
DRAW_WALL = 16         # 剩牌 16 張流局

_NAMES = ([f"{i}萬" for i in range(1, 10)] + [f"{i}筒" for i in range(1, 10)] +
          [f"{i}條" for i in range(1, 10)] + ["東", "南", "西", "北", "中", "發", "白"])


def tile_name(t):
    return _NAMES[t]


def suit_of(t):
    return t // 9 if t < 27 else 3


# ---------------------------------------------------------------- 胡牌判斷與拆解
def _sets(c, i, need):
    while i < 34 and c[i] == 0:
        i += 1
    if i == 34:
        return need == 0
    if need == 0:
        return False
    if c[i] >= 3:
        c[i] -= 3
        ok = _sets(c, i, need - 1)
        c[i] += 3
        if ok:
            return True
    if i < 27 and i % 9 <= 6 and c[i + 1] > 0 and c[i + 2] > 0:
        c[i] -= 1; c[i + 1] -= 1; c[i + 2] -= 1
        ok = _sets(c, i, need - 1)
        c[i] += 1; c[i + 1] += 1; c[i + 2] += 1
        if ok:
            return True
    return False


def _liguli(counts):
    """嚦咕嚦咕（八將半）：七個將 + 一個坎，必須門清（沒有任何副露）"""
    if sum(counts) != 17:
        return False
    for t in range(34):
        if counts[t] >= 3:
            c = list(counts)
            c[t] -= 3
            if all(x % 2 == 0 for x in c) and sum(c) == 14:
                return True
    return False


def is_win(counts, n_melds):
    """暗牌（含剛摸/剛胡的那張）+ n_melds 組副露（吃碰槓都算一組）能否湊成 5 組 + 一對，或嚦咕嚦咕"""
    need = 5 - n_melds
    c = list(counts)
    for p in range(34):
        if c[p] >= 2:
            c[p] -= 2
            ok = _sets(c, 0, need)
            c[p] += 2
            if ok:
                return True
    return n_melds == 0 and _liguli(counts)


def _enum(c, i, need, cur, out, pair):
    while i < 34 and c[i] == 0:
        i += 1
    if i == 34:
        if need == 0:
            out.append((pair, list(cur)))
        return
    if need == 0:
        return
    if c[i] >= 3:
        c[i] -= 3
        cur.append(("trip", i))
        _enum(c, i, need - 1, cur, out, pair)
        cur.pop()
        c[i] += 3
    if i < 27 and i % 9 <= 6 and c[i + 1] > 0 and c[i + 2] > 0:
        c[i] -= 1; c[i + 1] -= 1; c[i + 2] -= 1
        cur.append(("run", i))
        _enum(c, i, need - 1, cur, out, pair)
        cur.pop()
        c[i] += 1; c[i + 1] += 1; c[i + 2] += 1


def decomps(counts, need):
    """所有「一對 + need 組面子」的拆法：[(對子牌, [('trip'|'run', 起始牌), ...]), ...]"""
    c = list(counts)
    out = []
    for p in range(34):
        if c[p] >= 2:
            c[p] -= 2
            _enum(c, 0, need, [], out, p)
            c[p] += 2
    return out


def waits_of(counts16, n_melds):
    """16-3m 張暗牌聽哪些牌（只看牌型，不管場上還剩幾張）"""
    c = list(counts16)
    out = []
    for t in range(34):
        c[t] += 1
        if is_win(c, n_melds):
            out.append(t)
        c[t] -= 1
    return out


# ---------------------------------------------------------------- 台數
def count_tai(hand, melds, win_tile, zimo, seat, dealer, round_wind, flowers=(),
              bloom=False, haidi=False, robkong=False):
    """回傳 (台數, 說明 dict)。台數不含「莊家 / 連 N 拉 N」（那兩項隨付款人不同，在 _result 計算）。
    hand = 胡牌時的暗牌（含胡的那張 win_tile）；melds = [(種類, 牌)]"""
    total = list(hand)
    for kind, t in melds:
        if kind == "pon":
            total[t] += 3
        elif kind in ("mk", "ck"):
            total[t] += 4
        else:
            total[t] += 1; total[t + 1] += 1; total[t + 2] += 1
    nm = len(melds)
    menzen = all(k == "ck" for k, _ in melds)
    detail = {}
    base = 0
    if menzen:
        base += 1; detail["門清"] = 1
    if zimo:
        base += 1; detail["自摸"] = 1
    if menzen and zimo:
        base += 1; detail["門清自摸"] = 1
    if bloom:
        base += 1; detail["槓上開花"] = 1
    if haidi:
        base += 1; detail["海底撈月" if zimo else "海底撈魚"] = 1
    if robkong:
        base += 1; detail["搶槓"] = 1
    # 三元牌
    d3 = [d for d in (31, 32, 33) if total[d] >= 3]
    if d3:
        base += len(d3); detail["三元台"] = len(d3)
    if len(d3) == 3:
        base += 8; detail["大三元"] = 8
    elif len(d3) == 2 and total[[d for d in (31, 32, 33) if d not in d3][0]] == 2:
        base += 4; detail["小三元"] = 4
    # 風
    if total[27 + (seat - dealer) % 4] >= 3:
        base += 1; detail["門風台"] = 1
    if total[27 + round_wind] >= 3:
        base += 1; detail["圈風台"] = 1
    w3 = [w for w in range(27, 31) if total[w] >= 3]
    if len(w3) == 4:
        base += 16; detail["大四喜"] = 16
    elif len(w3) == 3 and total[[w for w in range(27, 31) if w not in w3][0]] == 2:
        base += 8; detail["小四喜"] = 8
    # 花色
    suits = {suit_of(t) for t in range(34) if total[t]}
    nsuit = suits - {3}
    if not nsuit:
        base += 8; detail["字一色"] = 8
    elif len(nsuit) == 1:
        v = 8 if 3 not in suits else 4
        base += v; detail["清一色" if v == 8 else "混一色"] = v
    # 花牌
    r = (seat - dealer) % 4
    n_f = sum(1 for f in flowers if f % 4 == r)
    if n_f:
        base += n_f; detail["花牌"] = n_f
    fs = set(flowers)
    for grp in ({0, 1, 2, 3}, {4, 5, 6, 7}):
        if grp <= fs:
            base += 2; detail["花槓"] = detail.get("花槓", 0) + 2
    # 全求：全部副露（沒有暗槓）、手上只剩一張、放槍
    if nm == 5 and not zimo and all(k != "ck" for k, _ in melds):
        base += 2; detail["全求"] = 2
    # 獨聽（只聽一張）
    c0 = list(hand)
    c0[win_tile] -= 1
    if len(waits_of(c0, nm)) == 1:
        base += 1; detail["獨聽"] = 1
    # ----- 取決於「怎麼拆牌」的台：平胡、碰碰胡、暗坎
    ck = sum(1 for k, _ in melds if k == "ck")
    chi_cnt = sum(1 for k, _ in melds if k == "chi")
    best_extra, best_detail = 0, {}
    opts = decomps(hand, 5 - nm)
    for pair, sets in opts:
        locs = []                                           # 胡的那張牌可能落在哪個位置
        if pair == win_tile:
            locs.append(("pair", None))
        for i, (kind, t) in enumerate(sets):
            if kind == "trip" and t == win_tile:
                locs.append(("trip", i))
            elif kind == "run" and t <= win_tile <= t + 2:
                locs.append(("run", i))
        for loc, idx in locs or [("pair", None)]:
            ex, dt = 0, {}
            trips = sum(1 for k, _ in sets if k == "trip")
            an = ck + trips - (1 if (not zimo and loc == "trip") else 0)
            if an >= 5:
                ex += 8; dt["五暗坎"] = 8
            elif an == 4:
                ex += 5; dt["四暗坎"] = 5
            elif an == 3:
                ex += 2; dt["三暗坎"] = 2
            if trips + sum(1 for k, _ in melds if k != "chi") == 5:
                ex += 4; dt["碰碰胡"] = 4
            if (not zimo and not flowers and chi_cnt + sum(1 for k, _ in sets if k == "run") == 5
                    and pair < 27 and loc == "run"):
                lo = sets[idx][1]
                two_sided = win_tile != lo + 1 and not (win_tile == lo and lo % 9 == 6) and not (win_tile == lo + 2 and lo % 9 == 0)
                if two_sided and all(t < 27 for t in range(34) if total[t]):
                    ex += 2; dt["平胡"] = 2
            if ex > best_extra:
                best_extra, best_detail = ex, dt
    if nm == 0 and _liguli(hand) and best_extra < 8:
        best_extra, best_detail = 8, {"嚦咕嚦咕": 8}
    base += best_extra
    detail.update(best_detail)
    return base, detail


def chi_options(hand, d):
    ok = [False, False, False]
    if d >= 27:
        return ok
    for i, (a, b) in enumerate(CHI_PATTERNS):
        x, y = d + a, d + b
        if 0 <= x < 27 and 0 <= y < 27 and suit_of(x) == suit_of(d) == suit_of(y) \
                and hand[x] > 0 and hand[y] > 0:
            ok[i] = True
    return ok


# ---------------------------------------------------------------- 遊戲
class Game:
    """agents[i] 需實作：
         discard(obs, mask34) -> 要打的牌 (0-33)
         call(obs, mask6)     -> 0 過 / 1 碰 / 2,3,4 吃 / 5 槓
       obs[342] == 1 表示「這是自己回合的槓牌詢問」（暗槓/加槓），此時只有動作 0 和 5 合法。
       dealer / round_wind / lian：莊家座位、風圈（0 東 ~ 3 北）、連莊數；沒指定就隨機抽（連莊數 0 最常見）。
    """

    def __init__(self, agents, seed=None, live_obs=True, dealer=None, round_wind=None, lian=None):
        self.agents = agents
        self.rng = random.Random(seed)
        self.live_obs = live_obs
        self._dealer, self._round_wind, self._lian = dealer, round_wind, lian

    def obs(self, seat, offered=None, self_kong=False):
        v = np.zeros(OBS_DIM, np.float32)
        v[:34] = np.array(self.hand[seat]) / 4
        for r in range(4):                      # r=0 自己, 1 下家, 2 對家, 3 上家
            k = (seat + r) % 4
            v[34 + 34 * r: 68 + 34 * r] = np.array(self.disc[k]) / 4
            v[170 + 34 * r: 204 + 34 * r] = np.array(self.mcnt[k]) / 4
            if not self.live_obs:
                v[343 + r] = len(self.flowers[k]) / 8
        v[306] = len(self.wall) / 144
        if not self.live_obs:
            v[307] = float(seat == self.dealer)
        if offered is not None:
            v[308 + offered] = 1.0
        v[342] = 1.0 if self_kong else 0.0
        return v

    # ---- 結算
    def _result(self, winner, tai, zimo, loser, detail=None, special=None):
        """tai = 不含莊家 / 連莊的台數。莊家胡、或付款人是莊家，要多算 莊家 1 台 + 連 N 拉 N 共 2N 台"""
        pay = [0] * 4
        extra = 1 + 2 * self.lian
        if special == "eight":                          # 八仙過海：三家賠付，不計莊家台，連莊台照算
            for s in range(4):
                if s != winner:
                    pay[s] -= BASE + TAI * (tai + 2 * self.lian)
                    pay[winner] += BASE + TAI * (tai + 2 * self.lian)
        elif winner is not None:
            def x_for(p):
                t = tai + (extra if (winner == self.dealer or p == self.dealer) else 0)
                return BASE + TAI * t
            payers = [s for s in range(4) if s != winner] if zimo else [loser]
            for s in payers:
                pay[s] -= x_for(s)
                pay[winner] += x_for(s)
        return {"payoff": pay, "winner": winner, "tai": tai, "zimo": zimo, "loser": loser, "detail": detail or {},
                "flowers": [len(f) for f in self.flowers], "dealer": self.dealer, "round_wind": self.round_wind,
                "lian": self.lian, "dealer_stays": winner is None or winner == self.dealer}

    def _win(self, w, zimo, loser, win_tile, bloom=False, robkong=False):
        haidi = zimo and len(self.wall) == DRAW_WALL
        tai, detail = count_tai(self.hand[w], self.melds[w], win_tile, zimo, w, self.dealer, self.round_wind,
                                self.flowers[w], bloom=bloom, haidi=haidi, robkong=robkong)
        return self._result(w, tai, zimo, loser, detail)

    # ---- 摸牌
    def _draw(self, s, back=False):
        """摸一張（花牌自動補花，從牌尾補）。牆只剩 16 張時回傳 None（流局）。
        回傳 牌編號 / None / ('eight', 座位) 八仙過海 / ('seven', 胡的座位, 放的座位) 七搶一"""
        self.pass_block[s].clear()
        while True:
            if len(self.wall) <= DRAW_WALL:
                return None
            t = self.wall.pop(0) if back else self.wall.pop()
            if t >= 34:
                f = t - 34
                for q in range(4):                           # 七搶一：別人持 7 花，這張剛好湊滿
                    if q != s and len(self.flowers[q]) == 7 and set(self.flowers[q]) | {f} == set(range(8)):
                        return ("seven", q, s)
                self.flowers[s].append(f)
                if len(self.flowers[s]) == 8:
                    return ("eight", s)
                back = True
                continue
            self.hand[s][t] += 1
            return t

    # ---- 槓
    def _self_kongs(self, s):
        h, out = self.hand[s], []
        for t in range(34):
            if h[t] == 4 or (h[t] == 1 and ("pon", t) in self.melds[s]):
                out.append(t)
        return out

    def _self_kong(self, s, t):
        h = self.hand[s]
        if h[t] == 4:
            h[t] -= 4
            self.melds[s].append(("ck", t))
            self.mcnt[s][t] += 4
            return "ck"
        h[t] -= 1
        self.melds[s][self.melds[s].index(("pon", t))] = ("mk", t)
        self.mcnt[s][t] += 1
        return "jia"

    # ---- 吃碰槓
    def _calls(self, cur, d):
        """其他玩家對 cur 打出的 d 的吃碰槓。回傳 (座位, 動作, 食替禁打集合) 或 None。
        剩牌 20 張以內不能叫；上家打的牌不能明槓；過水的牌（沒摸牌前）不能再吃碰。"""
        if len(self.wall) <= NO_CALL_WALL:
            return None
        order = [(cur + k) % 4 for k in (1, 2, 3)]
        for s in order:
            h = self.hand[s]
            if h[d] >= 2 and d not in self.pass_block[s]:
                can_kong = h[d] >= 3 and s != (cur + 1) % 4          # 打牌的人是我的上家（cur+1 的上家是 cur）→ 不能明槓
                mask = np.array([1, 1, 0, 0, 0, int(can_kong)], bool)
                a = self.agents[s].call(self.obs(s, d), mask)
                if not mask[a]:
                    a = 0
                if a == 5:
                    h[d] -= 3
                    self.melds[s].append(("mk", d))
                    self.mcnt[s][d] += 4
                    self.disc[cur][d] -= 1
                    return s, 5, set()
                if a == 1:
                    h[d] -= 2
                    self.melds[s].append(("pon", d))
                    self.mcnt[s][d] += 3
                    self.disc[cur][d] -= 1
                    return s, 1, set()
                self.pass_block[s].add(d)
        s = order[0]
        opts = chi_options(self.hand[s], d)
        if any(opts) and d not in self.pass_block[s]:
            mask = np.array([1, 0] + opts + [0], bool)
            a = self.agents[s].call(self.obs(s, d), mask)
            if a >= 2 and mask[a]:
                x, y = d + CHI_PATTERNS[a - 2][0], d + CHI_PATTERNS[a - 2][1]
                self.hand[s][x] -= 1
                self.hand[s][y] -= 1
                lo = min(d, x, y)
                self.melds[s].append(("chi", lo))
                for t in (d, x, y):
                    self.mcnt[s][t] += 1
                self.disc[cur][d] -= 1
                forbid = {d}                                           # 食替：不能打吃進的牌與另一端的牌
                if d == lo and lo % 9 <= 5:
                    forbid.add(lo + 3)
                if d == lo + 2 and lo % 9 >= 1:
                    forbid.add(lo - 1)
                return s, a, forbid
            self.pass_block[s].add(d)
        return None

    # ---- 一局
    def play(self):
        deck = [t for t in range(34) for _ in range(4)] + list(range(34, 42))
        self.rng.shuffle(deck)
        self.wall = deck
        self.dealer = self.rng.randrange(4) if self._dealer is None else self._dealer
        self.round_wind = self.rng.randrange(4) if self._round_wind is None else self._round_wind
        self.lian = (self.rng.choices([0, 1, 2, 3, 4], weights=[60, 20, 10, 6, 4])[0]) if self._lian is None else self._lian
        self.hand = [[0] * 34 for _ in range(4)]
        self.disc = [[0] * 34 for _ in range(4)]
        self.mcnt = [[0] * 34 for _ in range(4)]
        self.melds = [[] for _ in range(4)]
        self.flowers = [[] for _ in range(4)]
        self.pass_block = [set() for _ in range(4)]
        self.forbid = [set() for _ in range(4)]
        owed = [0] * 4
        for s in range(4):
            for _ in range(16):
                t = self.wall.pop()
                if t < 34:
                    self.hand[s][t] += 1
                else:
                    self.flowers[s].append(t - 34)
                    owed[s] += 1
        while any(owed):                                               # 補花：從莊家開始依次補，直到大家都沒有花
            for k in range(4):
                s = (self.dealer + k) % 4
                n, owed[s] = owed[s], 0
                for _ in range(n):
                    t = self.wall.pop(0)
                    if t >= 34:
                        self.flowers[s].append(t - 34)
                        owed[s] += 1
                    else:
                        self.hand[s][t] += 1
        for s in range(4):
            if len(self.flowers[s]) == 8:
                return self._result(s, 8, False, None, {"八仙過海": 8}, special="eight")
        for s, a in enumerate(self.agents):                            # 讓需要的玩家知道自己的座位、莊家、風圈（實戰從畫面讀）
            if hasattr(a, "bind"):
                a.bind(self, s)
        return self._loop(self.dealer, True, False, False, False)

    def _loop(self, cur, need_draw, back, no_win, no_kong):
        while True:
            h = self.hand[cur]
            win_tile = None
            if need_draw:
                r = self._draw(cur, back)
                if r is None:
                    return self._result(None, 0, False, None)
                if isinstance(r, tuple):
                    if r[0] == "eight":
                        return self._result(r[1], 8, False, None, {"八仙過海": 8}, special="eight")
                    q, s2 = r[1], r[2]                                   # 七搶一：q 胡，放槍的是 s2
                    res = self._result(q, 8, False, s2, {"七搶一": 8})
                    return res
                win_tile = r
                if not no_win and is_win(h, len(self.melds[cur])):
                    return self._win(cur, True, None, win_tile)
            need_draw = True
            no_win = False
            if not no_kong:                                              # 自己回合的暗槓 / 加槓（吃碰後的那一手不能槓）
                while True:
                    opts = self._self_kongs(cur)
                    if not opts:
                        break
                    t = opts[0]
                    a = self.agents[cur].call(self.obs(cur, t, self_kong=True), np.array([1, 0, 0, 0, 0, 1], bool))
                    if a != 5:
                        break
                    if h[t] == 1:                                        # 加槓：別人可以搶槓
                        for k in (1, 2, 3):
                            s2 = (cur + k) % 4
                            self.hand[s2][t] += 1
                            if is_win(self.hand[s2], len(self.melds[s2])):
                                return self._win(s2, False, cur, t, robkong=True)
                            self.hand[s2][t] -= 1
                    kind = self._self_kong(cur, t)
                    r = self._draw(cur, True)
                    if r is None:
                        return self._result(None, 0, False, None)
                    if isinstance(r, tuple):
                        if r[0] == "eight":
                            return self._result(r[1], 8, False, None, {"八仙過海": 8}, special="eight")
                        return self._result(r[1], 8, False, r[2], {"七搶一": 8})
                    if kind == "ck" and is_win(h, len(self.melds[cur])):  # 暗槓補牌可以自摸（槓上開花）；明槓 / 加槓補牌不行
                        return self._win(cur, True, None, r, bloom=True)
            no_kong = False
            back = False
            mask = np.array([c > 0 for c in h], bool)
            fb = self.forbid[cur]
            if fb:
                m2 = mask.copy()
                for t in fb:
                    m2[t] = False
                if m2.any():
                    mask = m2
                self.forbid[cur] = set()
            d = self.agents[cur].discard(self.obs(cur), mask)
            if not mask[d]:
                d = int(np.argmax(mask))
            h[d] -= 1
            self.disc[cur][d] += 1
            last_discard = len(self.wall) == DRAW_WALL
            for k in (1, 2, 3):
                s = (cur + k) % 4
                self.hand[s][d] += 1
                if is_win(self.hand[s], len(self.melds[s])):
                    tai, detail = count_tai(self.hand[s], self.melds[s], d, False, s, self.dealer, self.round_wind,
                                            self.flowers[s], haidi=last_discard)
                    return self._result(s, tai, False, cur, detail)
                self.hand[s][d] -= 1
            claim = self._calls(cur, d)
            if claim is None:
                cur = (cur + 1) % 4
            else:
                s, act, forbid = claim
                cur = s
                if act == 5:
                    back, no_win = True, True                            # 明槓後從牌尾補牌，不能自摸
                else:
                    need_draw = False                                    # 吃碰後直接打牌
                    no_kong = True                                       # 吃碰後那一手不能槓
                    self.forbid[s] = forbid
