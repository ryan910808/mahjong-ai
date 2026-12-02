"""台灣 16 張麻將引擎 v2（自我對弈訓練用）

v2 新增：花牌與補花、槓（明槓 / 暗槓 / 加槓）、槓上開花、更完整的台數、每台價值 30。
仍未實作：搶槓、連莊與圈風輪替（每局隨機莊家，圈風固定東）、詐胡、聽牌宣告。
為了簡化，暗槓會讓其他玩家在觀測中看見（真實牌桌上暗槓是蓋著的）。

牌編號：0-8 萬、9-17 筒、18-26 條、27-30 東南西北、31-33 中發白；牆裡的花牌編號 34-41。
副露：('chi', 起始牌) / ('pon', 牌) / ('mk', 牌) 明槓 / ('ck', 牌) 暗槓
動作（call）：0 過 / 1 碰 / 2,3,4 吃(CHI_PATTERNS) / 5 槓
"""
import random
import numpy as np

NUM_TILES = 34
OBS_DIM = 347          # 34 手牌 + 4*34 牌河 + 4*34 副露 + 2 + 34 被問的牌 + 1 自己槓牌旗標 + 4 花牌數
BASE, TAI = 30, 30     # 底 30、每台 30
CHI_PATTERNS = ((-2, -1), (-1, 1), (1, 2))
FLOWER_NAMES = ["春", "夏", "秋", "冬", "梅", "蘭", "竹", "菊"]

_NAMES = ([f"{i}萬" for i in range(1, 10)] + [f"{i}筒" for i in range(1, 10)] +
          [f"{i}條" for i in range(1, 10)] + ["東", "南", "西", "北", "中", "發", "白"])


def tile_name(t):
    return _NAMES[t]


def suit_of(t):
    return t // 9 if t < 27 else 3


# ---------------------------------------------------------------- 胡牌判斷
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


def is_win(counts, n_melds):
    """暗牌（含剛摸/剛胡的那張）+ n_melds 組副露（吃碰槓都算一組）能否湊成 5 組 + 一對"""
    need = 5 - n_melds
    c = list(counts)
    for p in range(34):
        if c[p] >= 2:
            c[p] -= 2
            ok = _sets(c, 0, need)
            c[p] += 2
            if ok:
                return True
    return False


def _pungpung(hand):
    for p in range(34):
        if hand[p] >= 2 and all((hand[t] - (2 if t == p else 0)) % 3 == 0 for t in range(34)):
            return True
    return False


# ---------------------------------------------------------------- 台數
def count_tai(hand, melds, zimo, seat, dealer, flowers=(), bloom=False):
    total = list(hand)
    for kind, t in melds:
        if kind == "pon":
            total[t] += 3
        elif kind in ("mk", "ck"):
            total[t] += 4
        else:
            total[t] += 1; total[t + 1] += 1; total[t + 2] += 1
    menzen = all(k == "ck" for k, _ in melds)
    tai = 0
    if menzen:
        tai += 1                                   # 門清
    if zimo:
        tai += 1                                   # 自摸
    if menzen and zimo:
        tai += 1                                   # 不求人
    if seat == dealer:
        tai += 1                                   # 莊家
    if bloom:
        tai += 1                                   # 槓上開花
    d3 = [d for d in (31, 32, 33) if total[d] >= 3]
    tai += len(d3)                                 # 每組三元牌刻子
    if len(d3) == 3:
        tai += 8                                   # 大三元
    elif len(d3) == 2:
        third = [d for d in (31, 32, 33) if d not in d3][0]
        if total[third] == 2:
            tai += 4                               # 小三元
    if total[27 + (seat - dealer) % 4] >= 3:
        tai += 1                                   # 門風
    if total[27] >= 3:
        tai += 1                                   # 圈風（固定東）
    w3 = [w for w in range(27, 31) if total[w] >= 3]
    if len(w3) == 4:
        tai += 16                                  # 大四喜
    elif len(w3) == 3:
        fourth = [w for w in range(27, 31) if w not in w3][0]
        if total[fourth] == 2:
            tai += 8                               # 小四喜
    suits = {suit_of(t) for t in range(34) if total[t]}
    num_suits = suits - {3}
    if not num_suits:
        tai += 16                                  # 字一色
    elif len(num_suits) == 1:
        tai += 8 if 3 not in suits else 4          # 清一色 / 混一色
    if all(k in ("pon", "mk", "ck") for k, _ in melds) and _pungpung(hand):
        tai += 4                                   # 碰碰胡
    if len(melds) == 5 and not zimo and all(k != "ck" for k, _ in melds):
        tai += 2                                   # 全求人
    r = (seat - dealer) % 4
    tai += sum(1 for f in flowers if f % 4 == r)   # 正花（花牌對上自己的座位）
    fs = set(flowers)
    if {0, 1, 2, 3} <= fs:
        tai += 2                                   # 春夏秋冬
    if {4, 5, 6, 7} <= fs:
        tai += 2                                   # 梅蘭竹菊
    return tai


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
    """

    def __init__(self, agents, seed=None):
        self.agents = agents
        self.rng = random.Random(seed)

    def obs(self, seat, offered=None, self_kong=False):
        v = np.zeros(OBS_DIM, np.float32)
        v[:34] = np.array(self.hand[seat]) / 4
        for r in range(4):                      # r=0 自己, 1 下家, 2 對家, 3 上家
            k = (seat + r) % 4
            v[34 + 34 * r: 68 + 34 * r] = np.array(self.disc[k]) / 4
            v[170 + 34 * r: 204 + 34 * r] = np.array(self.mcnt[k]) / 4
            v[343 + r] = len(self.flowers[k]) / 8
        v[306] = len(self.wall) / 144
        v[307] = float(seat == self.dealer)
        if offered is not None:
            v[308 + offered] = 1.0
        v[342] = 1.0 if self_kong else 0.0
        return v

    def _result(self, winner, tai, zimo, loser):
        pay = [0] * 4
        if winner is not None:
            x = BASE + TAI * tai
            if zimo:
                for s in range(4):
                    pay[s] = -x
                pay[winner] = 3 * x
            else:
                pay[winner] = x
                pay[loser] = -x
        return {"payoff": pay, "winner": winner, "tai": tai, "zimo": zimo,
                "flowers": [len(f) for f in self.flowers]}

    def _win(self, w, zimo, loser, bloom=False):
        tai = count_tai(self.hand[w], self.melds[w], zimo, w, self.dealer, self.flowers[w], bloom)
        return self._result(w, tai, zimo, loser)

    def _draw(self, s, back=False):
        """摸一張牌（花牌自動補花，從牌尾補）。牆只剩 16 張時回傳 None（流局）。"""
        while True:
            if len(self.wall) <= 16:
                return None
            t = self.wall.pop(0) if back else self.wall.pop()
            if t >= 34:
                self.flowers[s].append(t - 34)
                back = True
                continue
            self.hand[s][t] += 1
            return t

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
        else:
            h[t] -= 1
            self.melds[s][self.melds[s].index(("pon", t))] = ("mk", t)
            self.mcnt[s][t] += 1

    def _calls(self, cur, d):
        """其他玩家對 cur 打出的 d 的吃碰槓。回傳 (座位, 是否為槓) 或 None。"""
        order = [(cur + k) % 4 for k in (1, 2, 3)]
        for s in order:
            h = self.hand[s]
            if h[d] >= 2:
                mask = np.array([1, 1, 0, 0, 0, int(h[d] >= 3)], bool)
                a = self.agents[s].call(self.obs(s, d), mask)
                if not mask[a]:
                    a = 0
                if a == 5:
                    h[d] -= 3
                    self.melds[s].append(("mk", d))
                    self.mcnt[s][d] += 4
                    self.disc[cur][d] -= 1
                    return s, True
                if a == 1:
                    h[d] -= 2
                    self.melds[s].append(("pon", d))
                    self.mcnt[s][d] += 3
                    self.disc[cur][d] -= 1
                    return s, False
        s = order[0]
        opts = chi_options(self.hand[s], d)
        if any(opts):
            mask = np.array([1, 0] + opts + [0], bool)
            a = self.agents[s].call(self.obs(s, d), mask)
            if a >= 2 and mask[a]:
                x, y = d + CHI_PATTERNS[a - 2][0], d + CHI_PATTERNS[a - 2][1]
                self.hand[s][x] -= 1
                self.hand[s][y] -= 1
                self.melds[s].append(("chi", min(d, x, y)))
                for t in (d, x, y):
                    self.mcnt[s][t] += 1
                self.disc[cur][d] -= 1
                return s, False
        return None

    def play(self):
        deck = [t for t in range(34) for _ in range(4)] + list(range(34, 42))
        self.rng.shuffle(deck)
        self.wall = deck
        self.dealer = self.rng.randrange(4)
        self.hand = [[0] * 34 for _ in range(4)]
        self.disc = [[0] * 34 for _ in range(4)]
        self.mcnt = [[0] * 34 for _ in range(4)]
        self.melds = [[] for _ in range(4)]
        self.flowers = [[] for _ in range(4)]
        for s in range(4):
            for _ in range(16):
                self._draw(s)
        return self._loop(self.dealer, True)

    def _loop(self, cur, need_draw):
        back = False
        while True:
            h = self.hand[cur]
            if need_draw:
                if self._draw(cur, back) is None:
                    return self._result(None, 0, False, None)
                if is_win(h, len(self.melds[cur])):
                    return self._win(cur, True, None, bloom=back)
            need_draw = True
            # 自己回合的暗槓 / 加槓
            while True:
                opts = self._self_kongs(cur)
                if not opts:
                    break
                t = opts[0]
                a = self.agents[cur].call(self.obs(cur, t, self_kong=True), np.array([1, 0, 0, 0, 0, 1], bool))
                if a != 5:
                    break
                self._self_kong(cur, t)
                if self._draw(cur, True) is None:
                    return self._result(None, 0, False, None)
                if is_win(h, len(self.melds[cur])):
                    return self._win(cur, True, None, bloom=True)
            back = False
            mask = np.array([c > 0 for c in h], bool)
            d = self.agents[cur].discard(self.obs(cur), mask)
            if not mask[d]:
                d = int(np.argmax(mask))
            h[d] -= 1
            self.disc[cur][d] += 1
            for k in (1, 2, 3):
                s = (cur + k) % 4
                self.hand[s][d] += 1
                if is_win(self.hand[s], len(self.melds[s])):
                    return self._win(s, False, cur)
                self.hand[s][d] -= 1
            claim = self._calls(cur, d)
            if claim is None:
                cur = (cur + 1) % 4
            else:
                cur = claim[0]
                if claim[1]:
                    back = True            # 明槓後從牌尾補一張再打
                else:
                    need_draw = False      # 吃碰後直接打牌
