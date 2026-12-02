"""規則式玩家（和實戰 bot.py 同一套牌理邏輯，但只吃引擎的 347 維 obs，所以能放進模擬器）。
用途：1) 訓練時當「模仿學習」的老師  2) 評估時當對手與基準  3) 驗證實戰邏輯真的比較強。

邏輯（與 bot.py 一致）：
  打牌：向聽數最小的牌 → 有效牌張數 − 權重×危險度 → 並列時往後多看一步 → 牌的價值 keep_value
        快流局（剩牌 16 張流局）且沒聽牌/聽牌張數少 → 下車打安全牌
  吃碰槓：向聽數變小才叫；快流局時叫了仍沒聽牌就不叫；自己回合的槓只在不會拆壞牌型時才槓
注意：obs 看不到「對手副露有幾組」，這裡用副露牌張數 // 3 估計（連槓兩次以上才會略有誤差）。
"""
import random

import numpy as np

import mjlogic as L

CHI_PATTERNS = ((-2, -1), (-1, 1), (1, 2))
DRAW_AT = 16
FOLD_WITHIN = 8


# ---------------------------------------------------------------- 與 bot.py 相同的防守函式（以牌編號表示）
def draws_left(wall):
    return None if wall is None else max(0, wall - DRAW_AT)


def threat_level(opp_groups, wall):
    """opp_groups = {相對座位 1~3: 副露組數}"""
    dl = draws_left(wall)
    end = 0.0 if dl is None or dl > 12 else min(1.5, (12 - dl) / 12 * 1.5)
    per = {}
    for seat in (1, 2, 3):
        m = opp_groups.get(seat, 0)
        per[seat] = {0: 0.0, 1: 0.0, 2: 0.0, 3: 0.4, 4: 1.5}.get(m, 3.0) + end
    return sum(per.values()), per


def should_fold(smin, best_outs, wall, fold_within=FOLD_WITHIN):
    dl = draws_left(wall)
    if dl is None or dl > fold_within:
        return False
    return smin >= 1 or (smin == 0 and best_outs <= 3)


def danger(t, rem, ponds, opp_tiles, per):
    """ponds[r][t] = 相對座位 r 的牌河張數；opp_tiles[r] = 該家副露牌的牌種集合"""
    if rem[t] <= 0:
        return 0.0
    d = 0.0
    for seat, thr in per.items():
        if thr <= 0:
            continue
        if ponds[seat][t] > 0:
            continue
        if t >= 27:
            base = 0.45
        else:
            p = t % 9
            base = 0.45 if p in (0, 8) else 0.75 if p in (1, 7) else 1.0
        suits = {x // 9 for x in opp_tiles.get(seat, ()) if x < 27}
        if len(suits) == 1 and t < 27:
            base *= 1.5 if (t // 9) in suits else 0.7
        d += thr * base * min(1.0, 0.35 + rem[t] / 4.0)
    return d


def keep_value(t, counts, rem):
    if t >= 27:
        v = 2.0 if t >= 31 else 1.0
        if counts[t] < 2:
            v *= 0.0 if rem[t] <= 0 else 0.3 if rem[t] == 1 else 1.0
    else:
        p = t % 9
        v = 1.0 if p in (0, 8) else 1.6 if p in (1, 7) else 2.2
    if counts[t] >= 2:
        v += 3.0 * (counts[t] - 1)
    return v


def choose_discard(counts, n_melds, rem, ponds, opp_groups, opp_tiles, wall, free=None, rng=None, tiebreak=None, bonus=None, def_mult=1.0, fold_within=FOLD_WITHIN):
    """回傳 (牌編號, 說明)。free = 可以打的牌種集合（預設手上有的都可以）。並列到最後時用 rng 隨機挑（實戰則交給模型）。"""
    counts = list(counts)
    threat, per = threat_level(opp_groups, wall)
    smin, table = L.best_discards(counts, n_melds, rem)
    free = set(t for t in range(34) if counts[t] > 0) if free is None else set(free)
    cand = {t: u for t, (_, u) in table.items() if t in free}
    if not cand:
        opts = L.discard_options(counts, n_melds)
        smin = min(sh for t, sh in opts.items() if t in free)
        for t, sh in opts.items():
            if sh == smin and t in free:
                c2 = counts[:]
                c2[t] -= 1
                cand[t] = L.ukeire(c2, n_melds, rem)[1]
    if threat >= 3 and smin >= 2:
        opts = L.discard_options(counts, n_melds)
        for t, sh in opts.items():
            if sh == smin + 1 and t not in cand and t in free:
                c2 = counts[:]
                c2[t] -= 1
                cand[t] = L.ukeire(c2, n_melds, rem)[1]
    if should_fold(smin, max(cand.values()), wall, fold_within):
        opts_all = L.discard_options(counts, n_melds)
        pool = [t for t in opts_all if t in free]
        sc = {t: -10.0 * danger(t, rem, ponds, opp_tiles, per) - (opts_all[t] - smin) + 0.01 * cand.get(t, 0) for t in pool}
        return max(sc, key=sc.get), "下車"
    w = 1.5 * def_mult * threat * (0.5 if smin <= 1 else 1.0)
    score = {t: u - w * danger(t, rem, ponds, opp_tiles, per) + (bonus.get(t, 0.0) if bonus else 0.0) for t, u in cand.items()}
    best = max(score.values())
    allowed = [t for t, sc in score.items() if sc >= best - 1e-6]
    if len(allowed) > 1:
        la = {}
        for t in allowed:
            c2 = counts[:]
            c2[t] -= 1
            la[t] = L.lookahead(c2, n_melds, rem)
        top = max(la.values())
        if top > 0 and sum(1 for v in la.values() if v >= top) < len(allowed):
            allowed = [t for t in allowed if la[t] >= top]
    if len(allowed) > 1:
        kv = {t: keep_value(t, counts, rem) for t in allowed}
        lowest = min(kv.values())
        allowed = [t for t in allowed if kv[t] <= lowest + 1e-9]
    if len(allowed) > 1 and tiebreak is not None:            # 實戰：由模型在並列的牌裡挑
        mask = np.zeros(34, bool)
        mask[allowed] = True
        return int(tiebreak(mask)), "模型"
    if len(allowed) > 1 and rng is not None:
        return rng.choice(sorted(allowed)), "並列"
    return sorted(allowed)[0], "牌理"


def own_turn_kong(counts, m, t):
    """自己回合的暗槓 / 加槓：拿走之後向聽不比現在最好的打法差才槓"""
    before = min(L.discard_options(list(counts), m).values())
    c = list(counts)
    if c[t] == 4:
        c[t] -= 4
        return L.shanten(c, m + 1) <= before
    c[t] -= 1
    return L.shanten(c, m) <= before


# ---------------------------------------------------------------- 把引擎 obs 解回牌理需要的資料
class RuleAgent:
    def __init__(self, record=False, rng=None, defense=True, net_tiebreak=None, flush_w=0.0, pair_w=0.0, valued_pon=False, chi_max_s=9, def_mult=1.0, fold_within=FOLD_WITHIN, pon_equal=False):
        """net_tiebreak(obs, mask34) -> 牌編號：並列時改由它挑（模擬實戰「模型只負責並列」）；None 則隨機挑"""
        self.net_tiebreak = net_tiebreak
        self.flush_w, self.pair_w, self.valued_pon, self.chi_max_s = flush_w, pair_w, valued_pon, chi_max_s
        self.def_mult, self.fold_within, self.pon_equal = def_mult, fold_within, pon_equal
        self.ctx = None                      # (game, seat)：模擬器裡由 engine 呼叫 bind；實戰由 bot 讀畫面設定
        self.record = record
        self.rng = rng or random.Random()
        self.defense = defense
        self.traj = []

    def bind(self, game, seat):
        self.ctx = (game, seat)

    def valued(self):
        """有台的風牌：圈風、門風（需要 ctx）。三元牌永遠有台"""
        v = {31, 32, 33}
        if self.ctx:
            g, seat = self.ctx
            v |= {27 + g.round_wind, 27 + (seat - g.dealer) % 4}
        return v

    def _bonus(self, counts, mc0, free):
        """台數意識：對每個候選打法，估算打完之後的『台數潛力』（換成有效牌張數的加權）"""
        out = {}
        val = self.valued()
        for t in free:
            if counts[t] <= 0:
                continue
            c2 = list(counts)
            c2[t] -= 1
            tot = [c2[i] + mc0[i] for i in range(34)]
            b = 0.0
            if self.flush_w:
                suits = [sum(tot[9 * k:9 * k + 9]) for k in range(3)]
                h = sum(tot[27:])
                n = sum(suits) + h
                best = max(suits)
                other = n - best - h
                pot = (8.0 if h == 0 else 4.0) * max(0.0, 1 - other / 4.0) ** 2
                b += self.flush_w * pot
            if self.pair_w:
                for i in val:
                    if c2[i] >= 2:
                        b += self.pair_w * (1.0 if c2[i] == 2 else 1.5)
            out[t] = b
        return out

    def _parse(self, obs):
        o = np.asarray(obs, np.float32)
        counts = [int(round(x * 4)) for x in o[:34]]
        ponds = [[int(round(x * 4)) for x in o[34 + 34 * r: 68 + 34 * r]] for r in range(4)]
        mc = [[int(round(x * 4)) for x in o[170 + 34 * r: 204 + 34 * r]] for r in range(4)]
        wall = int(round(float(o[306]) * 144))
        total = sum(counts)
        m = (17 - total) // 3                                   # 手牌 16-3m（等待）或 17-3m（輪到我）
        seen = [counts[t] + sum(ponds[r][t] + mc[r][t] for r in range(4)) for t in range(34)]
        rem = [max(0, 4 - s) for s in seen]
        opp_groups = {r: sum(mc[r]) // 3 for r in (1, 2, 3)}
        opp_tiles = {r: {t for t in range(34) if mc[r][t] > 0} for r in (1, 2, 3)}
        if not self.defense:
            opp_groups = {1: 0, 2: 0, 3: 0}
            wall = None if wall is None else wall
        return counts, m, rem, ponds, opp_groups, opp_tiles, wall

    def discard(self, obs, mask):
        counts, m, rem, ponds, groups, tiles, wall = self._parse(obs)
        free = [t for t in range(34) if mask[t]]
        w = wall if self.defense else None
        bonus = self._bonus(counts, [int(round(x * 4)) for x in np.asarray(obs)[170:204]], free) if (self.flush_w or self.pair_w) else None
        t, _ = choose_discard(counts, m, rem, ponds, groups, tiles, w, free=free, rng=self.rng, bonus=bonus, def_mult=self.def_mult, fold_within=self.fold_within,
                              tiebreak=(lambda mk: self.net_tiebreak(obs, mk)) if self.net_tiebreak else None)
        if self.record:
            self.traj.append((np.array(obs, copy=True), np.array(mask, copy=True), "discard", t))
        return t

    def call(self, obs, mask):
        counts, m, rem, ponds, groups, tiles, wall = self._parse(obs)
        o = np.asarray(obs)
        t = int(np.argmax(o[308:342]))
        a = 0
        if o[342] > 0.5:                                         # 自己回合的槓
            a = 5 if (mask[5] and own_turn_kong(counts, m, t)) else 0
        else:
            s_before = L.shanten(counts, m)
            if mask[5] and counts[t] >= 3:
                a = 5
            elif counts[t] >= 3 and t >= 27:                      # 手上已有三張字牌、別家打第四張（遊戲只給碰、不給槓＝上家打的）：不需要碰
                a = 0
            else:
                best = None                                      # (向聽, -有效牌, 動作)
                if mask[1] and counts[t] >= 2:
                    c = counts[:]
                    c[t] -= 2
                    sa = min(L.discard_options(c, m + 1).values())
                    if sa < s_before or (sa == s_before and (t >= 31 or (self.valued_pon and t in self.valued()) or self.pon_equal)):
                        best = (sa, 0, 1)
                for i in range(3):
                    if mask[2 + i]:
                        x, y = t + CHI_PATTERNS[i][0], t + CHI_PATTERNS[i][1]
                        c = counts[:]
                        c[x] -= 1
                        c[y] -= 1
                        sa = min(L.discard_options(c, m + 1).values())
                        if sa < s_before and s_before <= self.chi_max_s:
                            c2 = c[:]
                            # 吃完要打一張：看最佳打法的有效牌
                            _, tb = L.best_discards(c2, m + 1, rem)
                            outs = max(u for _, u in tb.values())
                            cand = (sa, -outs, 2 + i)
                            if best is None or cand < best:
                                best = cand
                if best is not None:
                    dl = draws_left(wall) if self.defense else None
                    if dl is not None and dl <= self.fold_within and best[0] > 0:
                        best = None
                if best is not None:
                    a = best[2]
        if self.record:
            self.traj.append((np.array(obs, copy=True), np.array(mask, copy=True), "call", a))
        return a
