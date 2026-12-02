"""訓練流程 v3（3:1 計分、觀測與實戰一致、向實戰用的規則邏輯學習）

  階段 1  模仿學習：老師是 rule_agent.RuleAgent（和實戰 bot.py 同一套牌理與防守），不再是舊的簡單規則
  階段 2  強化學習 (REINFORCE)：一半是「四家都是 AI 自我對弈」，一半是「1 個 AI 對 3 個風格不同的陪練」；
          每次更新都再混入一小批老師的示範（--bc-weight），避免 AI 為了短期得分忘掉牌理
  計分：底 300、每台 100（engine.py 已改成 3:1）；觀測不含莊家旗標與花牌數（實戰目前讀不到）
  評估：固定牌局種子 + 輪流坐 4 個位置（配對比較）。主要指標是「1 個 AI 對 3 個規則式玩家」的平均得分，
        因為這才是實戰要面對的強度；另外也看對 3 個舊式陪練的成績。分數創新高就存 best.pt

用法：
  python train.py                       # 從頭：收集示範 → 模仿學習 → 強化學習
  python train.py --init old.pt         # 從舊模型接著練（觀測格式沒變，可以直接載入；仍建議先模仿再練）
  python train.py --procs 4             # 收集示範用 4 個 CPU
注意：舊的 best.pt 是用 30/30 計分、含莊家旗標訓練的，請先備份；新的會寫到 best_v3.pt，不會蓋掉舊的。
"""
import argparse
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

import sim
from engine import Game
from policy import Net, PolicyAgent, masked
from rule_agent import RuleAgent

RET_SCALE = 300.0           # 回報 = 得分 / 300（一台之內的差距約 0.3；之後還會做標準化）


def to_t(arr, dtype, dev):
    return torch.as_tensor(np.array(arr), dtype=dtype, device=dev)


# ------------------------------------------------------------ 階段 1：模仿學習
def bc_train(net, opt, data, epochs, dev, bs=512):
    for ep in range(epochs):
        tot, n = 0.0, 0
        for kind, head in (("discard", 0), ("call", 1)):
            rows = data[kind]
            random.shuffle(rows)
            for i in range(0, len(rows), bs):
                b = rows[i:i + bs]
                x = to_t([r[0] for r in b], torch.float32, dev)
                m = to_t([r[1] for r in b], torch.bool, dev)
                y = to_t([r[2] for r in b], torch.long, dev)
                loss = F.cross_entropy(masked(net(x)[head], m), y)
                opt.zero_grad()
                loss.backward()
                opt.step()
                tot += loss.item()
                n += 1
        print(f"[BC] epoch {ep + 1}/{epochs} 平均 loss={tot / max(1, n):.4f}", flush=True)


@torch.no_grad()
def bc_accuracy(net, data, dev, limit=4000):
    out = []
    for kind, head in (("discard", 0), ("call", 1)):
        rows = data[kind][:limit]
        if not rows:
            continue
        x = to_t([r[0] for r in rows], torch.float32, dev)
        m = to_t([r[1] for r in rows], torch.bool, dev)
        y = to_t([r[2] for r in rows], torch.long, dev)
        acc = (masked(net(x)[head], m).argmax(-1) == y).float().mean().item()
        out.append(f"{kind} 與老師一致 {acc:.1%}")
    return "，".join(out)


# ------------------------------------------------------------ 階段 2：強化學習
def selfplay_batch(net, n_games, dev, vs_heur_frac=0.5):
    samples, wins = [], 0
    rng = random.Random()
    for _ in range(n_games):
        if rng.random() < vs_heur_frac:
            seat = rng.randrange(4)
            learner = PolicyAgent(net, sample=True, record=True, device=dev)
            ags = [sim.make_heur(rng) for _ in range(4)]
            ags[seat] = learner
            learners = [(seat, learner)]
        else:
            ags = [PolicyAgent(net, sample=True, record=True, device=dev) for _ in range(4)]
            learners = list(enumerate(ags))
        res = Game(ags).play()
        wins += res["winner"] is not None
        for seat, a in learners:
            ret = res["payoff"][seat] / RET_SCALE
            for obs, mask, kind, act in a.traj:
                samples.append((obs, mask, kind, act, ret))
    return samples, wins / n_games


def pg_update(net, opt, samples, bc_data, bc_weight, dev, ent_coef=0.01, bc_rows=1024):
    rets = np.array([s[4] for s in samples], np.float32)
    adv_all = (rets - rets.mean()) / (rets.std() + 1e-6)
    opt.zero_grad()
    loss_total = 0.0
    for kind, head in (("discard", 0), ("call", 1)):
        idx = [i for i, s in enumerate(samples) if s[2] == kind]
        if idx:
            x = to_t([samples[i][0] for i in idx], torch.float32, dev)
            m = to_t([samples[i][1] for i in idx], torch.bool, dev)
            a = to_t([samples[i][3] for i in idx], torch.long, dev)
            adv = to_t(adv_all[idx], torch.float32, dev)
            logp = F.log_softmax(masked(net(x)[head], m), -1)
            lp = logp.gather(1, a[:, None]).squeeze(1)
            ent = -(logp.exp() * logp).sum(-1)
            loss = -(lp * adv).mean() - ent_coef * ent.mean()
            loss = loss * (len(idx) / len(samples))
            loss.backward()
            loss_total += loss.item()
        if bc_weight > 0 and bc_data[kind]:                       # 錨定：同時學老師的示範，防止忘掉牌理
            rows = random.sample(bc_data[kind], min(bc_rows, len(bc_data[kind])))
            x = to_t([r[0] for r in rows], torch.float32, dev)
            m = to_t([r[1] for r in rows], torch.bool, dev)
            y = to_t([r[2] for r in rows], torch.long, dev)
            l2 = bc_weight * F.cross_entropy(masked(net(x)[head], m), y) * 0.5
            l2.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
    opt.step()
    return loss_total


# ------------------------------------------------------------ 評估
@torch.no_grad()
def evaluate(net, n_games, dev, opp, seed=1000):
    fn = lambda: PolicyAgent(net, sample=False, device=dev)
    return sim.paired_eval(fn, n_games, opp=opp, seed=seed)


def fmt(name, r):
    pay, se, wr = r
    return f"{name}：平均得分 {pay:+.1f}（±{se:.1f}）胡牌率 {wr:.3f}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--init", default=None)
    p.add_argument("--out", default="best_v3.pt")
    p.add_argument("--bc-games", type=int, default=3000, help="收集示範資料的局數（四家都是規則式玩家）")
    p.add_argument("--bc-cache", default="bc_data.npz")
    p.add_argument("--bc-epochs", type=int, default=10)
    p.add_argument("--bc-weight", type=float, default=0.3, help="強化學習時混入老師示範的權重，0 = 不混")
    p.add_argument("--procs", type=int, default=2)
    p.add_argument("--iters", type=int, default=400)
    p.add_argument("--games-per-iter", type=int, default=64)
    p.add_argument("--eval-every", type=int, default=25)
    p.add_argument("--eval-rule-games", type=int, default=200, help="對 3 個規則式玩家的評估場數（較慢，約 0.5 秒/場）")
    p.add_argument("--eval-heur-games", type=int, default=300)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--device", default="auto")
    args = p.parse_args()

    torch.set_num_threads(max(1, args.procs))
    dev = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    net = Net().to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    if args.init:
        net.load_state_dict(torch.load(args.init, map_location=dev))
        print("已載入", args.init)

    t0 = time.time()
    data = sim.collect_bc(args.bc_games, procs=args.procs, cache=args.bc_cache)
    print(f"示範資料：打牌 {len(data['discard'])} 筆、吃碰槓 {len(data['call'])} 筆（{time.time() - t0:.0f} 秒）", flush=True)
    bc_opt = torch.optim.Adam(net.parameters(), lr=3e-4)
    bc_train(net, bc_opt, data, args.bc_epochs, dev)
    print("模仿結果：", bc_accuracy(net, data, dev), flush=True)

    r_rule = evaluate(net, args.eval_rule_games, dev, "rule")
    r_heur = evaluate(net, args.eval_heur_games, dev, "heur")
    print("[起點]", fmt("對 3 個規則式玩家", r_rule), "｜", fmt("對 3 個舊陪練", r_heur), flush=True)
    best = r_rule[0]
    torch.save(net.state_dict(), args.out)

    for it in range(1, args.iters + 1):
        samples, win_rate = selfplay_batch(net, args.games_per_iter, dev)
        loss = pg_update(net, opt, samples, data, args.bc_weight, dev)
        if it % 5 == 0:
            print(f"iter {it} loss={loss:+.4f} samples={len(samples)} someone-won={win_rate:.2f}", flush=True)
        if it % args.eval_every == 0:
            r_rule = evaluate(net, args.eval_rule_games, dev, "rule")
            r_heur = evaluate(net, args.eval_heur_games, dev, "heur")
            print(f"[eval] iter {it}", fmt("對規則式", r_rule), "｜", fmt("對舊陪練", r_heur), flush=True)
            torch.save(net.state_dict(), "last_v3.pt")
            if r_rule[0] > best:
                best = r_rule[0]
                torch.save(net.state_dict(), args.out)
                print(f"  -> 新的 {args.out}", flush=True)


if __name__ == "__main__":
    main()
