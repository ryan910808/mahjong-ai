"""用『沒訓練過的新牌局種子』驗證一組權重：學習者(greedy)對 3 個規則玩家，與規則玩家對 3 個規則玩家比較。
訓練時挑出來的「最佳」權重有運氣成分，最後一定要用這個再驗證一次。
用法：python eval_weights.py weights_v4.json [場數，預設 1200] [CPU 數]"""
import sys
from multiprocessing import Pool
import train_selfplay as T
from learner import load_weights

if __name__ == "__main__":
    path = sys.argv[1]
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 1200
    procs = int(sys.argv[3]) if len(sys.argv) > 3 else 2
    wd, wc = load_weights(path)
    with Pool(procs) as p:
        d, se, wr = T.evaluate(p, wd, wc, n, 50000, f"eval_base_fresh_{n}.npy")
    print(f"{path}：{n} 場（新種子）  學習者 − 規則玩家 = {d:+.1f}（±{se:.1f}）  學習者胡牌率 {wr:.3f}")
    print("差距超過 2 倍誤差才算真的比較強。" if abs(d) < 2 * se else ("結論：比規則玩家強。" if d > 0 else "結論：比規則玩家弱。"))
