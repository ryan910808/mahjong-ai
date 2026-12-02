"""賽後分析：讀 logs\\results*.csv 與 logs\\decisions*.jsonl，印出勝率、放槍率、吃碰槓次數，
並列出每次「我放槍」前最後幾個決策，方便檢討。
用法：python analyze_logs.py            （分析 logs 資料夾裡全部紀錄）
      python analyze_logs.py 裝置關鍵字  （只看檔名含這個字串的）
"""
import csv
import glob
import json
import os
import sys
from collections import Counter

key = sys.argv[1] if len(sys.argv) > 1 else ""
res_files = [f for f in sorted(glob.glob(os.path.join("logs", "results*.csv"))) if key in f]
dec_files = [f for f in sorted(glob.glob(os.path.join("logs", "decisions*.jsonl"))) if key in f]

tot = Counter()
rows = []
for f in res_files:
    with open(f, encoding="utf-8-sig", newline="") as fh:
        for r in csv.DictReader(fh):
            rows.append((f, r))
            tot[r["結果"]] += 1
            for k in ("打牌次數", "碰", "吃", "槓"):
                tot["sum_" + k] += int(r[k] or 0)
n = sum(tot[k] for k in ("我胡牌", "我放槍", "別人胡牌", "流局"))
print(f"紀錄檔：{len(res_files)} 個，共 {n} 把")
if n:
    for k in ("我胡牌", "我放槍", "別人胡牌", "流局"):
        print(f"  {k}：{tot[k]} 把（{100 * tot[k] / n:.0f}%）")
    print(f"  平均每把打 {tot['sum_打牌次數'] / n:.1f} 張；吃碰槓：碰 {tot['sum_碰']}、吃 {tot['sum_吃']}、槓 {tot['sum_槓']}")

from datetime import datetime


def dtime(d):
    """決策時間：新版有 date 欄位；舊版只有時間，日期用結果檔的日期補"""
    return d.get("date"), d["time"]


decs = {}
for f in dec_files:
    items = []
    with open(f, encoding="utf-8") as fh:
        for line in fh:
            try:
                items.append(json.loads(line))
            except ValueError:
                continue
    decs[f] = items
fold = sum(1 for ds in decs.values() for d in ds if "下車" in d.get("why", ""))
tot_dec = sum(len(ds) for ds in decs.values())
print(f"決策紀錄：{tot_dec} 筆；其中下車打安全牌 {fold} 次")
bad_wall = 0
for ds in decs.values():
    last = None
    for d in ds:
        w = d.get("wall")
        if w is not None and last is not None and (w > last + 1 and not w > 60) or (w is not None and last is not None and last - w > 12):
            bad_wall += 1
        last = w if w is not None else last
print(f"剩牌讀數疑似跳動：{bad_wall} 次；看不出被打出的牌（offered 空）：{sum(1 for ds in decs.values() for d in ds if d['kind'] == 'prompt' and d.get('offered') is None)} 次")

print("\n===== 我放槍的那幾把：最後 3 個決策 =====")
shown = 0
prev_by_file = {}
for f, r in rows:
    t = datetime.strptime(r["時間"], "%Y-%m-%d %H:%M:%S")
    tag = f.replace("results", "decisions").replace(".csv", ".jsonl")
    lo = prev_by_file.get(f)
    prev_by_file[f] = t
    if r["結果"] != "我放槍":
        continue
    ds = []
    for d in decs.get(tag, []):
        dd = d.get("date") or r["時間"][:10]
        try:
            dt = datetime.strptime(dd + " " + d["time"], "%Y-%m-%d %H:%M:%S")
        except ValueError:
            continue
        if (lo is None or dt > lo) and dt <= t:
            ds.append(d)
    print(f"\n[{os.path.basename(f)}] 第 {r['第幾把']} 把（{r['時間']}）")
    for d in ds[-3:]:
        print(f"  剩牌 {d.get('wall', '?')}：{d['kind']} → {d['action']}｜{d.get('why', '')}")
    shown += 1
if not shown:
    print("（沒有放槍紀錄）")
