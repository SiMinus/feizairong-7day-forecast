"""
肥仔荣(大宁店) 优化实验 14: 特征组合重做
========================================
起因: 同事给了一份调研(肥仔荣大宁店_2025至2026年_25特征LightGBM直接预测七天总量_20261210.html), 列了 25 个特征,
      他那套设置在 52 周回测里是 34.04% / 21.24%。这里把他的特征搬进我们的框架, 重新做特征组合:
  A. 按他的设置原样复现(只用他的特征、绝对误差、他的参数、每周重训) —— 核对我有没有把他的特征做对
  B. 只用他的特征, 其余用我们的设置(学倍数、Tweedie)
  C. 我们现在的 49 个 + 他那里我们没有的全部
  D. 他那里我们没有的特征, 分组单独加, 看哪一组有用
  E. 以前被淘汰的老特征组重测(那会儿公式是错的, 泄露的那组特征把别的都盖住了, 淘汰得不算数)
  F. 顺着他的思路往下补的: 最近 8 周每周的量、未来 7 天同星期下单比例、规模
  G. 同一商品既用瓶又用罐的拆成两条序列(同事那边就是按 商品x单位 算的)
  H. 上海天气: 只用截止日之前的 / 用未来 7 天的实际天气(现实中只有预报, 这个只当上限)
  I. 全部特征一起上
口径:
  第一轮(粗筛) A~I: 最近 52 周, 每 4 周重训一次, 3 个随机种子(42/1/2)平均 —— 和实验 13 一样
  第二轮(正式): 挑几个组合每周重训, 换 3 组种子各跑一遍, 看均值和波动
每次开跑前先核对: 现在的 49 个特征在粗筛口径下必须算出实验 13 的已知答案, 对不上就停。
每个结果按「面板 + 组合 + 口径 + 种子」单独存档(data/opt14/results_*.csv), 第二轮的预测另存 parquet。
  (2026-12-11 第一版把单店和三家店的结果存成了同一个文件名, 互相覆盖。那一版只剩每个进程算完时写进日志的行可信,
   已认领回 results_0.csv; 被覆盖过的 parquet 挪到 data/opt14/作废_第一版/)
误差 = 逐个商品 WAPE / 全店 WAPE。
用法: python 14_features25.py test                       「打乱截止日之后的数据」检查所有特征(含新加的)没有用到未来
      python 14_features25.py run --phase screen,final --models 单店,单店拆单位 [--shard 0/2] --threads 4
      python 14_features25.py report
输出: data/opt14/
"""
import argparse
import os
import re
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
import feats_ext as fx  # noqa: E402

STORE = "肥仔荣(大宁店)"
CHAIN = ["肥仔荣(月亮湾店)", "肥仔荣(五角场店)"]
D = common.DATA
OUT = D / "opt14"
OUT.mkdir(exist_ok=True)
NW = 52
SEEDS = [42, 1, 2]
SETS = ([42, 1, 2], [3, 4, 5], [6, 7, 8])
G = common.GROUPS
FULL = [f for g in ("lag", "week", "cal", "trend", "store", "ewm", "croston") for f in G[g]]      # 现在的 49 个
ALLFEATS = list(dict.fromkeys(FULL + fx.NEW25_ALL + fx.IMPROV_ALL + sum((G[g] for g in (
    "order", "wk7", "itemstat", "itemid", "xitem", "sib", "storeid", "hazard")), [])))
P_TWD = dict(objective="tweedie", tweedie_variance_power=1.2)
BASEP = dict(n_estimators=300, learning_rate=0.05, num_leaves=15, min_data_in_leaf=60, feature_fraction=0.8,
             bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0)
P_HIS = dict(objective="regression_l1", n_estimators=160, learning_rate=0.06, num_leaves=20, min_data_in_leaf=45,
             feature_fraction=1.0, bagging_fraction=1.0, bagging_freq=0, lambda_l2=0.0)            # 同事报告里写的参数
KNOWN = {"单店": (0.336094, 0.233461), "三家店": (0.308795, 0.208363)}          # 已知答案: 粗筛口径下现在的 49 个特征(实验 13)
KNOWN_S1 = {"单店": (0.322, 0.221), "三家店": (0.298, 0.190)}                    # 已知答案: 每周重训、种子 42/1/2(实验 11)
COLS = ["key", "组合", "面板", "口径", "种子", "特征数", "用时秒"] + [f"{a}_{b}" for a in ("全部", "前半", "后半") for b in ("商品", "全店", "规则商品", "规则全店")]
_PR = {}


def U(*lists):
    return list(dict.fromkeys(f for x in lists for f in x))


def J(name, model, feats, params=None, ratio=True, s4=True, seeds=None):
    return dict(name=name, model=model, feats=feats, params=params or {}, ratio=ratio,
                refit_every=4 if s4 else 1, train_step=2 if s4 else 1, seeds=list(seeds or SEEDS))


def KEY(j):
    return f"{j['model']}|{j['name']}|{'S4' if j['refit_every'] > 1 else 'S1'}|{'-'.join(map(str, j['seeds']))}"


def screen_jobs():
    js = []
    for m in ("单店", "三家店"):
        js.append(J("00基准_现在的49个", m, FULL))
        for k, sd in enumerate(SETS[1:], 1):
            js.append(J(f"00噪声_现在的49个_换一组种子{k}", m, FULL, seeds=sd))
        js.append(J("B_只用同事的特征", m, fx.C25))
        js.append(J("C_现在的49个+同事新增的全部", m, U(FULL, fx.NEW25_ALL)))
        for g, fs in fx.NEW25.items():
            js.append(J(f"D_现在的49个+{g}", m, U(FULL, fs)))
        for g in ("order", "wk7", "itemid", "itemstat", "xitem", "sib", "storeid", "hazard"):
            js.append(J(f"E_现在的49个+老的{g}", m, U(FULL, G[g])))
        for g, fs in fx.IMPROV.items():
            pre, post = g.split("_", 1)
            js.append(J(f"{pre}_现在的49个+{post}", m, U(FULL, fs)))
        js.append(J("I_全部特征一起上", m, ALLFEATS))
    for m in ("单店拆单位", "三家店拆单位"):
        js.append(J("G_按单位拆开_现在的49个", m, FULL))
    return js


def final_jobs():
    js = []
    for m in ("单店", "三家店"):
        for sd in SETS:
            js.append(J("S1基准_现在的49个", m, FULL, s4=False, seeds=sd))
            js.append(J("S1只用同事的22个+他的设置", m, fx.C25, P_HIS, ratio=False, s4=False, seeds=sd))
            js.append(J("S1只用同事的22个+我们的设置", m, fx.C25, s4=False, seeds=sd))
            js.append(J("S1现在的49个+同事新增全部", m, U(FULL, fx.NEW25_ALL), s4=False, seeds=sd))
            js.append(J("S1现在的49个+同事周块+日历", m, U(FULL, fx.NEW25["同事_周块"], fx.NEW25["同事_日历"]), s4=False, seeds=sd))
    for m in ("单店拆单位", "三家店拆单位"):
        for sd in SETS:
            js.append(J("S1按单位拆开_现在的49个", m, FULL, s4=False, seeds=sd))
    return js


P_VAR = {                                             # 参数重测: 现在这套参数是公式写错那会儿选的, 不算数; 只写和现在不同的地方
    "他的参数_绝对误差": (P_HIS, False), "他的参数_学倍数": (P_HIS, True),
    "160棵树": (dict(n_estimators=160), True), "500棵树": (dict(n_estimators=500), True),
    "7个叶子": (dict(num_leaves=7), True), "31个叶子": (dict(num_leaves=31), True),
    "叶子至少120条": (dict(min_data_in_leaf=120), True), "叶子至少30条": (dict(min_data_in_leaf=30), True),
    "不随机抽样": (dict(feature_fraction=1.0, bagging_fraction=1.0, bagging_freq=0), True),
    "正则加倍": (dict(lambda_l2=10.0), True),
}


def param_jobs(s4=True, seeds=None):
    return [J("P_参数_" + k, m, FULL, p, ratio=r, s4=s4, seeds=seeds) for m in ("单店", "三家店") for k, (p, r) in P_VAR.items()]


def all_jobs():
    return screen_jobs() + final_jobs() + param_jobs()


def get_pr(model):
    """造好全部特征(含新加的)的面板。单店 / 三家店 / 另外两种按单位拆开商品"""
    if model in _PR:
        return _PR[model]
    Lu = fx.load_unit_long()
    src = fx.split_unit(Lu) if "拆单位" in model else Lu
    stores = [STORE] + CHAIN if "三家店" in model else [STORE]
    P = common.wide(src, stores)
    pr = common.prep(P)
    pr["F"].update(fx.extra_feats(pr, fx.unit_matrix(src, P), fx.load_wx(pr["idx"])))
    _PR[model] = pr
    return pr


def target_of(model):
    return STORE if "三家店" in model else None


def sc(R, yfull=None):
    """误差: 全部 / 前一半周 / 后一半周 的 (逐个商品, 全店, 同口径最好的简单规则 x2)"""
    if R["item"].astype(str).str.contains(r"\|").any():          # 按单位拆开的: 先并回商品再算
        cols = [c for c in ("y", "ml", "m4", "m8", "swm4", "swm8", "s7", "med4", "hz") if c in R]
        R = (R.assign(it=R["item"].str.split("|").str[0]).groupby(["t", "it"], as_index=False)[cols].sum()
             .rename(columns={"it": "col"}))
        if yfull is not None:                                    # 某个单位还没满 28 天时, 那部分实际出库没被算进来 -> 换成整个商品的
            R["y"] = yfull(R)
    k = {t: i for i, t in enumerate(sorted(R["t"].unique()))}
    kk = R["t"].map(k).values
    h = len(k) // 2
    out = {}
    for lab, m in (("全部", np.ones(len(k), bool)), ("前半", np.arange(len(k)) < h), ("后半", np.arange(len(k)) >= h)):
        s = common.score(R[m[kk]])
        rule = s.drop("ml")
        out[lab] = (s.loc["ml", "逐个商品"], s.loc["ml", "全店"], rule["逐个商品"].min(), rule["全店"].min())
    return out


def row_of(j, s, secs=0):
    return dict(key=KEY(j), 组合=j["name"], 面板=j["model"], 口径="每4周" if j["refit_every"] > 1 else "每周",
                种子="-".join(map(str, j["seeds"])), 特征数=len(j["feats"]), 用时秒=int(secs),
                **{f"{lab}_{k}": s[lab][i] for lab in s for i, k in enumerate(("商品", "全店", "规则商品", "规则全店"))})


def reg_all():
    fs = sorted(OUT.glob("results_*.csv"))
    if not fs:
        return pd.DataFrame(columns=["key"])
    return pd.concat([pd.read_csv(f, encoding="utf-8-sig", on_bad_lines="skip") for f in fs], ignore_index=True)


def fmt(s):
    return "   ".join(f"{lab} {s[lab][0]:.1%} / {s[lab][1]:.1%}" for lab in ("全部", "前半", "后半")) + f"   (规则 {s['全部'][2]:.1%} / {s['全部'][3]:.1%})"


def check(tag, got, exp, tol=0.002):
    ok = abs(got[0] - exp[0]) <= tol and abs(got[1] - exp[1]) <= tol
    print(("核对通过: " if ok else "!! 对不上, 停止: ") + f"{tag} 算出 {got[0]:.1%} / {got[1]:.1%}, 已知答案 {exp[0]:.1%} / {exp[1]:.1%}", flush=True)
    if not ok:
        sys.exit(1)


def guard(model, threads):
    """开跑前先拿已知答案核对一遍整个流程"""
    R = common.evalp(get_pr(model), FULL, {**BASEP, **P_TWD}, n_weeks=NW, refit_every=4, train_step=2, ratio=True,
                    seeds=SEEDS, threads=threads, target=target_of(model))
    check(f"{model} 粗筛口径的基准", sc(R)["全部"][:2], KNOWN[model])


def run_job(j, threads):
    if KEY(j) in set(reg_all()["key"]):
        return
    t0 = time.time()
    R = common.evalp(get_pr(j["model"]), j["feats"], {**BASEP, **j["params"]}, n_weeks=NW, refit_every=j["refit_every"],
                    train_step=j["train_step"], ratio=j["ratio"], seeds=j["seeds"], threads=threads, target=target_of(j["model"]))
    s = sc(R)
    if j["refit_every"] == 1:
        R.attrs = {}
        R.to_parquet(OUT / (KEY(j).replace("|", "__") + ".parquet"), index=False)
    line = (f"{j['name']:<26} {j['model']:<8} {'每4周' if j['refit_every'] > 1 else '每周'} 种子{KEY(j).split('|')[-1]:>9}   "
            + fmt(s) + f"   ({time.time() - t0:.0f}s)")
    print(line, flush=True)
    with open(OUT / "log.txt", "a") as fh:
        fh.write(line + "\n")
    f = OUT / f"results_{os.getpid()}.csv"
    pd.DataFrame([row_of(j, s, time.time() - t0)])[COLS].to_csv(f, mode="a", header=not f.exists(), index=False, encoding="utf-8-sig")


def adopt_old():
    """认领第一版留下的可信结果: 日志里每个进程算完时写的那一行(带面板名); 外加 3 份没被覆盖过的 parquet"""
    f0 = OUT / "results_0.csv"
    if f0.exists():
        return
    jobs = screen_jobs() + final_jobs()
    rows = []
    pat = (r"^(.+?)\s{2,}(\S+)\s+(\d+) 个特征\s+全部 ([\d.]+)% / ([\d.]+)%\s+前半 ([\d.]+)% / ([\d.]+)%\s+"
           r"后半 ([\d.]+)% / ([\d.]+)%\s+\(规则 ([\d.]+)% / ([\d.]+)%\)")
    for line in (OUT / "log_第一版.txt").read_text().splitlines():
        m = re.match(pat, line)
        if not m:
            print("日志里有认不出的一行:", line[:50])
            continue
        name, model = m.group(1).strip(), m.group(2)
        v = [float(x) / 100 for x in m.groups()[3:]]
        s = {"全部": (v[0], v[1], v[6], v[7]), "前半": (v[2], v[3], np.nan, np.nan), "后半": (v[4], v[5], np.nan, np.nan)}
        if name == "A_同事设置原样(每周重训)":                      # 第一轮里那个按他设置复现的, 就是第二轮里的同一个组合
            j = next(x for x in final_jobs() if x["model"] == "单店" and x["name"] == "S1只用同事的22个+他的设置" and x["seeds"] == SEEDS)
        else:
            j = next((x for x in jobs if x["name"] == name and x["model"] == model), None)
            if j is None:
                print("日志里有对不上的组合:", name, model)
                continue
        rows.append(row_of(j, s))
    print(f"从第一版日志里认领回 {len(rows)} 条")
    keep = {OUT / "A_同事设置原样(每周重训).parquet": ("单店", "S1只用同事的22个+他的设置", (0.322, 0.218)),
            D / "opt11_weekly_single.parquet": ("单店", "S1基准_现在的49个", KNOWN_S1["单店"]),
            D / "opt11_weekly_chain.parquet": ("三家店", "S1基准_现在的49个", KNOWN_S1["三家店"])}
    for src, (model, name, exp) in keep.items():                 # 三份 parquet: 每周重训、种子 42/1/2、现在的 49 个特征或同事的 22 个
        j = next(x for x in final_jobs() if x["model"] == model and x["name"] == name and x["seeds"] == SEEDS)
        R = pd.read_parquet(src)
        s = sc(R)
        check(f"认领的 {src.name}", s["全部"][:2], exp, tol=0.002)
        R.to_parquet(OUT / (KEY(j).replace("|", "__") + ".parquet"), index=False)
        rows.append(row_of(j, s))
    pd.DataFrame(rows)[COLS].to_csv(f0, index=False, encoding="utf-8-sig")


def leak_test(model, frac=0.6):
    """把截止日之后的数据打乱(数量乘随机倍数、三成的「有/没有出库」互换、单位乱换), 截止日之前的任何特征都不能变"""
    pr = get_pr(model)
    P, T = pr["P"], len(pr["idx"])
    T0 = int(T * frac)
    rng = np.random.default_rng(0)
    v = P.values.copy()
    mult, flip, new = rng.uniform(0.2, 3.0, v.shape), rng.random(v.shape) < 0.3, rng.integers(1, 6, v.shape) * 24.0
    v2 = np.where(np.arange(T)[:, None] > T0, np.where(v > 0, np.where(flip, 0.0, v * mult), np.where(flip, new, 0.0)), v)
    P2 = pd.DataFrame(np.where(np.isnan(v), np.nan, v2), index=P.index, columns=P.columns)
    pr2 = common.prep(P2)
    src = fx.split_unit(fx.load_unit_long()) if "拆单位" in model else fx.load_unit_long()
    U2 = fx.unit_matrix(src, P2).copy()
    U2[T0 + 1:] = rng.integers(1, 3, U2[T0 + 1:].shape)
    pr2["F"].update(fx.extra_feats(pr2, U2, fx.load_wx(pr2["idx"])))
    # 只比「历史满 28 天」的格子: 一条序列第一次出库在截止日之后的, 截止日之前的 age 本来就是负数, 那些格子训练和评估都不会用到
    m = pr["valid"][:T0 + 1]
    bad = []
    for k in pr["F"]:
        x, y = pr["F"][k][:T0 + 1], pr2["F"][k][:T0 + 1]
        if not np.array_equal(np.where(m, x, 0.0), np.where(m, y, 0.0), equal_nan=True):
            bad.append(k)
    print(f"{model}: {len(pr['F'])} 个特征, 截止日 = 第 {T0} 天({pr['idx'][T0].date()}), 之后的数据已打乱, 比了 {int(m.sum())} 个有效格子 -> "
          + ("全部没有用到未来的数据" if not bad else f"!! 用到未来数据的特征: {bad}"), flush=True)
    return not bad


def y_full_fn(model):
    """不拆单位的那个面板里, 肥仔荣每个商品每周的实际上出库量 -> 用来给「按单位拆开」的结果对齐口径"""
    pr = get_pr(model)
    gi = list(pr["stores"]).index(STORE)
    colu = {pr["items"][pr["itm"][c]]: c for c in range(len(pr["grp"])) if pr["grp"][c] == gi}
    Y = pr["y"]

    def f(R):
        c = R["col"].map(colu)
        return np.array([Y[t, int(cc)] if pd.notna(cc) else y for t, cc, y in zip(R["t"], c, R["y"])])
    return f


def report():
    T = reg_all().drop_duplicates("key", keep="last")
    T.to_csv(OUT / "summary.csv", index=False, encoding="utf-8-sig")
    pc = lambda v: f"{v:.1%}"
    order = [(j["model"], j["name"]) for j in all_jobs()]
    S = T[T["口径"] == "每4周"].set_index(["面板", "组合"])
    print(f"== 第一轮 粗筛(每 4 周重训, 种子 42/1/2): 共 {len(S)} 条 ==")
    for k in dict.fromkeys(order):
        if k in S.index:
            r = S.loc[k]
            print(f"{k[0]:<8}{k[1]:<28}{int(r['特征数']):>4}  全部 {pc(r['全部_商品'])} / {pc(r['全部_全店'])}   前半 {pc(r['前半_商品'])} / {pc(r['前半_全店'])}"
                  f"   后半 {pc(r['后半_商品'])} / {pc(r['后半_全店'])}   规则 {pc(r['全部_规则商品'])} / {pc(r['全部_规则全店'])}")
    print("\n== 第二轮 正式(每周重训): 3 组种子各自的结果 / 平均 ==")
    W = T[T["口径"] == "每周"]
    for k in dict.fromkeys((j["model"], j["name"]) for j in final_jobs()):
        d = W[(W["面板"] == k[0]) & (W["组合"] == k[1])]
        if d.empty:
            continue
        each = "  ".join(f"{pc(a)} / {pc(b)}" for a, b in zip(d["全部_商品"], d["全部_全店"]))
        print(f"{k[0]:<8}{k[1]:<26}{len(d)} 组: {each}   平均 {pc(d['全部_商品'].mean())} / {pc(d['全部_全店'].mean())}"
              f"   前半 {pc(d['前半_商品'].mean())} / {pc(d['前半_全店'].mean())}   后半 {pc(d['后半_商品'].mean())} / {pc(d['后半_全店'].mean())}")


ap = argparse.ArgumentParser()
ap.add_argument("cmd", choices=["test", "list", "adopt", "run", "report"])
ap.add_argument("--models", default="")
ap.add_argument("--phase", default="screen,final")
ap.add_argument("--only", default="")
ap.add_argument("--shard", default="0/1")
ap.add_argument("--threads", type=int, default=8)
a = ap.parse_args()
if a.cmd == "test":
    ok = True
    for m in ([m for m in a.models.split(",") if m] or ["单店", "三家店", "单店拆单位", "三家店拆单位"]):
        ok &= leak_test(m)
    sys.exit(0 if ok else 1)
if a.cmd == "list":
    for ph, js in (("粗筛", screen_jobs()), ("正式", final_jobs())):
        print(ph, len(js), "个:", " / ".join(sorted({j["name"] for j in js})))
if a.cmd == "adopt":
    adopt_old()
if a.cmd == "run":
    ms = [m for m in a.models.split(",") if m]
    ph = a.phase.split(",")
    jobs = (screen_jobs() if "screen" in ph else []) + (final_jobs() if "final" in ph else []) + (param_jobs() if "param" in ph else [])
    jobs = [j for j in jobs if j["model"] in ms and a.only in j["name"]]
    k, n = (int(x) for x in a.shard.split("/"))
    for m in ms:                                               # 开跑前先拿已知答案核对
        if m in KNOWN:
            guard(m, a.threads)
    for j in jobs[k::n]:
        if KEY(j) not in set(reg_all()["key"]):
            run_job(j, a.threads)
    print("跑完了")
if a.cmd == "report":
    report()
