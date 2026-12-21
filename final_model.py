"""
肥仔荣(大宁店) 未来 7 天出库预测 —— 最终版本
================================================
同连锁三家店(大宁店、月亮湾店、五角场店)放在一起训练，只在肥仔荣(大宁店)上预测和评估。
特征 61 个 = common.py 里原来的 49 个 + feats_ext.py 里新增的 12 个。
模型学的是「未来 7 天是平时水平的几倍」: 目标和数量类特征都除以平时水平(同星期前 4 周平均)，再按平时水平加权；损失用 Tweedie。

52 周滚动回测(2025-11-12 ~ 2026-11-10，每周重训，3 组随机种子各跑一遍再取平均):
    模型 29.3% / 18.0%(逐个商品 / 全店的 WAPE)；最好的简单规则「近 56 天平均」是 34.8% / 25.7%。
参与预测的商品: 到截止日为止出库满 10 天、并且第一次出库后满 28 天(只看截止日及以前的数据)。按窗口算的特征只用商品实际存在的日子。
(2026-12-18 用 Codex 检查出几处公式错误, 12-21 更正并重跑; Codex 优化前(12-15 版本)是 29.5% / 18.2%; 对比见 README)

用法(命令行):
    python final_model.py backtest    复现上面的回测(约 10 分钟)
    python final_model.py selfcheck   两个核对: ①「全量训练」和「回测」在同一个截止日给出的预测一样
                                                 ②把日历往后补 7 天，不改变已有日期的特征
    python final_model.py predict     用截止到昨天(可用 --as-of 指定)的数据训练，预测之后 7 天，结果写到 output/
服务器上每日重训(直接调函数):
    from final_model import predict_next7
    pred = predict_next7()                    # 用截止到昨天的数据，预测之后 7 天；默认读 data/ 下的两份明细
    pred = predict_next7("/某个目录/data")     # 也可以指定目录
    pred = predict_next7(as_of="2026-11-10")   # 或者指定截止日
数据:
    pick_raw_2025.tsv、pick_raw.tsv 放在 data/ 下(或用环境变量 PICK_DATA_DIR 指定目录)。
    制表符分隔，列: receive_date, item_code, item_name, actual_qty, stock_unit, customer。
    每天要把出库明细补到昨天。明细文件一更新，缓存会自动作废、重读。
"""
import argparse
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common  # noqa: E402
import feats_ext as fx  # noqa: E402

STORE = "肥仔荣(大宁店)"
CHAIN = ["肥仔荣(月亮湾店)", "肥仔荣(五角场店)"]
G = common.GROUPS
FEATS = [f for g in ("lag", "week", "cal", "trend", "store", "ewm", "croston") for f in G[g]] + fx.NEW25_ALL      # 49 + 12
assert len(FEATS) == len(set(FEATS)) == 61
PARAMS = dict(objective="tweedie", tweedie_variance_power=1.2, n_estimators=300, learning_rate=0.05, num_leaves=15,
              min_data_in_leaf=60, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0)
SEED_SETS = ([42, 1, 2], [3, 4, 5], [6, 7, 8])        # 回测: 这三组各跑一遍再取平均
SEEDS = sum(SEED_SETS, [])                            # 平时预测: 9 个种子一起平均
NW, H = 52, 7


# ----------------------------------------------------------------- 数据和特征
def build_panel(data_dir=None, extend_days=0, stores=None, as_of=None):
    """读两份出库明细 -> 完整日历 x 序列 的矩阵，并造好全部特征(每个特征在第 t 行只用 <= t 的数据)。
    as_of:     截止日(含)。只用了这一天及以前的数据，日历固定到这一天 —— 每日重训时传昨天。
    extend_days: 把日历往后再补几天(这几天没有数据)。预测「数据之后的日子」时要补 7 天，因为日历特征
                 (未来 7 天放几天假等)要看到窗口里的日期；已有日期的特征不受影响(selfcheck 会核对)。"""
    if data_dir is not None:
        common.DATA = Path(data_dir)
        fx.D = common.DATA
    Lu = fx.load_unit_long()
    last_data = Lu["ds"].max()
    if as_of is not None:
        Lu = Lu[Lu["ds"] <= pd.Timestamp(as_of)]
    P = common.wide(Lu, stores or [STORE] + CHAIN)
    end = (pd.Timestamp(as_of) if as_of is not None else P.index[-1]) + pd.Timedelta(days=extend_days)
    if end != P.index[-1]:
        P = P.reindex(pd.date_range(P.index[0], end, freq="D"))
    pr = common.prep(P)
    pr["F"].update(fx.extra_feats(pr, fx.unit_matrix(Lu, P)))
    x = Lu[Lu["item"].isin(pr["items"])]
    pr["name"] = x.groupby("item")["item_name"].agg(lambda s: s.dropna().mode().iloc[0] if len(s.dropna()) else "")
    pr["last_data"] = min(last_data, pd.Timestamp(as_of)) if as_of is not None else last_data
    return pr


def _level(F):
    """平时水平 = 同星期前 4 周平均；最近 4 周没出库的，用更长的窗口兜底。和回测 common.evalp 里的算法一致"""
    lvl = F["swm4"].astype(np.float64)
    alt = np.maximum(F["s56"] / 8, F["life_rate"] * 7 * 0.1)
    lvl = np.where(lvl > 0, lvl, alt)
    lvl = np.where(np.isfinite(lvl) & (lvl > 0), lvl, 1.0)
    return np.minimum(lvl, 1e9)


def _design(pr, feats):
    """模型实际读取的列: 数量类特征换成「除以平时水平」之后的版本(和回测的做法一致)"""
    F, lvl = dict(pr["F"]), _level(pr["F"])
    names = [(f + "_rel") if f in common.RATIO_FEATS else f for f in feats]
    for f in common.RATIO_FEATS:
        if f in F and f + "_rel" not in F:
            F[f + "_rel"] = F[f] / lvl
    return F, lvl, names


# ----------------------------------------------------------------- 训练和预测
def fit_at(pr, cutoff, seeds=SEEDS, feats=None, params=None, threads=8):
    """用「答案在截止日之前就完整结束」的行训练: 第 t 行的答案是 t+1 ~ t+7，要求 t+7 <= 截止日。
    三家店的序列都参与训练。cutoff = 截止日在面板里的行号(截止日当天的出库已经算进特征)。"""
    feats = feats or FEATS
    F, lvl, names = _design(pr, feats)
    y, valid = pr["y"], pr["valid"]
    days = np.arange(0, cutoff - H + 1)                          # 每一天都当训练样本(和回测的 train_step=1 一致)
    ri, ci = np.where(valid[days])
    tt = days[ri]
    ok = np.isfinite(y[tt, ci])
    tt, ci = tt[ok], ci[ok]
    X = np.column_stack([F[f][tt, ci] for f in names])
    w = lvl[tt, ci]
    cat = [i for i, f in enumerate(names) if f in common.CATS]
    if cat:
        X[:, cat] = np.nan_to_num(X[:, cat])
    p = dict(params or PARAMS, verbose=-1, num_threads=threads)
    models = []
    for sd in seeds:
        mdl = lgb.LGBMRegressor(**dict(p, seed=int(sd)))
        mdl.fit(X, y[tt, ci] / w, categorical_feature=cat, sample_weight=w)
        models.append(mdl)
    return dict(models=models, F=F, lvl=lvl, names=names, cat=cat, seeds=list(seeds), cutoff=cutoff)


def _predict_cols(pr, fit, cols):
    """对这些序列预测「截止日 + 1」起 7 天的合计: 几个种子取平均，再乘回平时水平，负数截成 0"""
    F, cutoff = fit["F"], fit["cutoff"]
    X = np.column_stack([F[f][cutoff, cols] for f in fit["names"]])
    if fit["cat"]:
        X[:, fit["cat"]] = np.nan_to_num(X[:, fit["cat"]])
    pred = np.zeros(len(cols))
    for mdl in fit["models"]:
        pred += np.maximum(mdl.predict(X), 0)
    return pred / len(fit["models"]) * fit["lvl"][cutoff, cols]


def store_cols(pr, cutoff, store=STORE):
    """这家店在截止日当天「历史满 28 天」的序列(列号)"""
    gi = list(pr["stores"]).index(store)
    return np.array([c for c in range(len(pr["grp"])) if pr["grp"][c] == gi and pr["valid"][cutoff, c]])


def predict_at(pr, fit, store=STORE):
    """预测「截止日 + 1」起 7 天的出库合计，每个商品一行"""
    cutoff = fit["cutoff"]
    cols = store_cols(pr, cutoff, store)
    last = pr["idx"][cutoff]
    codes = pr["items"][pr["itm"][cols]]
    return pd.DataFrame({
        "item_code": codes,
        "item_name": [pr["name"].get(i, "") for i in codes],
        "cutoff": last,
        "from": last + pd.Timedelta(days=1),
        "to": last + pd.Timedelta(days=H),
        "pred_7d": _predict_cols(pr, fit, cols),                  # 未来 7 天出库量合计(瓶 / 罐)
        "level_7d": fit["lvl"][cutoff, cols],                     # 平时水平(同星期前 4 周平均)
        "order_days_28d": pr["F"]["n28"][cutoff, cols],           # 最近 28 天里有出库的天数
    })


def predict_next7(data_dir=None, seeds=SEEDS, threads=8, as_of=None, allow_stale=False):
    """每日重训用这个: 用截止到 as_of(默认昨天)的数据训练，预测它之后 7 天。
    明细里如果已经有今天的零散数据，默认不会被用到(今天还没过完)。
    数据没补到截止日时默认直接报错(缺的日子会被当成没有出库，预测没有意义)；确实要跑就传 allow_stale=True。"""
    as_of = pd.Timestamp(as_of) if as_of is not None else pd.Timestamp.today().normalize() - pd.Timedelta(days=1)
    pr = build_panel(data_dir, extend_days=H, as_of=as_of)
    if pr["last_data"] < as_of:
        msg = f"数据只到 {pr['last_data'].date()}，不到截止日 {as_of.date()}。缺的日子会被当成没有出库，预测没有意义"
        if not allow_stale:
            raise ValueError(msg + "。把明细补到截止日再跑，或者传 allow_stale=True")
        print("注意: " + msg, flush=True)
    cutoff = len(pr["idx"]) - H - 1                               # as_of 在面板里的行号
    return predict_at(pr, fit_at(pr, cutoff, seeds=seeds, threads=threads))


# ----------------------------------------------------------------- 回测和核对
def backtest(seed_sets=SEED_SETS, threads=8, pr=None, save=True):
    """52 周滚动回测(每周重训)，每组种子跑一遍。用 common.evalp —— 和当初选出这个配置的是同一套回测代码。
    前 26 周、后 26 周分开报；每组种子的逐周预测存到 output/backtest_<种子>.parquet"""
    pr = pr or build_panel()
    rows = []
    for sd in seed_sets:
        R = common.evalp(pr, FEATS, PARAMS, n_weeks=NW, refit_every=1, train_step=1, ratio=True, seeds=list(sd),
                         target=STORE, threads=threads)
        R.attrs = {}
        if save:
            (HERE / "output").mkdir(exist_ok=True)
            R.to_parquet(HERE / "output" / f"backtest_{'-'.join(map(str, sd))}.parquet", index=False)
        wk = sorted(R["t"].unique())
        first, last = R["t"].isin(wk[:26]).values, R["t"].isin(wk[26:]).values

        def w(mask):
            st = R[mask].groupby("t")[["y", "ml"]].sum()
            return ((np.abs(R.loc[mask, "ml"] - R.loc[mask, "y"]).sum() / R.loc[mask, "y"].sum()),
                    (np.abs(st["ml"] - st["y"]).sum() / st["y"].sum()))

        s = common.score(R)
        rows.append(dict(种子="-".join(map(str, sd)), 逐个商品=s.loc["ml", "逐个商品"], 全店=s.loc["ml", "全店"],
                         规则_逐个商品=s.loc["m8", "逐个商品"], 规则_全店=s.loc["m8", "全店"],
                         前26周=w(first), 后26周=w(last), 商品周数=len(R), 商品数=R["item"].nunique()))
    return pd.DataFrame(rows)


def selfcheck(threads=8):
    """① 同一个截止日: fit_at + _predict_cols 给出的预测 = 回测 evalp 给出的预测
       ② 日历往后补 7 天: 已有日期的 61 个特征一个都不变"""
    pr = build_panel()
    cut = len(pr["idx"]) - 8                                      # 回测的最后一个截止日
    sd = list(SEED_SETS[0])
    R = common.evalp(pr, FEATS, PARAMS, n_weeks=1, refit_every=1, train_step=1, ratio=True, seeds=sd, target=STORE,
                     threads=threads)
    a = R.set_index("col").loc[:, "ml"]
    cols = store_cols(pr, cut)
    b = pd.Series(_predict_cols(pr, fit_at(pr, cut, seeds=sd, threads=threads), cols), index=cols)
    assert len(a) == len(cols) and set(a.index) == set(cols)
    d1 = float(np.abs(a.sort_index() - b.sort_index()).max())
    ext = build_panel(extend_days=H)
    bad = [f for f in FEATS if not np.array_equal(np.nan_to_num(pr["F"][f][cut], nan=-1.0), np.nan_to_num(ext["F"][f][cut], nan=-1.0))]
    print(f"① 截止日 {pr['idx'][cut].date()}，{len(cols)} 个商品，种子 {sd}: 全量训练和回测的预测最大相差 {d1:.6f} -> "
          + ("一致" if d1 < 1e-6 else "!! 不一致"))
    print(f"② 日历往后补 7 天({ext['idx'][-1].date()})，截止日的 61 个特征 -> " + ("全部不变" if not bad else f"!! 变了: {bad}"))
    return d1 < 1e-6 and not bad


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["backtest", "predict", "selfcheck"])
    ap.add_argument("--data-dir", default=None, help="两份出库明细所在的目录(默认 data/ 或环境变量 PICK_DATA_DIR)")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--as-of", default=None, help="predict 专用: 截止日(YYYY-MM-DD)，默认昨天")
    ap.add_argument("--allow-stale", action="store_true", help="predict 专用: 数据没补到截止日也照样跑")
    a = ap.parse_args()
    t0 = time.time()
    if a.cmd == "selfcheck":
        ok = selfcheck(a.threads)
        print(f"selfcheck {'通过' if ok else '没通过'}   ({time.time() - t0:.0f}s)")
        sys.exit(0 if ok else 1)
    if a.cmd == "backtest":
        T = backtest(threads=a.threads, pr=build_panel(a.data_dir))
        pc = lambda v: f"{v:.1%}"
        for r in T.itertuples():
            print(f"种子 {r.种子}: 模型 {pc(r.逐个商品)} / {pc(r.全店)}   前26 {pc(r.前26周[0])} / {pc(r.前26周[1])}   后26 {pc(r.后26周[0])} / {pc(r.后26周[1])}"
                  f"   规则(近56天平均) {pc(r.规则_逐个商品)} / {pc(r.规则_全店)}   ({r.商品周数} 个商品周, {r.商品数} 个商品)", flush=True)
        print(f"平均: 模型 {pc(T['逐个商品'].mean())} / {pc(T['全店'].mean())}   前26 {pc(T['前26周'].map(lambda v: v[0]).mean())} / {pc(T['前26周'].map(lambda v: v[1]).mean())}"
              f"   后26 {pc(T['后26周'].map(lambda v: v[0]).mean())} / {pc(T['后26周'].map(lambda v: v[1]).mean())}"
              f"   规则 {pc(T['规则_逐个商品'].mean())} / {pc(T['规则_全店'].mean())}   ({time.time() - t0:.0f}s)")
        T.to_csv(HERE / "output" / "backtest_summary.csv", index=False, encoding="utf-8-sig")
    else:
        out = predict_next7(a.data_dir, threads=a.threads, as_of=a.as_of, allow_stale=a.allow_stale).sort_values("pred_7d", ascending=False)
        f = HERE / "output" / f"next7_{STORE}_{out['cutoff'].iloc[0].date()}.csv"
        f.parent.mkdir(exist_ok=True)
        out.to_csv(f, index=False, encoding="utf-8-sig")
        pd.set_option("display.width", 200)
        print(f"截止日 {out['cutoff'].iloc[0].date()}，预测 {out['from'].iloc[0].date()} ~ {out['to'].iloc[0].date()}，{len(out)} 个商品，"
              f"合计 {out['pred_7d'].sum():.0f}   ({time.time() - t0:.0f}s)")
        print(out.head(10)[["item_code", "item_name", "pred_7d", "level_7d", "order_days_28d"]].round(1).to_string(index=False))
        print(f"已写到 {f}")
