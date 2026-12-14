"""
实验 14 用的额外特征: 同事调研报告里的 25 个特征(我们还没有的那部分) + 顺着它的思路补的几个 + 上海天气
------------------------------------------------------------------------------------------------
约定和 common.py 一样: 站在截止日 t 算特征, 只能用 <= t 的数据(或早就公布的日历); 预测窗口是 t+1 ~ t+7。
同事报告的起点 D = 我们的 t+1, 所以他的「D-7 ~ D-1」= 我们的 t-6 ~ t, 他的「起点当天」= 我们的 t+1。
天气里带 f_ 的(未来 7 天的天气)用的是实际天气; 现实中只能拿到天气预报, 所以只当上限看。
这个文件不改 common.py: extra_feats() 返回 {特征名: (天数, 序列数) 矩阵}, 由调用方塞进 pr["F"]。
"""
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd

import common

HERE = Path(__file__).resolve().parent
D = common.DATA                                               # 和 common.DATA 是同一个目录
UNIT_CODE = {"瓶": 1, "罐": 2}                      # 0 留给「还没有出库记录」

# 同事 25 个特征 -> 我们这边对应的名字。16/20/25 三项在他那里是常数, 不要。
MAP25 = [
    ("01 商品编码", "item"), ("02 原始单位", "unit"), ("03 最近七天补货量", "s7"), ("04 再往前七天补货量", "p7b"),
    ("05 近四周中位数", "med4"), ("06 近四周平均", "s28"), ("07 近八周中位数", "med8"), ("08 近八周平均", "s56"),
    ("09 近四周有叫货的周占比", "posblk4"), ("10 近八周有叫货的周占比", "posblk8"),
    ("11 距上次叫货天数", "dsl"), ("12 近七天叫货天数", "n7"), ("13 近二十八天叫货天数", "n28"),
    ("14 最近几次叫货的平均间隔", "gap_mean4"), ("15 当前间隔与历史均值之比", "dsl_gap"), ("17 八周内可用周数", "vblk8"),
    ("18 未来七天放假天数", "n_hol_any"), ("19 未来七天工作日数", "workdays7"), ("21 起点当天是否工作", "t_work"),
    ("22 起点当天是否放假", "t_hol"), ("23 同星期几平均补货量", "wk1"), ("24 同星期几叫货比例", "wk_pos1"),
]
C25 = [f for _, f in MAP25]                         # 22 个
NEW25 = {                                           # 他的特征里我们现在没有的, 按意思分组
    "同事_周块": ["p7b", "med4", "posblk4", "posblk8"],
    "同事_间隔": ["gap_mean4", "dsl_gap"],
    "同事_日历": ["workdays7", "t_work", "t_hol"],
    "同事_同星期下单比例": ["wk_pos1"],
    "同事_单位": ["unit"],
    "同事_可用周数": ["vblk8"],
}
NEW25_ALL = [f for v in NEW25.values() for f in v]
IMPROV = {                                          # 顺着他的思路往下补的
    "补_最近8周每周量": [f"w{j}" for j in range(1, 9)],
    "补_同星期下单比例7": [f"wkpos{k}" for k in range(1, 8)] + ["wkpos_sum"],
    "补_规模": ["abs_s28", "abs_s56", "log_lvl"],
    "天气_截止前": ["tmp7", "tmp28", "rain7"],
    "天气_未来实际上限": ["f_tmp7", "f_hot7", "f_cold7", "f_rain7"],
}
IMPROV_ALL = [f for v in IMPROV.values() for f in v]
NEW_QTY = ["p7b", "med4"] + [f"w{j}" for j in range(1, 9)]    # 数量类: 学倍数模式下要除以水平
for _f in NEW_QTY:                                  # 运行时登记到 common, 不改它的文件
    if _f not in common.RATIO_FEATS:
        common.RATIO_FEATS.append(_f)
if "unit" not in common.CATS:
    common.CATS.append("unit")


def load_unit_long():
    """出库明细长表, 多带一列单位编码。
    第一次读两份 tsv, 之后读缓存; 两份 tsv 只要有一份更新了(大小或修改时间变了), 缓存作废、重读 —— 每天补完数据必须重读。"""
    f = D / "unit_long_cache.parquet"
    src = [common.DATA / fn for fn in ("pick_raw_2025.tsv", "pick_raw.tsv")]
    stamp = json.dumps({p.name: [p.stat().st_size, p.stat().st_mtime_ns] for p in src}, sort_keys=True)
    side = f.with_suffix(".json")
    if f.exists() and side.exists() and side.read_text() == stamp:
        return pd.read_parquet(f)
    cols = ["receive_date", "item_code", "item_name", "actual_qty", "stock_unit", "customer"]
    parts = []
    for p in src:
        x = pd.read_csv(p, sep="\t", dtype=str, na_values=["NULL", ""], quoting=csv.QUOTE_NONE, usecols=cols)
        parts.append(x)
    raw = pd.concat(parts, ignore_index=True)
    Lu = pd.DataFrame({"ds": pd.to_datetime(raw["receive_date"].str[:10]), "store": common.norm_name(raw["customer"]),
                       "item": raw["item_code"].astype(str), "item_name": raw["item_name"], "qty": pd.to_numeric(raw["actual_qty"], errors="coerce"),
                       "unit": raw["stock_unit"].map(UNIT_CODE)})
    Lu = Lu[Lu["qty"] > 0]
    try:                                                   # 目录不让写也没关系, 只是每次都要重读
        Lu.to_parquet(f, index=False)
        side.write_text(stamp)
    except OSError:
        pass
    return Lu


def split_unit(Lu):
    """同一个商品既用过瓶又用过罐的, 拆成两条序列(商品|单位), 和同事的「49 个商品与单位组合」一个做法"""
    Lu = Lu.copy()
    n_unit = Lu.groupby("item")["unit"].transform("nunique")
    Lu["key"] = np.where(n_unit > 1, Lu["item"] + "|" + Lu["unit"].map({v: k for k, v in UNIT_CODE.items()}), Lu["item"])
    return Lu.rename(columns={"item": "item_raw", "key": "item"})[["ds", "store", "item", "qty", "unit"]]


def unit_matrix(Lu, P):
    """(天数, 序列数): 每条序列在第 t 天「最近一次出库用的单位」, 没出库过是 0"""
    keep = pd.MultiIndex.from_frame(Lu[["store", "item"]]).isin(P.columns)
    x = Lu[keep].drop_duplicates(["store", "item", "ds"], keep="last")
    U = x.pivot(index="ds", columns=["store", "item"], values="unit").reindex(index=P.index, columns=P.columns)
    return U.ffill().fillna(0.0).values.astype(np.float32)


def load_wx(idx):
    """上海每天的日平均气温 / 最高气温 / 降水量(open-meteo 历史天气), 对齐到面板的日历"""
    w = pd.read_csv(D / "wx_shanghai_daily.csv", parse_dates=["time"]).set_index("time").reindex(idx)
    return w


def extra_feats(pr, U=None, wx=None):
    """pr = common.prep(...) 的结果。返回 {特征名: float32 (天数, 序列数)}"""
    P, idx, F = pr["P"], pr["idx"], pr["F"]
    Pv = P.values
    Z = np.nan_to_num(Pv, nan=0.0)
    O = (Z > 0).astype(float)
    T, n = Z.shape
    A = np.arange(T)
    start = np.argmax(~np.isnan(Pv), axis=0)                     # 每条序列第一天的行号
    X = {}
    rep = lambda v: np.repeat(np.asarray(v, dtype=np.float32)[:, None], n, 1)   # 每天一个数 -> 摊到每一列

    # ---- 完整周: W[j][t] = 第 t-7j-6 ~ t-7j 天的合计(j=0 就是刚过去的那一周)
    wk = common.rsum(Z, 7)
    W = np.stack([common.lag(wk, 7 * j) for j in range(8)])
    for j in range(8):
        X[f"w{j + 1}"] = W[j]
    X["p7b"] = W[1]
    X["med4"] = np.median(W[:4], axis=0)
    V = np.stack([(A[:, None] - 7 * j - 6) >= start[None, :] for j in range(8)])   # 这个完整周在历史里是否完整
    n4, n8 = V[:4].sum(0), V.sum(0)
    X["posblk4"] = np.where(n4 > 0, ((W[:4] > 0) & V[:4]).sum(0) / np.maximum(n4, 1), np.nan)
    X["posblk8"] = np.where(n8 > 0, ((W > 0) & V).sum(0) / np.maximum(n8, 1), np.nan)
    X["vblk8"] = n8.astype(float)
    # ---- 叫货间隔: 截至第 t 天已经发生的间隔, 最近最多 4 段的平均
    gm = np.full((T, n), np.nan)
    for c in range(n):
        pos = np.where(O[:, c] > 0)[0]
        if len(pos) < 2:
            continue
        cg = np.concatenate([[0.0], np.cumsum(np.diff(pos))])
        hi = np.searchsorted(pos, A, side="right") - 1         # 截至这天看得见的间隔个数
        lo = np.maximum(0, hi - 4)
        ok = hi > lo
        gm[ok, c] = (cg[hi[ok]] - cg[lo[ok]]) / (hi[ok] - lo[ok])
    X["gap_mean4"] = gm
    X["dsl_gap"] = F["dsl"] / np.where(gm > 0, gm, np.nan)
    # ---- 日历: 工作日 = 不是假期的周一到周五, 加上调休上班的周末
    cal = common.calendar(idx)
    hol = cal["hol"]
    dow = idx.dayofweek.values
    work = ((dow < 5) & ~hol) | (np.asarray(idx.isin(pd.to_datetime(common.WORK_WEEKENDS))) & ~hol)
    X["workdays7"] = rep(common.hsum7(work.astype(float)))      # 未来 7 天工作日数
    X["t_work"] = rep(common.lead_known(work.astype(float), 1))  # t+1(窗口第一天)是不是工作日
    X["t_hol"] = rep(common.lead_known(hol.astype(float), 1))    # t+1 是不是放假
    # ---- 同星期几的下单比例: P4[t] = 第 t 天这个星期几, 前 4 周有下单的比例(只看 t-7 及更早); 窗口第 k 天的是 P4[t+k]
    P4 = (common.lag(O, 7) + common.lag(O, 14) + common.lag(O, 21) + common.lag(O, 28)) / 4
    wp = [common.lead_known(P4, k) for k in range(1, 8)]
    X["wk_pos1"] = wp[0]
    for k in range(1, 8):
        X[f"wkpos{k}"] = wp[k - 1]
    X["wkpos_sum"] = np.sum(wp, axis=0)
    # ---- 规模: 学倍数模式下所有数量特征都除了水平, 模型其实看不到「这个商品有多大」
    base = F["swm4"].astype(np.float64)
    alt = np.maximum(F["s56"] / 8, F["life_rate"] * 7 * 0.1)
    lvl = np.where(base > 0, base, alt)
    lvl = np.where(np.isfinite(lvl) & (lvl > 0), lvl, 1.0)
    X["log_lvl"] = np.log(np.minimum(lvl, 1e9))
    X["abs_s28"] = F["s28"]
    X["abs_s56"] = F["s56"]
    # ---- 单位
    if U is not None:
        X["unit"] = U
    # ---- 天气
    if wx is not None:
        tm, tx, rn = wx["tmean"].values.astype(float), wx["tmax"].values.astype(float), wx["rain"].values.astype(float)

        def past_mean(v, w):                                    # 过去 w 天(含当天)的平均
            c = np.concatenate([[0.0], np.cumsum(np.nan_to_num(v))])
            o = np.full(T, np.nan)
            o[w - 1:] = (c[w:] - c[:-w]) / w
            return o

        def fut(v):                                             # 未来 7 天(t+1 ~ t+7)的合计
            c = np.concatenate([[0.0], np.cumsum(np.nan_to_num(v))])
            o = np.full(T, np.nan)
            o[:-7] = c[8:] - c[1:-7]
            return o

        X["tmp7"] = rep(past_mean(tm, 7))
        X["tmp28"] = rep(past_mean(tm, 28))
        X["rain7"] = rep(past_mean(rn, 7))
        X["f_tmp7"] = rep(fut(tm) / 7)
        X["f_hot7"] = rep(fut((tx >= 32).astype(float)))
        X["f_cold7"] = rep(fut((tm <= 5).astype(float)))
        X["f_rain7"] = rep(fut((rn >= 2).astype(float)))
    return X
