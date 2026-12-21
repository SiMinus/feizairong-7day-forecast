"""
肥仔荣(大宁店) 00: 公共函数 —— 数据、特征、回测、评分
=====================================================
做法(参考 M5 优秀方案):
  - 直接建模, 不递归: 对每个截止日 t, 直接预测 t+1 ~ t+7 这 7 天的出库合计; 特征只用 <= t 的数据。
  - 滚动回测: 每 7 天一个截止日, 每个截止日重新训练一次。
  - 训练时只用「答案在截止日之前就完整结束」的行 (第 t 行的答案是 t+1 ~ t+7, 所以要求 t+7 <= 截止日)。
  - 同一行上同时算出几条最笨的规则, 和模型比。

2026-12-18 更正(外部审计查出, 见 test_features.py):
  - lag(a, 0) 原来返回全 0, 现在返回原数组。
  - 「近 8 个完整周」原来取的是第 2~9 周, 漏了刚结束的那一周。
  - 窗口特征统一成「只用商品实际存在的日子来算」, 原来把商品还不存在的日子当成 0, 新上市商品的这些值被摊低:
      近 56 天 / 近 84 天合计(存在不满 w 天的, 按存在的天数折算成 w 天的量)、同星期前 8 周平均(只看出现过的那几次)、
      近 8 周中位数和波动(只用整周都在第一次出库之后的周)、指数加权日均(从第一次出库那天开始算)。
      对照规则「近 56 天平均」「同星期前 8 周平均」跟着变。存在满 84 天的商品, 这些特征的值不变; 指数加权那一项,
      起点从「日历第一天的 0」换成「第一次出库那天的量」, 新上市头几个月会有差别, 三四个月后和原来几乎一样。
  - 选商品原来按全部历史一次筛「出库满 10 天」, 回到过去的截止日等于提前知道哪些商品以后会常出库;
    现在面板里出过库的商品都在, 由 prep() 按「到这一天为止已经出库满 10 天」逐天判断。
  - 上市天数原来少算一天(life_rate / life_freq)。  - prev_gap 原来恒为 0。
  - 2026 年春节的结束日期原来到 2 月 22 日, 应为 2 月 23 日。
"""
import csv
import os
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
# 两份出库明细(pick_raw_2025.tsv、pick_raw.tsv)所在的目录: 默认是本文件旁边的 data/，也可以用环境变量 PICK_DATA_DIR 指定
DATA = Path(os.environ.get("PICK_DATA_DIR", HERE / "data"))
ROOT = DATA.parent
D = DATA

# 特征代码的版本号: 只要改了任何一个特征、目标或对照规则的算法, 就要改它。
# 存下来的预测文件带着这个号; 读回来做对比之前要先对版本、逐格对规则、再用现在的代码重训最后一个窗口对预测(见 16_best_after_fix.py)。
FEATURE_VERSION = "2026-12-18.2"      # 第 2 版: 窗口特征只用商品实际存在的日子来算(更正记录见文件开头)

# 节假日(国务院放假安排) 和 调休上班的周末
HOL = {
    "元旦": [("2025-01-01", "2025-01-01"), ("2026-01-01", "2026-01-03"), ("2027-01-01", "2027-01-03")],
    "春节": [("2025-01-28", "2025-02-04"), ("2026-02-15", "2026-02-23"), ("2027-02-05", "2027-02-13")],     # 2026-12-18 更正: 2026 年是 2 月 15 日 ~ 23 日共 9 天, 原来少写了 23 日
    "清明": [("2025-04-04", "2025-04-06"), ("2026-04-04", "2026-04-06"), ("2027-04-03", "2027-04-05")],
    "劳动节": [("2025-05-01", "2025-05-05"), ("2026-05-01", "2026-05-05"), ("2027-05-01", "2027-05-05")],
    "端午": [("2025-05-31", "2025-06-02"), ("2026-06-19", "2026-06-21"), ("2027-06-09", "2027-06-09")],
    "中秋": [("2026-09-25", "2026-09-27"), ("2027-09-15", "2027-09-15")],
    "国庆": [("2025-10-01", "2025-10-08"), ("2026-10-01", "2026-10-07"), ("2027-10-01", "2027-10-07")],
}
WORK_WEEKENDS = ["2025-01-26", "2025-02-08", "2025-04-27", "2025-09-28", "2025-10-11",
                 "2026-01-04", "2026-02-14", "2026-02-28", "2026-05-09", "2026-09-20", "2026-10-10",
                 "2027-01-31", "2027-02-14", "2027-05-08", "2027-09-26", "2027-10-09"]

GROUPS = {
    "lag": ["q1", "q2", "q3", "s7", "s14", "s28", "s56", "s84"],           # 近期滞后: 前 1/2/3 天, 前 7/14/28/56/84 天合计
    "week": ["swm4", "swm8", "wk_max4", "wk_min4"],                       # 星期规律: 未来 7 天各自的同星期前 4/8 周平均, 加总/最大/最小
    "wk7": [f"wk{k}" for k in range(1, 8)],                                # 未来第 1~7 天各自的同星期前 4 周平均
    "order": ["n7", "n14", "n28", "avg_size28", "dsl", "last_qty", "prev_gap"],   # 下单节奏
    "trend": ["r7", "r28", "r56", "trend", "trend2", "freq28"],            # 趋势
    "store": ["store_r7", "store_r28", "store_trend", "store_n7", "store_dsl", "store_t", "share28"],   # 全店整体
    "cal": ["n_hol_any", "n_hol_cny", "n_hol_big", "n_pre_any", "n_pre_big", "n_post_any", "n_workend",
            "n_month_end", "n_month_start3", "dist_cny", "dist_nd", "dist_ld", "dow", "month_sin", "month_cos"],  # 日历
    "itemstat": ["age", "life_rate", "life_avg_size", "pack", "life_freq", "life_wknd"],     # 商品属性
    "itemid": ["item"], "seriesid": ["series"], "storeid": ["store"],      # 身份(类别)
    "xitem": ["itm_r28", "itm_share28"],
    "ewm": ["e7", "e14", "e28", "med8", "cv8"],                            # 「平时卖多少」的另外几种估法
    "croston": ["cr_rate", "tsb_rate", "tsb_p", "tsb_q"],                  # Croston / TSB 的平滑需求率
    "sib": ["oth_itm_r7", "oth_itm_r28", "oth_n", "oth_store_r7", "oth_store_r28"],   # 别的店(多店一起训练时才有)
    "hazard": ["hz_pred", "hz_n", "hz_p1", "store_hz_pred", "store_hz_n"],   # 按下单规律往前推 7 天(量、预计下几天单、明天下单概率)
}
ALL = [f for g in GROUPS.values() for f in g]
CATS = ["item", "series", "store"]
# 「相对水平」模式里要除以水平的数量类特征
RATIO_FEATS = ["q1", "q2", "q3", "s7", "s14", "s28", "s56", "s84"] + [f"wk{k}" for k in range(1, 8)] + \
              ["swm8", "wk_max4", "wk_min4", "avg_size28", "last_qty", "e7", "e14", "e28", "med8", "cr_rate", "tsb_rate", "tsb_q"]
BASE = ["m4", "m8", "swm4", "swm8", "s7", "med4", "hz"]
BASE_CN = {"m4": "近28天平均", "m8": "近56天平均", "swm4": "同星期前4周平均", "swm8": "同星期前8周平均", "s7": "照抄上周",
           "med4": "近4周中位数", "hz": "按下单规律推演"}
FEATURE_CN = {
    "swm4": "未来7天各自的同星期前4周平均,加总", "swm8": "同上,前8周", "wk_max4": "其中最大的那天", "wk_min4": "其中最小的那天",
    "q1": "前1天", "q2": "前2天", "q3": "前3天", "s7": "前7天合计", "s14": "前14天合计", "s28": "前28天合计", "s56": "前56天合计", "s84": "前84天合计",
    "r7": "前7天日均", "r28": "前28天日均", "r56": "前56天日均", "trend": "前7天日均/前28天日均", "trend2": "前28天日均/前56天日均", "freq28": "前28天下单天数占比",
    "n7": "前7天下单天数", "n14": "前14天下单天数", "n28": "前28天下单天数", "avg_size28": "前28天平均单量", "dsl": "距上一单几天", "last_qty": "上一单的量", "prev_gap": "上一个下单间隔",
    "store_r7": "全店前7天日均", "store_r28": "全店前28天日均", "store_trend": "全店前7天日均/前28天日均", "store_n7": "全店前7天下单天数", "store_dsl": "全店距上次下单几天",
    "store_t": "全店当天出库量", "share28": "该商品占全店前28天的比重",
    "n_hol_any": "未来7天里法定节假日的天数", "n_hol_cny": "其中春节的天数", "n_hol_big": "其中春节/国庆的天数", "n_pre_any": "节前3天的天数", "n_pre_big": "春节前7天/国庆前3天的天数",
    "n_post_any": "节后2天的天数", "n_workend": "调休上班的周末天数", "n_month_end": "月末最后一天是否在窗口里", "n_month_start3": "每月1~3号的天数",
    "dist_cny": "窗口中点离春节开始几天", "dist_nd": "离国庆开始几天", "dist_ld": "离劳动节开始几天", "dow": "截止日是星期几", "month_sin": "月份(周期编码)", "month_cos": "月份(周期编码)",
    "age": "商品卖了几天", "life_rate": "上市以来日均", "life_avg_size": "上市以来平均单量", "pack": "整箱多少件", "life_freq": "上市以来下单天数占比", "life_wknd": "周末出库占比",
    "item": "商品编号", "series": "序列编号", "store": "门店编号", "itm_r28": "同一商品在所有店的前28天日均", "itm_share28": "本店占该商品总量的比重",
    "e7": "指数加权日均(跨度7天)", "e14": "指数加权日均(跨度14天)", "e28": "指数加权日均(跨度28天)", "med8": "前8个完整周的中位数", "cv8": "前8个完整周的波动",
    "cr_rate": "Croston平滑需求率", "tsb_rate": "TSB平滑需求率", "tsb_p": "TSB下单概率", "tsb_q": "TSB平均单量",
    "oth_itm_r7": "别的店同一商品前7天日均", "oth_itm_r28": "别的店同一商品前28天日均", "oth_n": "还有几家店卖同一商品", "oth_store_r7": "其他店合计前7天日均", "oth_store_r28": "其他店合计前28天日均",
    "hz_pred": "按下单规律推演的商品7天量", "store_hz_pred": "按下单规律推演的全店7天量",
}


# ----------------------------------------------------------------- 小工具
def lag(a, k):
    """整体往下挪 k 行: 第 t 行拿到的是第 t-k 行的值, 最前面 k 行是 0。k = 0 时就是它本身。
    (2026-12-18 更正: 原来 k = 0 时返回的是全 0)"""
    o = np.zeros_like(a)
    if k:
        o[k:] = a[:-k]
    else:
        o[...] = a
    return o


def rsum(a, w):
    """过去 w 天(含当天)的合计; 前 w-1 行是 NaN"""
    c = np.cumsum(np.vstack([np.zeros((1, a.shape[1])), a]), axis=0)
    o = np.full(a.shape, np.nan)
    o[w - 1:] = c[w:] - c[:-w]
    return o


def rsum1(v, w):
    """一维: 过去 w 天(含当天)的合计"""
    c = np.concatenate([[0.0], np.cumsum(v)])
    o = np.full(len(v), np.nan)
    o[w - 1:] = c[w:] - c[:-w]
    return o


def lead_known(a, k):
    """F[t] = a[t+k]. 只用于 a[t+k] 本身只依赖 <= t 数据的量(比如同星期均值: 第 t+k 天的同星期均值只用到 t+k-7 及更早)"""
    o = np.full(a.shape, np.nan)
    o[:-k] = a[k:]
    return o


def hsum7(a):
    """一维日序列: 未来 7 天(t+1 ~ t+7)的合计"""
    c = np.concatenate([[0.0], np.cumsum(np.nan_to_num(a, nan=0.0))])
    o = np.full(len(a), np.nan)
    o[:-7] = c[8:] - c[1:-7]
    return o


def safe_div(a, b):
    return a / np.where(b > 0, b, np.nan)


def exist_sum(Z, first, w):
    """近 w 天合计 —— 只按商品实际存在的日子算。
    商品在窗口里存在的天数不足 w 天时(新上市不久, 或者窗口伸到了日历开头之前), 按存在的天数折算成 w 天的量:
        合计 = 存在的这些天的合计 × w ÷ 存在的天数
    存在满 w 天的商品, 结果和普通的「近 w 天合计」完全一样; 第一次出库之前是 0。
    (2026-12-18 更正: 原来直接把还不存在的日子当成 0, 新上市商品的合计被摊低, 近 28 天日均 ÷ 近 56 天日均 看着像在猛涨)"""
    A = np.arange(Z.shape[0])
    n = Z.shape[1]
    cum = np.vstack([np.zeros((1, n)), np.cumsum(Z, axis=0)])
    days = np.clip(A[:, None] - np.maximum(first[None, :], A[:, None] - w + 1) + 1, 0, w)     # 窗口里已经存在的天数
    col = np.arange(n)[None, :]
    s = cum[A[:, None] + 1, col] - cum[A[:, None] + 1 - days, col]                             # 存在的这些天的合计
    return np.where(days > 0, s * (w / np.maximum(days, 1)), 0.0)


def ewm_from_first(Z, first, has, span):
    """指数加权日均(跨度 span 天), 从商品第一次出库那天开始算, 当天的出库量作为起点; 第一次出库之前是 NaN。
    递推式和 pandas 的 ewm(span=sp, adjust=False) 一样, 只是不把商品还不存在的日子算进来。
    (2026-12-18 更正: 原来从日历第一天开始算, 新上市商品的值被起点那一串 0 拉低)"""
    a = 2.0 / (span + 1)
    e = np.full(Z.shape, np.nan)
    prev = np.full(Z.shape[1], np.nan)
    for t in range(Z.shape[0]):
        prev = np.where(has & (t > first), prev + a * (Z[t] - prev), prev)
        prev = np.where(has & (t == first), Z[t], prev)
        e[t] = prev
    return e


# ----------------------------------------------------------------- 数据
def norm_name(s):
    """店名里的括号有全角/半角两种写法, 统一一下"""
    return (s.fillna("").astype(str).str.strip().str.replace(r"\s+", "", regex=True)
            .str.replace("（", "(", regex=False).str.replace("）", ")", regex=False))


def load_long():
    """出库明细 -> 长表 [ds, store, item, qty]。2025 年在 pick_raw_2025.tsv, 2026 年在 pick_raw.tsv"""
    cols = ["receive_date", "item_code", "item_name", "actual_qty", "customer"]
    parts = []
    for f in ("pick_raw_2025.tsv", "pick_raw.tsv"):
        x = pd.read_csv(DATA / f, sep="\t", dtype=str, na_values=["NULL", ""], quoting=csv.QUOTE_NONE, usecols=cols)
        parts.append(x)
    raw = pd.concat(parts, ignore_index=True)
    name = raw.groupby(raw["item_code"].astype(str))["item_name"].agg(lambda s: s.dropna().mode().iloc[0] if len(s.dropna()) else "")
    L = pd.DataFrame({"ds": pd.to_datetime(raw["receive_date"].str[:10]), "store": norm_name(raw["customer"]),
                      "item": raw["item_code"].astype(str), "qty": pd.to_numeric(raw["actual_qty"], errors="coerce")})
    L = L[L["qty"] > 0]
    return L, name


def wide(L, stores, min_item_days=10, max_items=None, full_stores=(), rank_until="backtest"):
    """某几家店 -> 完整日历 x 序列 的矩阵(列是 (店, 商品)); 出过库的商品都要。
    「至少出库满 min_item_days 天才参与预测」这条规则不在这里筛: 那样是用全部历史判断的, 回到过去的截止日时,
    等于提前知道哪些商品以后会常出库。它记在 P.attrs 里, 由 prep() 按「到这一天为止已经出库满几天」逐天判断。
    出过库的商品都留在面板里, 全店整体的那些特征(全店前 7 天日均等)才是真正的全店合计。
    (2026-12-18 更正: 原来在这里按全部历史一次筛掉出库不满 10 天的商品)
    max_items:   每家店最多留多少个商品(辅助训练的店商品太多时用), 按出库量从大到小挑; full_stores 里的店不受限制。
                 候选商品和排名都只看回测开始之前的数据 —— 最后一天往前 52 周(52 周回测的第一个截止日正好在这一天), 也可以用
                 rank_until 指定截止到哪一天: 只从到那一天为止已经出过库的商品里挑, 不够 max_items 个就只留这些;
                 那之前没有出过库的店, 一个也不挑。回测超过 52 周的话要自己把 rank_until 往前调。
    (2026-12-18 更正两次: 原来按全部历史的出库量排名; 改成只看回测前的数据之后, 候选商品仍然来自全部数据, 那时还没上市的也会被挑进来)"""
    d = L[L["store"].isin(stores)]
    idx = pd.date_range(d["ds"].min(), d["ds"].max(), freq="D")
    W = d.pivot_table(index="ds", columns=["store", "item"], values="qty", aggfunc="sum").reindex(idx)
    if max_items:
        until = idx.max() - pd.Timedelta(days=364) if rank_until == "backtest" else pd.Timestamp(rank_until)
        before = d[d["ds"] <= until].groupby(["store", "item"])["qty"].sum()     # 回测开始之前每个 (店, 商品) 的出库量
        keep = []
        for s in stores:
            if s in full_stores:                                   # 这些店不限制商品数(比如要评估的那家店)
                keep += [(s, i) for i in W[s].columns]
            elif s in before.index.get_level_values(0):
                rank = before[s].sort_values(ascending=False)              # 候选: 到这一天为止已经出过库的商品
                keep += [(s, i) for i in rank.index[:max_items]]
        W = W[keep]
    P = W.astype(float).fillna(0.0)                    # 没出库的日子补 0
    P = P.mask((P > 0).cumsum() == 0)                  # 首次出库之前是 NaN, 之后没出库的日子是 0
    P.attrs["min_item_days"] = min_item_days
    return P


# ----------------------------------------------------------------- 日历
def calendar(idx):
    d = idx.normalize()
    T = len(d)
    dow = d.dayofweek.values
    hol = np.zeros(T, bool); cny = np.zeros(T, bool); big = np.zeros(T, bool)
    starts = {}
    for name, spans in HOL.items():
        starts[name] = []
        for a, b in spans:
            msk = np.asarray((d >= a) & (d <= b))
            hol |= msk
            starts[name].append(pd.Timestamp(a))
            if name == "春节":
                cny |= msk
            if name in ("春节", "国庆"):
                big |= msk
    workend = np.asarray(d.isin(pd.to_datetime(WORK_WEEKENDS))) & ~hol
    x = d.values.astype("datetime64[D]")

    def nearest(name):                                        # 离最近的一次节日开始日差几天(正 = 还没到)
        arr = np.array(starts[name], dtype="datetime64[D]")
        dif = (arr[None, :] - x[:, None]).astype(int)
        return dif[np.arange(T), np.argmin(np.abs(dif), axis=1)]

    dc, dn, dl = nearest("春节"), nearest("国庆"), nearest("劳动节")
    all_s = np.array(sorted(s for v in starts.values() for s in v), dtype="datetime64[D]")
    to_next = (all_s[None, :] - x[:, None]).astype(int)
    to_next = np.where(to_next >= 0, to_next, 10 ** 6).min(axis=1)            # 离下一个节日开始还有几天
    pre_any = (to_next >= 1) & (to_next <= 3)
    pre_big = ((dc >= 1) & (dc <= 7)) | ((dn >= 1) & (dn <= 3))
    post_any = np.zeros(T, bool)
    for name, spans in HOL.items():
        for a, b in spans:
            post_any |= np.asarray((d > b) & (d <= pd.Timestamp(b) + pd.Timedelta(days=2)))
    return dict(
        n_hol_any=hsum7(hol.astype(float)), n_hol_cny=hsum7(cny.astype(float)), n_hol_big=hsum7(big.astype(float)),
        n_pre_any=hsum7(pre_any.astype(float)), n_pre_big=hsum7(pre_big.astype(float)), n_post_any=hsum7(post_any.astype(float)),
        n_workend=hsum7(workend.astype(float)),
        n_month_end=hsum7(((d + pd.Timedelta(days=1)).month != d.month).astype(float)),
        n_month_start3=hsum7((d.day <= 3).astype(float)),
        dist_cny=np.clip(dc - 4, -15, 15).astype(float), dist_nd=np.clip(dn - 4, -15, 15).astype(float),
        dist_ld=np.clip(dl - 4, -15, 15).astype(float),                        # 以预测窗口的中点(t+4)计算
        dow=dow.astype(float), month_sin=np.sin(2 * np.pi * d.month.values / 12), month_cos=np.cos(2 * np.pi * d.month.values / 12),
        hol=hol)


def croston_feats(Z, a=0.1, b=0.2):
    """Croston(SBA) 和 TSB 的平滑需求率, 按时间一步步更新(每一列是一条序列)
    Croston-SBA: 非零需求出现时, 用 a 更新「平均单量」q 和「平均间隔」iv, 需求率 = q / iv * (1 - a/2)
    TSB:         每一期用 a 更新「有需求的概率」p; 有需求时用 b 更新 q, 需求率 = p * q"""
    T, n = Z.shape
    q = np.full(n, np.nan); iv = np.full(n, np.nan); last = np.full(n, -10 ** 6)
    cr = np.full((T, n), np.nan); tp = np.full((T, n), np.nan); tq = np.full((T, n), np.nan); tr = np.full((T, n), np.nan)
    p = np.zeros(n); qq = np.zeros(n)
    for t in range(T):
        z = Z[t] > 0
        first = z & np.isnan(q)
        upd = z & ~first
        q = np.where(first, Z[t], np.where(upd, q + a * (Z[t] - q), q))
        iv = np.where(first, 1.0, np.where(upd, iv + a * ((t - last) - iv), iv))
        last = np.where(z, t, last)
        cr[t] = q / iv * (1 - a / 2)
        p = p + a * (z.astype(float) - p)
        qq = np.where(z, qq + b * (Z[t] - qq), qq)
        tp[t] = p; tq[t] = qq; tr[t] = p * qq
    return cr, tr, tp, tq


def phase_before(O):
    """每一天「距上一次出库过了几天」(看的是这天之前; 没出库过记成很大的数)"""
    T, n = O.shape
    ph = np.full((T, n), 10 ** 6, dtype=np.int64)
    last = np.full(n, -10 ** 6, dtype=np.int64)
    A = np.arange(T)
    for t in range(T):
        ph[t] = A[t] - last
        last = np.where(O[t] > 0, A[t], last)
    return ph


def hazard_feats(Z, grp, dow, cap=6, a1=10.0, a2=5.0, win=56):
    """这家店的下单规律: 「今天会不会下单」取决于 距上次下单过了几天 + 今天星期几。
    按这个规律一步一步往前推 7 天, 算出未来 7 天每个商品、全店各有多大的量、预计下几天单。概率只用截止日之前的数据估计。
      全店:   p(j, w) = (历史上「距上次 j 天且星期 w」时下过单的次数 + a1 * 该星期几的平均下单率) / (出现次数 + a1)
      商品:   p(j, w) = (该商品自己的次数 + a2 * 先验) / (次数 + a2), 先验 = 该商品的下单频率 x 全店在这个 (j, w) 下的放大倍数
      单量:   该商品最近 win 天里「同一个星期几」的平均单量; 最近没在这个星期几出过库, 就用最近 win 天的总体平均单量; 再没有用全部历史
    返回 6 个 (天, 列) 矩阵: 商品的(推演量, 预计下单天数, 第 1 天下单概率), 全店的(推演量, 预计下单天数, 第 1 天下单概率)"""
    T, n = Z.shape
    ng = int(grp.max()) + 1
    W = 7
    G = np.zeros((n, ng)); G[np.arange(n), grp] = 1.0
    Oi = (Z > 0).astype(float)
    Zs = Z @ G; Os = ((Oi @ G) > 0).astype(float)
    pi, ps = phase_before(Oi), phase_before(Os)

    def expand(O, ph):
        """N[t, 列, j, w] / C[t, 列, j, w]: 截止到第 t 天(含)的累计次数"""
        j = np.minimum(ph, cap) - 1
        nc = O.shape[1]
        incN = np.zeros((T, nc, cap, W)); incC = np.zeros_like(incN)
        ok = ph < 10 ** 5
        tt, cc = np.where(ok)
        dw = np.broadcast_to(dow[:, None], (T, nc))[ok]
        incN[tt, cc, j[ok], dw] = 1.0
        incC[tt, cc, j[ok], dw] = O[ok]
        N = np.vstack([np.zeros((1, nc, cap, W)), np.cumsum(incN, axis=0)])
        C = np.vstack([np.zeros((1, nc, cap, W)), np.cumsum(incC, axis=0)])
        return N, C

    Ns, Cs = expand(Os, ps)
    m = (Cs.sum(2) + 1.0) / (Ns.sum(2) + 2.0)                                   # 各星期几的平均下单率
    ps_prob = (Cs + a1 * m[:, :, None, :]) / (Ns + a1)                          # (T+1, 店, j, w)
    days_i = np.vstack([np.zeros((1, n)), np.cumsum((pi < 10 ** 5).astype(float), axis=0)])
    days_s = np.vstack([np.zeros((1, ng)), np.cumsum((ps < 10 ** 5).astype(float), axis=0)])
    rate_i = np.vstack([np.zeros((1, n)), np.cumsum(Oi, axis=0)]) / np.maximum(days_i, 1.0)
    rate_s = np.vstack([np.zeros((1, ng)), np.cumsum(Os, axis=0)]) / np.maximum(days_s, 1.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        lift = np.clip(ps_prob / rate_s[:, :, None, None], 0, 4)
    if n <= 400:
        Ni, Ci = expand(Oi, pi)
        pi_prob = (Ci + a2 * rate_i[:, :, None, None] * lift[:, grp]) / (Ni + a2)
    else:
        pi_prob = rate_i[:, :, None, None] * lift[:, grp]
    ohw = np.eye(W)[dow]

    def sizes(Zx, Ox):
        """平均单量: (各星期几的最近 win 天平均, 最近 win 天总体平均, 全部历史平均)"""
        ZW = np.einsum("tn,tw->tnw", Zx, ohw); OW = np.einsum("tn,tw->tnw", Ox, ohw)
        cZ = np.vstack([np.zeros((1,) + ZW.shape[1:]), np.cumsum(ZW, axis=0)])
        cO = np.vstack([np.zeros((1,) + OW.shape[1:]), np.cumsum(OW, axis=0)])
        lo = np.maximum(np.arange(T) + 1 - win, 0)
        wZ = cZ[np.arange(T) + 1] - cZ[lo]; wO = cO[np.arange(T) + 1] - cO[lo]
        cz = np.cumsum(Zx, axis=0); co = np.cumsum(Ox, axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            return (wZ / np.where(wO > 0, wO, np.nan),
                    wZ.sum(2) / np.where(wO.sum(2) > 0, wO.sum(2), np.nan),
                    cz / np.where(co > 0, co, np.nan))

    def simulate(prob, ph, sz_w, sz_all, life):
        """prob[t, 列, j, w]: 截止日 t 时用的概率"""
        nc = prob.shape[1]
        out = [np.full((T, nc), np.nan) for _ in range(3)]
        for t in range(T - 7):
            valid = ph[t] < 10 ** 5
            q = np.zeros((nc, cap))
            q[np.arange(nc), np.clip(np.minimum(ph[t + 1], cap) - 1, 0, cap - 1)] = 1.0     # 第 t+1 天距上次下单几天(已知)
            pred = np.zeros(nc); num = np.zeros(nc)
            for k in range(1, 8):
                w = dow[t + 1 + k - 1] if False else dow[t + k]
                pp = prob[t][:, :, w]
                pk = (q * pp).sum(1)                                                      # 这一天下单的概率
                if k == 1:
                    first = pk.copy()
                sw = sz_w[t][:, w]; sa = sz_all[t]
                s = np.where(np.isfinite(sw) & (sw > 0), sw, np.where(np.isfinite(sa) & (sa > 0), sa, life[t]))
                pred += pk * s
                num += pk
                qn = np.zeros_like(q)
                qn[:, 0] = pk                                                             # 下了单 -> 明天距上次 1 天
                qn[:, 1:] = q[:, :-1] * (1 - pp[:, :-1])                                  # 没下单 -> 距上次 +1 天
                qn[:, -1] += q[:, -1] * (1 - pp[:, -1])
                q = qn
            for o, v in zip(out, (pred, num, first)):
                o[t, valid] = v[valid]
        return out

    return tuple(simulate(pi_prob, pi, *sizes(Z, Oi)) + simulate(ps_prob, ps, *sizes(Zs, Os)))


# ----------------------------------------------------------------- 特征
def make_features(P, grp, itm):
    """P: 完整日历 x 序列 的日出库量。所有特征在第 t 行只用 <= t 的数据。"""
    idx = P.index
    T, n = P.shape
    Z = np.nan_to_num(P.values, nan=0.0)
    O = (Z > 0).astype(float)
    A = np.arange(T)
    dow = idx.dayofweek.values
    F = {}

    def put(k, v):
        F[k] = np.asarray(v, dtype=np.float32)

    first = np.argmax(O > 0, axis=0); has = O.sum(axis=0) > 0        # 每个商品第一次出库的行号 / 有没有出库过

    # 近期滞后
    for k in (1, 2, 3):
        put(f"q{k}", lag(Z, k))
    for w in (7, 14, 28):
        put(f"s{w}", rsum(Z, w))
    for w in (56, 84):
        put(f"s{w}", exist_sum(Z, first, w))                         # 只按商品实际存在的日子算, 见 exist_sum
    for w in (7, 14, 28):
        put(f"n{w}", rsum(O, w))
    # 星期规律: W4[t] = 之前 4 周里与第 t 天同一个星期几的出库量平均, 不含第 t 天本身, 只用到 t-7 及更早的数据。
    # 所以站在截止日 t 往后看, 未来第 k 天(t+k)的这个值现在就能算出来。
    # 2026-12-10 更正: 原来写的是 Z + lag(Z,7) + lag(Z,14) + lag(Z,21), 含当天, 等于把未来 7 天的出库量算进了特征。
    W4 = (lag(Z, 7) + lag(Z, 14) + lag(Z, 21) + lag(Z, 28)) / 4
    # 同星期前 8 周平均: 只看这个星期几在商品第一次出库之后出现过的那几次(不满 8 次就按实际的次数平均)
    num = np.zeros_like(Z); den = np.zeros_like(Z)
    for j in range(1, 9):
        okj = (A[:, None] - 7 * j) >= first[None, :]
        num += np.where(okj, lag(Z, 7 * j), 0.0); den += okj
    with np.errstate(invalid="ignore", divide="ignore"):
        W8 = np.where(den > 0, num / np.maximum(den, 1), np.nan)
    w4 = [lead_known(W4, k) for k in range(1, 8)]
    for k in range(1, 8):
        put(f"wk{k}", w4[k - 1])
    put("swm4", sum(w4))
    put("swm8", sum(lead_known(W8, k) for k in range(1, 8)))
    put("wk_max4", np.max(w4, axis=0)); put("wk_min4", np.min(w4, axis=0))
    # 趋势
    for w in (7, 28, 56):
        put(f"r{w}", F[f"s{w}"] / w)
    put("trend", safe_div(F["r7"], F["r28"]))
    put("trend2", safe_div(F["r28"], F["r56"]))
    put("freq28", F["n28"] / 28)
    # 下单节奏
    last = np.maximum.accumulate(np.where(O > 0, A[:, None], -1), axis=0)         # 到第 t 天为止(含当天)最近一次出库是哪一天
    with np.errstate(invalid="ignore"):
        gap = np.where(last >= 0, A[:, None] - last, np.nan)                      # 距上一次出库过了几天(当天出库就是 0)
    put("dsl", np.minimum(gap, 35))
    put("last_qty", pd.DataFrame(np.where(O > 0, Z, np.nan)).ffill().values)
    # 上一个下单间隔 = 最近两次出库之间隔了几天。只在出库日当天算得出来(那天之前的上一次出库), 之后沿用
    # (2026-12-18 更正: 原来取的是出库当天的 gap, 而当天 gap 恒为 0, 所以这个特征一直是 0)
    last1 = np.vstack([np.full((1, n), -1), last[:-1]])                            # 到前一天为止最近的一次出库
    last2 = np.maximum.accumulate(np.where(O > 0, last1, -1), axis=0)             # 最近一次出库之前的那一次出库
    with np.errstate(invalid="ignore"):
        pg = np.where((O > 0) & (last2 >= 0), last - last2, np.nan)
    put("prev_gap", np.minimum(pd.DataFrame(pg).ffill().values, 35))
    put("avg_size28", safe_div(F["s28"], F["n28"]))
    # 「平时卖多少」的另外几种估法
    for sp in (7, 14, 28):
        put(f"e{sp}", ewm_from_first(Z, first, has, sp))                       # 从第一次出库那天开始算, 见 ewm_from_first
    # 最近 8 个完整周的中位数和波动: 第 0 周 = 刚结束的那一周(t-6 ~ t)。只用整周都在商品第一次出库之后的那些周,
    # 商品还不存在的周不参与(不当成 0), 和 posblk8、可用周数是一个口径。
    # (2026-12-18 更正两次: 先是 range(1, 9) 取成了第 2~9 周; 改对位置后仍把不存在的周当成 0)
    wk = rsum(Z, 7)
    Wk = np.stack([lag(wk, 7 * j) for j in range(8)])
    V = np.stack([(A[:, None] - 7 * j - 6) >= first[None, :] for j in range(8)])
    wv = np.where(V, Wk, np.nan)
    with np.errstate(all="ignore"):
        put("med8", np.nanmedian(wv, axis=0))
        mw = np.nanmean(wv, axis=0)
        put("cv8", np.where(V.sum(0) >= 2, np.nanstd(wv, axis=0) / np.where(mw > 0, mw, np.nan), np.nan))
    cr, tsb_rate, tsb_p, tsb_q = croston_feats(Z)
    put("cr_rate", cr); put("tsb_rate", tsb_rate); put("tsb_p", tsb_p); put("tsb_q", tsb_q)
    # 同一家店
    ng = int(grp.max()) + 1
    G = np.zeros((n, ng)); G[np.arange(n), grp] = 1.0
    S = Z @ G
    So = ((Z > 0).astype(float) @ G > 0).astype(float)                       # 这家店这一天有没有出库

    def per_store(v):                                                        # (T, 店) 的店级序列摊回每一列
        out = np.full((T, n), np.nan)
        for g in range(ng):
            out[:, grp == g] = v[:, g:g + 1]
        return out

    s7, s28 = rsum(S, 7), rsum(S, 28)
    put("store_r7", per_store(s7) / 7)
    put("store_r28", per_store(s28) / 28)
    put("store_trend", safe_div(F["store_r7"], F["store_r28"]))
    put("store_n7", per_store(rsum(So, 7)))
    sdsl = np.full((T, ng), np.nan)
    for g in range(ng):
        sl = np.maximum.accumulate(np.where(So[:, g] > 0, A, -1))
        with np.errstate(invalid="ignore"):
            sdsl[:, g] = np.where(sl >= 0, A - sl, np.nan)
    put("store_dsl", per_store(sdsl))
    put("store_t", S[:, grp])
    put("share28", safe_div(F["s28"], s28[:, grp]))
    # 同一个商品在所有店合起来 / 别的店
    ni = int(itm.max()) + 1
    I = np.zeros((n, ni)); I[np.arange(n), itm] = 1.0
    SI7, SI28 = rsum(Z @ I, 7), rsum(Z @ I, 28)
    put("itm_r28", SI28[:, itm] / 28)
    put("itm_share28", safe_div(F["s28"], SI28[:, itm]))
    put("oth_itm_r7", (SI7[:, itm] - F["s7"]) / 7)
    put("oth_itm_r28", (SI28[:, itm] - F["s28"]) / 28)
    put("oth_n", np.repeat((I.sum(0) - 1)[itm][None, :].astype(float), T, 0))
    put("oth_store_r7", np.repeat(rsum1(Z.sum(axis=1), 7)[:, None], n, 1) / 7 - F["store_r7"])
    put("oth_store_r28", np.repeat(rsum1(Z.sum(axis=1), 28)[:, None], n, 1) / 28 - F["store_r28"])
    # 下单规律推演
    hz_q, hz_n, hz_p1, shz_q, shz_n, _ = hazard_feats(Z, grp, dow)
    put("hz_pred", hz_q); put("hz_n", hz_n); put("hz_p1", hz_p1)                 # 商品: 推演的 7 天量、预计下几天单、明天下单概率
    put("store_hz_pred", per_store(shz_q)); put("store_hz_n", per_store(shz_n))  # 全店: 推演的 7 天量、预计下几天单
    # 序列自身
    age = (A[:, None] - first[None, :]).astype(float); age[:, ~has] = np.nan    # 距第一次出库过了几天(第一次出库那天是 0)
    put("age", age)
    cz = np.cumsum(Z, axis=0); cn = np.cumsum(O, axis=0)
    listed = age + 1                                                              # 上市几天: 第一次出库那天算第 1 天
    put("life_rate", safe_div(cz, listed))                                       # (2026-12-18 更正: 原来分母是 age, 少算一天)
    put("life_avg_size", safe_div(cz, cn))
    put("life_wknd", safe_div(np.cumsum(Z * (dow[:, None] >= 5), axis=0), cz))
    put("life_freq", safe_div(cn, listed))
    # 整箱多少件: 每个商品截至第 t 天, 历次出库量的最大公约数。一天一天往累计, 只用 <= t 的数据。
    # (2026-12-10 更正: 原来是用全部历史一次算出一个数, 带一点未来信息)
    g = np.zeros(n, dtype=np.int64)
    pack_hist = np.full((T, n), np.nan)
    for t in range(T):
        g = np.gcd(g, np.round(Z[t] * 1000).astype(np.int64))       # gcd(g, 0) = g, 没出库的日子不变
        pack_hist[t] = np.where(g > 0, g / 1000.0, np.nan)
    put("pack", pack_hist)
    put("item", np.repeat(itm[None, :].astype(float), T, 0))
    put("series", np.repeat(np.arange(n, dtype=float)[None, :], T, 0))
    put("store", np.repeat(grp[None, :].astype(float), T, 0))
    # 日历(未来 7 天窗口里有多少天是节假日/节前/月末...)
    for k, v in calendar(idx).items():
        if k != "hol":
            put(k, np.repeat(np.asarray(v, dtype=float)[:, None], n, 1))
    return F, Z, O


def prep(P, min_hist=28, min_item_days=None):
    """造好全部特征 + 目标 + 基线。P 的列是 (店, 商品) 的两层索引。
    哪些格子能用(valid[t, c]): 到第 t 天为止已经出库满 min_item_days 天(只看第 t 天及以前的), 并且第一次出库之后至少过了 min_hist 天。
    min_item_days 没传的话, 用 wide() 记在 P.attrs 里的那个(默认 10)。
    (2026-12-18 更正: 原来只看「第一次出库之后过了 28 天」, 而面板又是按全部历史筛的, 所以当时出库还不满 10 天的商品也被拿来预测)"""
    if min_item_days is None:
        min_item_days = P.attrs.get("min_item_days", 10)
    st = P.columns.get_level_values(0).to_numpy()
    it = P.columns.get_level_values(1).to_numpy()
    stores, grp = np.unique(st, return_inverse=True)
    items, itm = np.unique(it, return_inverse=True)
    F, Z, O = make_features(P, grp, itm)
    T, n = Z.shape
    A = np.arange(T)
    first = np.argmax(O > 0, axis=0)
    days_so_far = np.cumsum(O, axis=0)                       # [t, c] = 到第 t 天为止(含当天)一共出库过几天
    valid = (A[:, None] >= first[None, :] + min_hist) & (days_so_far >= min_item_days)
    cz7 = np.cumsum(np.vstack([np.zeros((1, n)), Z]), axis=0)
    y = np.full((T, n), np.nan)
    y[:-7] = cz7[8:] - cz7[1:-7]                                              # 目标: t+1 ~ t+7 的合计
    B = {"m4": F["s28"] / 4, "m8": F["s56"] / 8, "swm4": F["swm4"], "swm8": F["swm8"], "s7": F["s7"],
         "med4": np.median(np.stack([lag(rsum(Z, 7), 7 * j) for j in range(4)]), axis=0), "hz": F["hz_pred"]}   # 近 4 周中位数: 最近 4 个完整周
    return dict(P=P, idx=P.index, stores=stores, grp=grp, items=items, itm=itm, F=F, y=y, Z=Z, O=O, valid=valid, B=B,
                min_item_days=min_item_days)


# ----------------------------------------------------------------- 回测
def cutoffs(pr, n_weeks=52, off=0, step=7):
    """截止日: 最后一个满足 t+7 正好是最后一天; 往前每 step 天一个"""
    T = len(pr["idx"])
    last = T - 8 - off
    c = np.array([last - step * k for k in range(n_weeks - 1, -1, -1)])
    return c[c >= 0]


def evalp(pr, feats, params, n_weeks=52, off=0, refit_every=1, train_step=1, seed=42, seeds=None,
          target=None, h=7, threads=8, ratio=False, level="swm4", weight_level=False):
    """滚动回测。
    feats: 用哪些特征;  target: 只评估哪家店(None = 全部列);  h: 预测未来几天
    ratio=True:「相对水平」模式 —— 目标 = 未来 7 天 / 水平(默认 = 同星期前 4 周平均), 数量类特征都除以水平, 样本权重 = 水平。
              这样 L1 损失 x 权重 正好是数量口径的绝对误差; 不同规模的商品/门店可以放在一起学。"""
    F, y, valid, B, idx, grp, stores = pr["F"], pr["y"], pr["valid"], pr["B"], pr["idx"], pr["grp"], pr["stores"]
    F = dict(F)
    if ratio or weight_level:                                   # weight_level: 只按水平加权, 目标和特征不除以水平
        base = {"swm4": F["swm4"], "m4": F["s28"] / 4, "e14": F["e14"], "mix": 0.5 * F["swm4"] + 0.25 * F["s28"]}[level]
        lvl = base.astype(np.float64)
        alt = np.maximum(F["s56"] / 8, F["life_rate"] * 7 * 0.1)          # 最近 4 周没出库的, 用更长的窗口兜底
        lvl = np.where(lvl > 0, lvl, alt)
        lvl = np.where(np.isfinite(lvl) & (lvl > 0), lvl, 1.0)
        lvl = np.minimum(lvl, 1e9)
        if ratio:
            for f in RATIO_FEATS:
                if f in F:
                    F[f + "_rel"] = F[f] / lvl
            feats = [(f + "_rel") if f in RATIO_FEATS else f for f in feats]
    p = dict(objective="tweedie", tweedie_variance_power=1.2, n_estimators=300, learning_rate=0.05, num_leaves=15,
             min_data_in_leaf=60, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
             verbose=-1, seed=seed, num_threads=threads)
    p.update(params or {})
    vte = valid if target is None else (valid & (grp == list(stores).index(target))[None, :])
    cat_idx = [i for i, f in enumerate(feats) if f in CATS]
    cut = cutoffs(pr, n_weeks, off)
    out, imps = [], []
    for f0 in range(0, len(cut), refit_every):
        cc = cut[f0: f0 + refit_every]
        # 只用「答案在截止日之前就完整结束」的行训练: 第 t 行的答案是 t+1 ~ t+h, 要求 t+h <= 截止日
        days = np.arange(0, cc[0] - h + 1, train_step)
        ri, ci = np.where(valid[days]); tt = days[ri]
        ok = np.isfinite(y[tt, ci]); tt, ci = tt[ok], ci[ok]
        X = np.column_stack([F[f][tt, ci] for f in feats]); ytr = y[tt, ci]
        ri, cj = np.where(vte[cc]); tc = cc[ri]
        ok = np.isfinite(y[tc, cj]); tc, cj = tc[ok], cj[ok]
        Xt = np.column_stack([F[f][tc, cj] for f in feats])
        if len(ytr) < 200 or len(tc) == 0:
            continue
        w = lvl[tt, ci] if (ratio or weight_level) else None
        if ratio:
            ytr = ytr / lvl[tt, ci]
        pred = np.zeros(len(tc))
        for sd in (seeds or [seed]):
            mdl = lgb.LGBMRegressor(**dict(p, seed=int(sd)))
            if cat_idx:
                X[:, cat_idx] = np.nan_to_num(X[:, cat_idx]); Xt[:, cat_idx] = np.nan_to_num(Xt[:, cat_idx])
            mdl.fit(X, ytr, categorical_feature=cat_idx, sample_weight=w)
            pred += np.maximum(mdl.predict(Xt), 0)
            imps.append(pd.Series(mdl.booster_.feature_importance(importance_type="gain"), index=feats))
        if ratio:
            pred = pred * lvl[tc, cj]                                     # 相对量 x 水平 = 出库量
        d = pd.DataFrame({"t": tc, "col": cj, "y": y[tc, cj], "ml": pred / len(seeds or [1]), "fold": f0 // refit_every})
        for k, v in B.items():
            d[k] = v[tc, cj]
        out.append(d)
    if not out:                                                    # 历史太短, 一个截止日都跑不出来
        return None
    R = pd.concat(out, ignore_index=True)
    R["date"] = idx[R["t"].values]
    R["store"] = np.asarray(stores)[grp[R["col"].values]]
    R["item"] = pr["items"][pr["itm"][R["col"].values]]
    R.attrs["imp"] = {k: float(v) for k, v in pd.concat(imps, axis=1).mean(axis=1).sort_values(ascending=False).items()}   # 特征重要性(存成普通字典)
    R.attrs["n_series"] = int(R["col"].nunique()); R.attrs["n_cut"] = int(R["t"].nunique())
    return R


def score(R, cols=None):
    """逐个商品的 7 天合计 WAPE / 全店 7 天合计 WAPE / 预测总量偏差"""
    cols = cols or ["ml"] + BASE
    S = R.groupby(["t", "col"], as_index=False)[["y"] + cols].sum()
    st = R.groupby("t", as_index=False)[["y"] + cols].sum()
    o = pd.DataFrame({"逐个商品": {c: np.abs(S[c] - S["y"]).sum() / S["y"].sum() for c in cols},
                      "全店": {c: np.abs(st[c] - st["y"]).sum() / st["y"].sum() for c in cols},
                      "总量偏差": {c: S[c].sum() / S["y"].sum() - 1 for c in cols}})
    return o.loc[cols]
