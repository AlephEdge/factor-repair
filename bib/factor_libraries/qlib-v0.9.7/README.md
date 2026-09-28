# Qlib Alpha158：完整因子库与统一 5 日版本

来源：Microsoft Qlib v0.9.7，MIT 授权。官方文件原样保存，校验和见 `source.json`。

- `loader.py`：完整官方定义；`ops.py`、`rolling.pyx`：官方算子实现。
- [完整 158 个公式](Alpha158_complete_158.json)：默认 5、10、20、30、60 日窗口，全部保存。
- [统一 5 日的 42 个公式](Alpha158_all_categories_5day_42.json)：实验使用版本，保留全部类别和 VWAP。

42 = 9 个 K 线特征 + 4 个当期价格特征 + 29 个 5 日滚动指标。只有滚动指标统一为 5 日；当期价格与 K 线定义不改变。没有按收益筛选，也不把窗口展开后相近的公式算成新的类别。

这是 Qlib 官方定义的单窗口投影。AlphaBench 使用过另行整理、排除 VWAP 的种子表，我们没有照搬其改写。

## 实验使用的全部公式

| 因子 | 含义 | 官方表达式 |
|---|---|---|
| KMID | 实体收益：(收盘-开盘)/开盘 | `($close-$open)/$open` |
| KLEN | 日内振幅：(最高-最低)/开盘 | `($high-$low)/$open` |
| KMID2 | 实体占全天振幅的比例 | `($close-$open)/($high-$low+1e-12)` |
| KUP | 上影线长度/开盘价 | `($high-Greater($open, $close))/$open` |
| KUP2 | 上影线占全天振幅的比例 | `($high-Greater($open, $close))/($high-$low+1e-12)` |
| KLOW | 下影线长度/开盘价 | `(Less($open, $close)-$low)/$open` |
| KLOW2 | 下影线占全天振幅的比例 | `(Less($open, $close)-$low)/($high-$low+1e-12)` |
| KSFT | 收盘相对日内中点的位置，以开盘价归一化 | `(2*$close-$high-$low)/$open` |
| KSFT2 | 收盘相对日内中点的位置，以全天振幅归一化 | `(2*$close-$high-$low)/($high-$low+1e-12)` |
| OPEN0 | 当日开盘价/收盘价 | `$open/$close` |
| HIGH0 | 当日最高价/收盘价 | `$high/$close` |
| LOW0 | 当日最低价/收盘价 | `$low/$close` |
| VWAP0 | 当日成交量加权均价/收盘价 | `$vwap/$close` |
| ROC5 | 5日前收盘价/当前收盘价 | `Ref($close, 5)/$close` |
| MA5 | 5日平均收盘价/当前收盘价 | `Mean($close, 5)/$close` |
| STD5 | 5日价格样本标准差/当前收盘价 | `Std($close, 5)/$close` |
| BETA5 | 5日价格对时间的回归斜率/当前收盘价 | `Slope($close, 5)/$close` |
| RSQR5 | 5日价格线性趋势的拟合优度 | `Rsquare($close, 5)` |
| RESI5 | 当前价格相对5日线性趋势的残差/收盘价 | `Resi($close, 5)/$close` |
| MAX5 | 5日最高价/当前收盘价 | `Max($high, 5)/$close` |
| MIN5 | 5日最低价/当前收盘价 | `Min($low, 5)/$close` |
| QTLU5 | 5日收盘价80%分位数/当前收盘价 | `Quantile($close, 5, 0.8)/$close` |
| QTLD5 | 5日收盘价20%分位数/当前收盘价 | `Quantile($close, 5, 0.2)/$close` |
| RANK5 | 当前收盘价在最近5日中的百分位排名 | `Rank($close, 5)` |
| RSV5 | 当前收盘价在5日最高最低价区间的位置 | `($close-Min($low, 5))/(Max($high, 5)-Min($low, 5)+1e-12)` |
| IMAX5 | 5日最高价首次出现的位置/5（最早位置为1） | `IdxMax($high, 5)/5` |
| IMIN5 | 5日最低价首次出现的位置/5（最早位置为1） | `IdxMin($low, 5)/5` |
| IMXD5 | 5日最高价和最低价首次出现的位置差/5 | `(IdxMax($high, 5)-IdxMin($low, 5))/5` |
| CORR5 | 5日收盘价与log(成交量+1)的相关性 | `Corr($close, Log($volume+1), 5)` |
| CORD5 | 5日价格比率与log(成交量比率+1)的相关性 | `Corr($close/Ref($close,1), Log($volume/Ref($volume, 1)+1), 5)` |
| CNTP5 | 最近5日收盘价上涨的比例 | `Mean($close>Ref($close, 1), 5)` |
| CNTN5 | 最近5日收盘价下跌的比例 | `Mean($close<Ref($close, 1), 5)` |
| CNTD5 | 最近5日上涨和下跌天数的比例差 | `Mean($close>Ref($close, 1), 5)-Mean($close<Ref($close, 1), 5)` |
| SUMP5 | 5日上涨价格变动占总绝对变动的比例 | `Sum(Greater($close-Ref($close, 1), 0), 5)/(Sum(Abs($close-Ref($close, 1)), 5)+1e-12)` |
| SUMN5 | 5日下跌价格变动占总绝对变动的比例 | `Sum(Greater(Ref($close, 1)-$close, 0), 5)/(Sum(Abs($close-Ref($close, 1)), 5)+1e-12)` |
| SUMD5 | 5日上涨与下跌价格变动之差/总绝对变动 | `(Sum(Greater($close-Ref($close, 1), 0), 5)-Sum(Greater(Ref($close, 1)-$close, 0), 5))/(Sum(Abs($close-Ref($close, 1)), 5)+1e-12)` |
| VMA5 | 5日平均成交量/当前成交量 | `Mean($volume, 5)/($volume+1e-12)` |
| VSTD5 | 5日成交量样本标准差/当前成交量 | `Std($volume, 5)/($volume+1e-12)` |
| WVMA5 | 5日绝对收益率乘成交量的标准差/均值 | `Std(Abs($close/Ref($close, 1)-1)*$volume, 5)/(Mean(Abs($close/Ref($close, 1)-1)*$volume, 5)+1e-12)` |
| VSUMP5 | 5日成交量增加占总绝对变动的比例 | `Sum(Greater($volume-Ref($volume, 1), 0), 5)/(Sum(Abs($volume-Ref($volume, 1)), 5)+1e-12)` |
| VSUMN5 | 5日成交量减少占总绝对变动的比例 | `Sum(Greater(Ref($volume, 1)-$volume, 0), 5)/(Sum(Abs($volume-Ref($volume, 1)), 5)+1e-12)` |
| VSUMD5 | 5日成交量增加与减少之差/总绝对变动 | `(Sum(Greater($volume-Ref($volume, 1), 0), 5)-Sum(Greater(Ref($volume, 1)-$volume, 0), 5))/(Sum(Abs($volume-Ref($volume, 1)), 5)+1e-12)` |

## 数据与边界

公式输出保留原方向，等待完整输入窗口后计算；下一交易日使用，只在当时可用股票中排名。常数窗口的相关系数和回归拟合优度按 Qlib 规则记为缺失，不填造有效值。
作者数据使用其调整后的 VWAP；BaoStock 从原始成交额/成交股数计算均价，再乘与 OHLC 一致的价格调整比例。
新增 42 因子的研究面板和配置与旧 18 因子样例分开存放。基础库定义不消耗 LLM 提案预算；修复表达式按实际展开树限制复杂度，重命名不会清零。
