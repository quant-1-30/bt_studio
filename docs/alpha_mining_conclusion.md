# 特征挖掘方向结论（成本闸门验证）

> 记录时间：2026-11-28　·　性质：负面结论 + 决策记录，避免重复踩坑。

## 结论（一句话）

**A 股「1-min bar + 尾盘(14:50)入场 + T+1 约束 + 约 20bps 成本」下，level 与 shape 两类特征表达均无可交易 alpha。**

## 证据

### 1. 天花板存在，但落在 level（反转），且扣成本为负

- 正样本池（T+1 涨幅 top-30%）相对补集的中位超额 ≈ **110bps**——alpha 存在；
- 但特征对 T+1 的横截面 IC 只有 **-0.03 ~ -0.10**（隔夜反转），是 A 股广为人知的隔夜反转效应；
- 最简反转多头腿（买低值组）扣 20bps 成本后净收益 **全为负**（最优 -8.6bps，见 `scripts/cost_gate.py`）。

### 2. 形状（STUMPY + DTW）无判别力

- 形状的 DTW 距离对「赢家/输家」的 AUROC 恒 ≈ **0.50**（随机）；
- 加事件算子（spike/curvature/turning_count）后，特征 IC 降到 ≈0（level 被剔除），但 AUROC 仍 ≈0.50——**形状里没有可替代的 alpha**。

### 3. 多时点 × 多周期扫描：全部合法组合为负

`scripts/cost_gate_scan.py` 扫描结果（20bps 成本）：

| 组合 | 合法性 | 底10%净收益 |
|---|---|---|
| 13:30 → 收盘（午后反弹） | ❌ T+1 同日不合法 | +10.4bps |
| 13:30 → T+1 开盘+5m | ✅ | -41.4bps |
| 14:50 → T+1 开盘+5m | ✅ | -74.3bps |
| 14:50 → T+1 收盘 | ✅ | -102.8bps |
| 14:50 → T+2 收盘 | ✅ | -86.8bps |

**唯一为正的「午后反弹」是同日的，被 T+1 禁止；合法持有到 T+1 后其收益被隔夜下杀完全吃掉。**

## 决策

1. **停止**「level / shape / pattern / 融合」在这一时点·数据粒度上的进一步投入；
2. 三个根因：隔夜负漂移（-17~-42bps）是主杀器、「买跌」多数周期是动量而非反转、午后反弹被 T+1 锁死；
3. 若未来换**数据粒度（tick 级订单簿/逐笔）**或**时点（非尾盘）**，用 `scripts/cost_gate.py` / `scripts/cost_gate_scan.py` 先过成本闸门再投入。

## 保留 vs 放弃

- **保留**（通用有效改进，与方向无关）：
  - 入口窗口匹配（`pipeline/patterns/astc.py: prepare_curves` 的 `m` 切片，把 DTW 从「任意位置子序列」改为「紧贴入场固定位置」）；
  - AUROC 判别门（`pipeline/patterns/fsm.py: contrast_gate`）；
  - `min_valid_sample_ratio` 样本量下限；
  - 宏观缓存覆盖判定（`utils/months.py: is_macro_cache_valid`）。
- **放弃**（建立在「形状有 alpha」的错误前提上）：事件算子（spike/curvature/turning_count）、形状挖掘 prompt、多特征融合。

## 工具

- `scripts/cost_gate.py`：单时点反转多头腿 + 成本闸门；
- `scripts/cost_gate_scan.py`：多时点 × 多周期 + 成本闸门（含 T+1 合法性标注）。

用法：`source scripts/start_env.sh && poetry run python scripts/cost_gate.py --month 201004 --cost 0.002`
