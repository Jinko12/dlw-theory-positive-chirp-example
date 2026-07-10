# ECHO2D 数值尾场系统(取代解析 Ng 理论)

2026-07-02 起,`dba_param_design.ipynb` / `s2e_all_byone.ipynb` / `dba_impactz_simulation.ipynb`
中 DLW 介质管 dechirper "尾场 → 能量啁啾" 的路径由**解析 Ng 理论**替换为
**ECHO2D (Zagorodnov) 有限差分数值模拟**,由共享模块 `echo2d_wake.py` 驱动。

## 一分钟用法

Notebook 里(Step 3/4 已接好,无需手动调):

```python
import echo2d_wake
P_wake, echo_diag = echo2d_wake.get_echo2d_wake(P_after_B)   # 就这一行
```

- 命中缓存 → 秒级返回;`echo_diag['stale']=False`。
- 未命中 → 自动在后台启动一个新 ECHO2D 跑(**本机单核约 33 h**),当前 cell
  先用最近的已完成缓存并打印醒目警告(`stale=True`);跑完后重跑该 cell 即命中。
- 正在有匹配的跑进行时不会重复启动,会打印其进度。

## 物理链条与约定

1. 束流线密度 λ(u),u = z_max − z(束头 u=0,向尾递增)→ 写成 ECHO2D 剖面文件。
2. ECHO2D 输入模板 = 用户验证过的 `Echo_2D/input_in.txt`
   (StepZ=StepY=0.1 µm,移动窗口 5 µm,WakeIntMethod=dir,Modes=0)。
   几何 = `Echo_2D/ultrafast_node01_slim.txt`(ε_r=3.75,真空孔 r=0.24 mm,
   介质外缘/铜壁 r=0.28 mm,L=0.30 m)——由 `parse_geometry()` 解析,
   **单一事实来源**,不在任何 notebook 里手抄。
3. 输出 `round/wakeL_00.txt`(m=0 单极,s[m] vs W[V/nC],6 行表头自动处理)。
4. 加载到束流(与 2026-06 copy3 Step7b 验证过的数学一致):
   `ΔE(u)[eV] = Q[nC]·W(u)[V/nC]`,`δ = ΔE/(γ0·m_ec²)`,只改能量行。

## 缓存与匹配(`echo2d_runs/`)

每个跑一个目录:`profile.txt` + 几何快照 + `input_in.txt` + `meta.json` +
`log.txt` + `round/wakeL_00.txt`(以及 `wakeM_00_*.bin` 尾场累积快照)。

**匹配判据是物理的,不是几何相似度**:用快速 Ng 解析卷积分别预测
(当前剖面 / 缓存剖面)在当前束上的核心啁啾 h,
`|h_cur/h_cached − 1| ≤ ECHO2D_TOL_H`(默认 2%)才算命中。
定标依据(2026-07-02 实测,当前束流):

| 对比 | h [1/m] | 结论 |
|---|---|---|
| Ng, 旧 UED_c 剖面(corr≈0.89) | 467 | 剖面失配 → h 偏 **18.9%**,必须重算 |
| Ng, 当前剖面 | 555 | — |
| echo2D 实测(UED_c 剖面) | 451 | 同剖面同几何下 echo/Ng ≈ **0.97** |
| 旧解析路径(ε=2.1, L=0.35, 几何本就不符) | 602 | 替换后 h_seed 预计 → **~510**(536−26 本征) |

即:此前 "h_echo/h_analytic ≈ 0.80" 的失配主要是**旧剖面**造成的,
模型差异其实只有 ~3%。

## notebook 配置旋钮(Step 3 defs cell)

```python
ECHO2D_TOL_H = 0.02                # Ng-gate 容差
ECHO2D_ON_MISS = 'launch-nearest'  # launch-nearest / launch-error / nearest / error
ECHO2D_FORCE_NEW = False           # True = 强制新跑
```

## 当前缓存状态(2026-07-02 23:20 EDT 启动)

- `seed_UED_c_2630acb6e3` — 用户原始 Echo_2D 结果导入(旧剖面,对当前束 stale)。
- `repro_ued_c_full` — **进行中**:逐字节复现用户 UED_c 跑,用于驱动器验证
  (完成后 `round/wakeL_00.txt` 应与根目录 `wakeL_00.txt` 一致)。
- `current_beam_dd8284fff3` — **进行中**:当前束流剖面(`dba_export/P_wake.h5`
  的线密度,与 notebook 重跑的 P_after_B 剖面**精确同 key**),完成后
  notebook 即精确命中、`stale=False`。

进度:`tail -f echo2d_runs/<run>/log.txt`(每 1% 一行,全程 ≈ 3.0×10⁶ 步)。

## 集群/外部结果导入

```python
echo2d_wake.import_external_run(wake_file, profile_file, note='...')
```

## 其它

- Ng 解析理论保留在 `s2e_all_byone.ipynb` Step 7/7b 作为 cross-check
  (echo vs Ng 叠加、z-γ 相空间、h 对比),不再进入主路径。
- Notebook A 导出的 `dba_export/dba_impactz_params.json` 新增 `wake` 块
  (模型、来源 run、gate 数值、stale 标志);Notebook B 载入时打印。
- `S2E_by_one.ipynb` 是改造前 `s2e_all_byone.ipynb` 的完整快照(用户 7/2 拷贝),未改动。
- 大文件 `Ir0.txt/Iz0.txt`(电流快照,每跑 ~4 MB)已加入 `.gitignore`。
