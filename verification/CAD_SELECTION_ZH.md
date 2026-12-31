# 40 mm 稳健研究样件的功能复核

**保留六款 STOP 布局及其原始几何键。圆形聚流器、复杂聚流器、复杂旋转器仅供研究对照，暂缓按功能达标件放行。** 其余三件通过归档的四网格离散筛选。几何和文件检验通过、离散模型筛选通过、实物性能确认是三个独立结论。本次未新增流场计算或实物测量。

## 标称条件与判据

阵列 40 × 40 mm，50 × 50 单元，节距 800 μm。标称板距和柱高均为 1,600 μm，顶隙为零。深度平均模型的板阻系数为 $12(a/H)^2=3$。在同一网格、同一标称条件下，隐身器取外场损失 $E$，聚流器取 $|G-G^*|$，旋转器取旋角与目标角间的最短绝对角差（度）。圆形与复杂聚流器的目标分别为 $1.5$ 和 $\exp(0.5)$，圆形与复杂旋转器的目标分别为 60° 和 22.5°。记上述损失为 $F$。

[稳健归档](data/robust_40mm_metrics.json) 取 M30 和 M40 各 57 个状态，W 为两网格 114 条记录的最大 L。后续[严格复核](https://github.com/dudaxing/Complex-shaped-hydrodynamic-metamaterials/blob/01f3a33964ae525ebc73c81ea287bb025a0222b6/verification/RESTORE_ZH.md#L13-L16) 再加入 M50 和 M60 各 16 个状态，每件共 146 个状态。相同面内源的不同顶隙可共享计算，不能按 146 次独立试验解读。几何取含标称的 30 个状态，和流动状态分开计数。

严格判据要求 M50、M60 均满足标称 $F_M \le F_{M,\mathrm{fab}}$。其中 `fab` 为历史制造优化对照，和 CAD 的矩形基准不同。本批六件其余严格判据均通过。下表列出 [完整记录](data/cad_reconfirm.json) 的标称损失，每格依次为样件值与同网格 `fab` 值。

| 样件 | 变体与几何键前缀 | M50 | M60 | 四网格复核 |
|---|---|---:|---:|---|
| 圆形隐身器 | refine / 92bdc6bc | 0.008122 / 0.011734 | 0.012040 / 0.015635 | 通过 |
| 圆形聚流器 | lead / cbb8ede9 | 0.004053 / 0.009055 | 0.006910 / 0.005700 | M60 超限 |
| 圆形旋转器 | refine / ec838de3 | 1.864819 / 3.205822 | 1.775102 / 3.152634 | 通过 |
| 复杂隐身器 | refine / 471b1a7e | 0.011350 / 0.016524 | 0.011804 / 0.017998 | 通过 |
| 复杂聚流器 | best / a225dff0 | 0.002620 / 0.006877 | 0.006085 / 0.003484 | M60 超限 |
| 复杂旋转器 | guard / 151d97ce | 0.132419 / 0.126090 | 0.145206 / 0.142090 | 两网格超限 |

## 三件暂缓的依据

- **圆形与复杂聚流器。** M60 的功能损失比分别为 1.2122 和 1.7465。两件在[整机三维求解清单](https://github.com/dudaxing/Complex-shaped-hydrodynamic-metamaterials/blob/01f3a33964ae525ebc73c81ea287bb025a0222b6/verification/data/lid_full_costs.csv) 中按器件、完整截面键及 1,600 μm 板距匹配均为零。其他截面的三维结果不能证明这两件短柱和顶隙响应达标。后续应以各自几何键和相同背景做无隙、短柱的三维配对，保留装配后的实测顶隙与核心增益。
- **复杂旋转器。** `guard` 在 M30、M40 通过，M50 至 M80 各网格均超限。候选 U0（`coupled0`，`0aee2dad`）通过 M50、M60、M80，M70 却仍超限。在相同标称条件下，二者在[贴体有限元](https://github.com/dudaxing/Complex-shaped-hydrodynamic-metamaterials/blob/01f3a33964ae525ebc73c81ea287bb025a0222b6/verification/LID_LIMIT_ZH.md) 的 P8、P12、P16、P20、P24 及三种 P16 变体上均超限。M 和 P 的编号对应不同离散，不能按数字直接等同。保留原布局供对照，不将 U0 的四网格通过结论转给本件。
- [柱高和顶隙联合选型](https://github.com/dudaxing/Complex-shaped-hydrodynamic-metamaterials/blob/01f3a33964ae525ebc73c81ea287bb025a0222b6/verification/LID_ZH.md) 中，这三款在预定自适应组的联合候选池内各为 0/21 通过。结论仅限该组、有限候选及离散模型，不证明连续设计空间或真实器件不可行。该研究选中的圆形旋转器和复杂隐身器为 1,680 μm 方案，本批未引入。

## 从历史提交核验

在源码根目录执行。若本地缺少研究提交，先运行 `git fetch origin research/robust-3d-archive`。导出器使用主线紧凑记录，无需网络。

```bash
python -B -m verification.cad_reconfirm
python -B -m unittest verification.test_cad_reconfirm
```

[复核程序](cad_reconfirm.py) 用 `git show` 读取固定提交 `01f3a33964ae525ebc73c81ea287bb025a0222b6`，核对 STOP 优选的六套数组、几何极值、各网格状态数、低网格标称指标与最坏值，按高网格标称增益、角度或外场重算 F，再核对严格判定和后续研究记录。输出仅在显式添加 `--write` 时更新。逐件 `entry_sha256` 对原归档的完整器件对象按排序键、无空白、禁止非有限数值的 JSON 计算。它绑定二维表内容，不能独立验证二维求解精度。
