# 球并集 SAS 面积与解析梯度

## 定义与调用接口

`include/libsolvent/sasa.hpp` 的 `weighted_sasa()` 计算探针扩展原子球并集的暴露面积。
原子球半径为 `R_i = atomic_radii[i] + probe_radius`；`areas[i]` 是该球没有落入
其他球内部的面积，单位 Å²。这是 solvent-accessible surface（SAS），不包含
solvent-excluded surface（SES）的重入球面或环面块。

```cpp
const auto sas = libsolvent::weighted_sasa(
    molecule, atomic_radii, probe_radius, coefficients);
// sas.areas[i]: 原子 i 的暴露面积，Å²。
// sas.weighted_area: sum_i coefficients[i] * sas.areas[i]。
// sas.gradient[a]: 固定半径、探针和系数时，对原子 a 的 Cartesian 导数。
// sas.differentiable: 是否能够保证当前几何的唯一解析面积导数。
```

空 `coefficients` 表示所有系数为 1；其他情况下系数和半径各含一个条目/原子。
半径必须为正有限值，探针必须为非负有限值，系数和坐标必须有限。
`gradient` 的单位是“系数 × Å”；系数为 1 时，它是总面积的导数。
可选 `[atom_begin, atom_end)` 只计算这段原子的面积所有权贡献，但梯度仍包含
所有被这些面积影响的原子。分段结果的面积、加权面积和梯度相加可恢复全量结果。

## 球冠边界与面积积分

实现位于 `src/sasa_area.cpp`。对中心原子 i，邻居 j 的位移为
`D = r_j - r_i`，距离为 `d = |D|`，单位向量为 `e = D/d`。
部分相交时，j 覆盖 i 球上的球冠满足

\[
 n\cdot e > c,\qquad
 c=\frac{R_i^2+d^2-R_j^2}{2R_i d},\qquad s=\sqrt{1-c^2}.
\]

在 `u × v = e` 的局部正交坐标中，交圆可写为

\[
 n(\theta)=c e+s(u\cos\theta+v\sin\theta).
\]

对每个交圆，其他球冠的覆盖判据化为 `a cos(theta) + b sin(theta) > t`。
代码解析求出覆盖角区间，排序并求并集，留下未被覆盖的边界弧。
完全分离和完全包含的球直接处理，不构造交圆。邻居先按 x 坐标保守筛选，
再检查三维距离；没有保存 N×N 距离矩阵。

面积使用球面 Stokes 积分。选一个被覆盖球冠的中心为奇点 `q`，令 `p=-q`，
则暴露区域内没有奇点，面积一形式为

\[
 \omega=\frac{(p\times n)\cdot dn}{1+p\cdot n}.
\]

沿交圆正向增加 theta 时，被覆盖球冠在左侧；暴露区域取相反方向。
因此暴露立体角是所有未覆盖弧上 `-integral(omega)` 的和，乘以 `R_i²` 得到面积。
交圆上的积分化为一个常数项和 `atan2` 原函数；代码直接计算正向相位差，
避免 `tan` 的分支跳跃。此方法支持多个暴露连通分量，不需要拼接闭合轮廓，
也不通过模 4π 把失败的积分强行变成合法面积。

## Cartesian 面积导数

固定半径，某条未覆盖弧 `[a,b]` 对邻居中心的贡献为

\[
 \frac{\partial A_i}{\partial r_j}
 =R_i^2\left[(b-a)c'e-
 \frac{s}{d}\left\{u(\sin b-\sin a)+v(\cos a-\cos b)\right\}\right],
 \qquad c'=\frac{d^2-R_i^2+R_j^2}{2R_i d^2}.
\]

中心原子 i 接收该贡献的负值，其他原子只从自己的相邻交圆接收贡献。
相接弧端点移动的边界项抵消，因此不用对面积公式中的 `acos/atan2` 逐坐标求导。
该弧导数与 [Klenin 等人的原始推导](https://doi.org/10.1002/jcc.21844) 一致；
本库独立实现了角区间裁剪和 Stokes 面积积分，没有集成其软件源码。

完整交圆的横向积分精确置零；其他弧使用
`2 sin((b-a)/2) * (u cos((a+b)/2) + v sin((a+b)/2))`，避免短弧端点差分消去。
每条梯度贡献以正负对同时累加，从构造上保持平移不变性。

## 可微性与数值限制

这里的“解析”表示在非退化几何区域使用解析面积与导数公式。硬球并集不是全局 C1
空腔：内外相切、重合球、重合或互补的球冠边界可能没有唯一导数，或无法在机器
精度下可靠判定。`differentiable=false` 时，调用方不得将返回梯度当作经典导数。
SMD 请求解析梯度时会保守拒绝这种几何；相切判据可能也标记完全埋藏的无效接触。
等半径同心球只给最小原子下标分配面积，避免重复计算，但同样标记不可微。
外相切的面积导数跳跃也出现在
[Cao 等人的解析 SAS 研究](https://arxiv.org/abs/2401.10462)。

这里没有用 sigmoid 改写球冠遮蔽。相切附近的真实模型不光滑与采样点增删噪声是
不同的现象：解析积分消除了 CDS 点阵积分误差，仍保留硬球几何的真实边界。
Hessian 目前仍由梯度中心差分生成，不能据此声称解析二阶导数或全局平滑。

实现面向正常分子 Å 尺度。亚正规中心距离或极小球半径仍可能在中间计算中发生
溢出/下溢；面积或梯度不可表示时会报错，尚无跨尺度完整数值保证。

## SMD CDS 与电静力空腔

参数化且不依赖电子密度空腔的 SMD CDS 使用本接口，能量为

\[
 E_{\rm CDS}=C\sum_i\sigma_i(r)A_i(r),\qquad
 \nabla E_{\rm CDS}=C\sum_i[\sigma_i\nabla A_i+A_i\nabla\sigma_i],
\]

其中 C 将 `cal/mol` 转为公共 eV；COT 距离响应给出 `grad(sigma_i)`。
`exact_smd_cds()` 一次构造面积和固定系数面积梯度，再加 COT 系数导数。
Intrinsic 模式使用独立 CDS 范德华表加 `smd_probe_radius`（默认 0.4 Å）；
AtomProvided 模式使用 `Atom::radius + smd_probe_radius`。

电静力继续使用其独立 Coulomb 半径与 PCM 离散表面，Fibonacci 暴露 tessera
仍服务于电静力求解和固定点集的解析伴随梯度。默认 CDS 能量/梯度不再依赖
`surface_points_per_atom` 的采样积分；CDS 辅助点表面、密度驱动 CDS 和未参数化
旧 SMD 保留现有表面参考路径。密度驱动/未参数化 SMD 的梯度仍取完整能量差分。
因此解析 CDS 并不让完整 SMD 静电离散在点集增删处变成全局 C1。

## 本地核对与来源

2026-10-09 的已运行局部核对得到以下最大 Cartesian 分量绝对差：

| 核对项 | 解析梯度与能量中心差分的最大差 |
| --- | --- |
| 40 组随机球并集，固定无量纲权重 | `1.53960098004e-8 Å` |
| 完整 CPU SMD 算例 | `4.36672488516e-8 eV/Å` |
| N-C 四原子 CDS，水 | `1.18e-9 eV/Å` |
| N-C 四原子 CDS，乙腈 | `2.67e-11 eV/Å` |

这些算例支持被检查构型的导数一致性，不覆盖所有退化几何、元素/溶剂组合、
GPU 或实际多节点效率；后端全结果对比与详细运行记录由 `docs/validation.md` 汇总。

归档论文为 `下载的参考文献/sasa/klenin2011-sasa.pdf`，来自
[KIT 作者机构仓储](https://publikationen.bibliothek.kit.edu/110084051/150300225)，
588984 字节，SHA256
`9b4fe3cf57fd4063fe103828f32734034e2bd9252b63f1dec7d9ba95a951adb6`。
完整书目信息见该目录的 `README.md`。本实现没有新增第三方库；项目现有第三方
软件依赖仍由 CPM 管理。
