# OZ 残差 DIIS 混合

标准 `RismEquation::OrnsteinZernike` 增加可选的有界历史残差 DIIS，覆盖 CPU 参考和 Kokkos FFT。默认 `LinearMixing` 保持单次线性更新，不分配 DIIS 网格历史。旧 `ReferenceFunctional` 选择 DIIS 时明确报错。

```cpp
request.model = SolventKernals::ModelKind::RISM3D;
request.rism_equation = SolventKernals::RismEquation::OrnsteinZernike;
// 还需提供位点、实空间或径向体相响应，以及溶质 Coulomb/LJ 参数。
request.rism_mixing = 0.1;
request.rism_iteration.acceleration = SolventKernals::RismAcceleration::DIIS;
request.rism_iteration.history = 8;
auto result = SolventKernals::evaluate(request);
```

## 数值定义

以当前直接相关函数 c、卷积结果 h 和闭合函数 `excess` 形成未混合缺陷：

```
r_i = excess(-u/kBT + h_i - c_i) - h_i
p_i = c_i + beta*r_i                       // beta = rism_mixing
B_ij = sum_all_sites_and_cells r_i * r_j    // 全局网格求和
alpha = argmin alpha^T(B + lambda*I)alpha, subject to sum(alpha)=1
c_next = sum_i alpha_i * p_i
lambda = regularization * max(diag(B))
```

残差 Gram 矩阵和约束外推是 DIIS 的基础；作为公开实现参考，[PySCF DIIS](https://github.com/pyscf/pyscf/blob/master/pyscf/lib/diis.py) 使用残差内积及带约束的小系统生成外推系数。本库独立实现上述带对角正则化的阻尼变体，没有复制或链接 PySCF、SUNDIALS 的代码。该变体未声明为 Amber/NWChem 特定 MDIIS 参数或重启策略的复现。

历史中的残差以每次全局最大缺陷 sigma_i 归一化为 `e_i=r_i/sigma_i`，缓存 `G_ij=<e_i,e_j>`。求解前按共同参考 sigma 恢复 `B_ij/sigma^2=G_ij*(sigma_i/sigma)*(sigma_j/sigma)`，再除以最大对角线。这样不会直接平方很大的原始残差，也不会将不同迭代误作同等归一化权重。小型正定系统使用 Cholesky 解 `y=(B+lambda*I)^-1*1`，令 `alpha=y/sum(y)`；正则化为正，病态或非有限求解回退到当前线性更新。

收敛仍由原 OZ 方程的全局最大缺陷与 `convergence_threshold` 比较，不以外推步长或历史残差预测代替。模型自由能、核梯度、Hessian 和反应势公式保持同一收敛态定义。

## 控制选项

| 字段 | 默认值 | 行为 |
| --- | --- | --- |
| acceleration | LinearMixing | 显式选择 DIIS 开启历史 |
| history | 8 | 2–16 个阻尼映射/残差对；循环替换最旧历史 |
| warmup | 2 | 初始和每次历史重启后，先进行该数量的线性更新；外推还要求至少两个历史 |
| regularization | 1e-10 | 正则化相对于最大 Gram 对角线，合法范围 (0,1] |
| coefficient_limit | 20 | 系数 L1 范数上限，至少为 1；超过时清空历史并线性更新 |
| restart_factor | 5 | 上一步用了外推且本步最大缺陷增长超过此倍数时，清空历史；必须大于 1 |

非有限外推候选使用本步已保存的线性映射，并清空历史。历史准备/线性映射本身非有限时明确报错。重启不是回滚，也不保证残差单调下降；闭合函数在外推后溢出仍报收敛失败。正则化、系数限制和重启只能提供数值控制，不保证任意体相响应或强相互作用收敛。

每个新求解及每个 Hessian 位移都清空逻辑历史，并重新初始化 c；底层历史缓冲区与 FFT 工作空间在同一请求内复用。历史只在当前几何的迭代中使用，不能跨几何保留未评估的缺陷。

## 工作区

位点与网格的乘积为 L、历史槽数为 m 时，两组历史需要 2mL 个 double。每步只计算新增残差与各槽的内积；网格工作 O(mL)，主机小系统 O(m³)。默认线性混合不分配这两组历史。

## 示例与诊断

`libsolvent_rism_oz_demo --xvv FILE --diis` 开启；可追加 `--diis-history`、`--diis-warmup`、`--diis-regularization`、`--diis-coefficient-limit` 和 `--diis-restart-factor`。设置项需要配合 `--diis`。示例输出算法、历史大小、控制值、成功外推次数和历史重启次数，便于按相同 XVV/网格/容差记录结果。

公共结果的 `rism_acceleration_steps`、`rism_history_restarts` 仅描述基准几何，不累计 Hessian 位移。默认线性请求返回零。
