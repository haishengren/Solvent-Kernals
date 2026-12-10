# 反应势与外部电子结构程序

`SolvationRequest::reaction_potential_points` 是可选的 Å 坐标列表；`SolvationResult::reaction_potential` 按原顺序返回溶剂静电势，单位 eV/e，正号对应单位正元电荷的势能。空列表关闭采样。采样依赖求解后的响应，因此一次 `solve()` 返回能量、所请求的核导数以及基准几何处的势值。

```cpp
SolventKernals::SolvationRequest request;
// 先设置 molecule、solvent、model、parallel 和静电源。
request.reaction_potential_points = {{0.0, 0.0, 0.0}, {0.5, 0.0, 0.0}};
auto result = SolventKernals::evaluate(request);
// result.reaction_potential[i] 对应请求中的第 i 个坐标。
```

调用方可以把电子密度 quadrature 的位置加入列表。在固定空腔及固定核位置下，正电子数密度 n 的反馈为 `-phi`；离散输入 `electron_density[i].density` 的能量导数为 `-weight_i * phi_i`。若以 AO 矩阵耦合，电子势矩阵包含 `-sum_i weight_i * basis_mu(r_i) * basis_nu(r_i) * phi_i`，并按宿主程序单位换算。库没有执行 SCF、AO 积分或密度混合。密度驱动空腔会产生额外的面积/位置响应，这些项不在当前返回势中。

## 连续介质响应

| 求解器 | 采样系数 | 适用范围 |
| --- | --- | --- |
| SurfaceChargeApproximation | 已求得的局部表面电荷 q | IEFPCM、COSMO、SMD；串行/Kokkos |
| DenseCollocation | 原始和伴随响应平均 `q_eff = (q + A^T V)/2`，其中 q=A V | 单进程边界方程参考 |
| MatrixFree | 同一 `q_eff` | 矩阵自由边界方程 |

以下点电荷核及状态说明针对 HardSphere；SWIG 的 Gaussian 核和响应约定见
[swig_pcm.md](swig_pcm.md)。

固定空腔下 `E_el = k_e * V^T A V / 2`。离散 IEFPCM 的 A 不保证对称，故 `dE_el/dV = k_e * (A + A^T)V/2`。实现复用梯度的权重：`u = S^-T V`、`lambda = M^-T u`、`q_eff = [q + (1-f)lambda - u]/2`。COSMO 的 S 对称，`q_eff=q`，再施加一次 `(epsilon-1)/(epsilon+offset)` 修正。该对称化约定也可见 [PySCF 的 PCM 原始/转置解与 q_sym 实现](https://pyscf.org/_modules/pyscf/solvent/pcm.html)。

势为 `k_e * sum_s q_eff_s/max(1e-8 Å, |r-r_s|)`；短距下限与源势评价一致。SMD 只返回静电反馈：CDS 不作为静电荷采样。介电常数为 1 或空表面时返回与查询数相同的零列表。请求势但不请求核梯度时，仅进行必要的伴随求解，不收缩核导数。内部 Hessian/有限差分位移关闭采样，输出保留基准几何的势。

## 3D-RISM OZ 响应

仅 `RismEquation::OrnsteinZernike` 支持；旧 `ReferenceFunctional` 请求势时显式报错。闭合收敛后，以 `rho_site * g_site` 为实际位点密度，先构造每个单元的积分电荷：

```
Q_k = spacing^3 * sum_site charge_site * solvent_density[site][k]
phi_Coulomb(r) = k_e * sum_k Q_k / max(rism_minimum_distance, |r-grid_position_k|)
```

未启用 XVV `k=0` 修正时，`phi=phi_Coulomb`。采用实际总位点密度，不额外减去体相密度，以保持当前有限盒势核和力表达式的约定。严格中性溶剂的均匀体相电荷相消；导入文本的微小中性舍入残差保留在积分中。两类数值路径都直接由收敛闭合计算正的 `g`，避免硬排斥单元的极小 `1+h` 残差放大为伪力。

启用 `rism_apply_xvv_k0_correction` 时，均匀相关函数修正写为
`b_site=huvk0_site=B_site*Q_solute`，并进入 `h=chi*c_total+b`。当前有限盒
KH/HNC 自由能还包含 `-kB*T*sum_site integral(rho_site*b_site*c_total_site/2)`。
对互易 OZ 响应及收敛闭合微分，反应势应为：

```
phi(r) = phi_Coulomb(r)
         - kB*T * sum_site integral(rho_site*c_total_site*B_site)
```

第二项是对所有查询相同的常量，单位 eV/e；其中 `B_site=d(b_site)/d(Q_solute)`
使用 XVV 原生电荷转换与盒体积，单位为每元电荷的相关函数变化。它同时包含 `h`
的隐式响应，不能只对自由能的显式 `-b*c/2` 项求导。`Q_solute=0` 时仍需保留
`B_site`，所以实现直接计算该系数，不用 `b/Q_solute`。固定盒、固定电荷的原子
坐标位移满足 `d(b)/d(R_atom)=0`，核梯度无需附加该常量项。元数据来源及完整
离散公式见 [rism_oz.md](rism_oz.md)。

上述反馈覆盖当前有限盒泛函的静电源电荷导数；有限闭合容差的误差需随具体输入
核对。LJ 参数、网格和体相响应在求电荷导数时固定。接口没有实现无限域长程
Coulomb 电势或周期 Poisson 解，离子背景项仅覆盖显式启用的 XVV `k=0` 修正。

网格单元中心坐标与展平顺序见 [OZ 网格](rism_grid.md)。
