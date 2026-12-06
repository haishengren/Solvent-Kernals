# 如何核对一个溶剂化核

在同一输入上区分三类比较：直接法与 Kokkos 后端的一致性、能量对坐标或电荷的数值导数、与独立程序在相同离散及源约定下的差。前两类不能替代第三类。

| 对照 | 入口 | 如何解释 |
| --- | --- | --- |
| 标准 OZ / 真正的 TIP3P XVV | [verify_oz_numerics.py](../../tools/verify_oz_numerics.py) | 对照串行直接 DFT 和 Kokkos-FFT 的能量、梯度、Hessian 和反应势；用独立坐标/电荷扰动核对一阶导数 |
| XVV 导入与可选 Amber 输出 | [verify_rism_models.py](../../tools/verify_rism_models.py) | 单独报告导入元数据、参考泛函后端误差及可选 Amber 能量差 |
| 固定表面 PCM 与核梯度 | [pyscf_pybind_crosscheck.py](../../tools/pyscf_pybind_crosscheck.py) | 相同 302 点 SWIG 表面与核源；区分完整 SCF 与固定密度导数 |
| 参数化 SMD 的 CDS 部分 | [run_smd_reference_crosscheck.sh](../../tools/run_smd_reference_crosscheck.sh) | 与 Minnesota/NWChem Fortran 实现对照，只比较 CDS 分量 |

## 单进程 OZ 回归

先按[参考输入说明](reference_inputs.md)下载 TIP3P 与 SPC 的 XVV 文件。在项目根目录运行：

```sh
cmake --preset cpu
cmake --build --preset cpu --target libsolvent_rism_oz_demo libsolvent_multisite_rism_demo
python3 tools/verify_oz_numerics.py --xvv 下载的参考文献/rism/tip3p.xvv \
  --grid 5 --threads 1 --output-dir build/oz-check
python3 tools/verify_rism_models.py
```

2026-11-18 在 Kokkos Serial 执行空间，用同一可执行文件分别选择直接 DFT（`--serial`）与 Kokkos-FFT（`--kokkos`）。5³ 网格、1 Å 间距、KH +0.02e 和 HNC 中性探针；长程及 XVV k=0 修正关闭。在程序输出精度内，两个闭合的能量、梯度和反应势差均为零，Hessian 分量最大差为 2.0×10⁻¹³ eV/Å²。独立能量中心差分与梯度最大差分别为 6.29×10⁻⁹ 和 2.91×10⁻⁹ eV/Å。两位点参考泛函的后端能量差在输出精度内为零。该测试只比较同一小网格的数值路径，不是 GPU 性能或外部水合自由能基准。

## 两线程 SMD 主机核

在 AppleClang/libomp 的 Kokkos OpenMP 构建中设置 `OMP_NUM_THREADS=2`，运行 `SolventKernals.host_contract`。IEFPCM、COSMO、SMD 的能量和每原子梯度与显式串行参考通过 1e−8 eV 和 1e−8 eV/Å 容差，测试也覆盖 3D-RISM 的 FFT/直接卷积。独立 SMD 水分子梯度算例（96 点/原子）报告 CDS 执行空间 OpenMP、主机并发容量 2、两个原子工作分组；它和串行参照在输出精度内均给出 −0.360300641977 eV 与最大原子梯度模 0.949693999221 eV/Å。本项检查核对数值和执行路径，不测加速比。

## 外部物理对照

历史版本的 H–He 核源测试与 PySCF 2.14.0 的能量差为 7.793481×10⁻¹⁰ eV、梯度最大差为 1.999777×10⁻¹⁰ eV/Å。完整 H₂ SCF 桥接的固定密度核梯度与 PySCF 总梯度仍相差 0.02735 eV/Å。对中性 c3 探针的 AmberTools KH 比较差 0.0358372 eV（11.27%），带电对照未收敛。这些数字对应原记录的版本、几何和容差。
