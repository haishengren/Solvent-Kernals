# 在 Python 宿主中调用 SolventKernals

只在单机 CPU 上算一次水中 IEFPCM 极化能时，不需要初始化 Kokkos：

```python
import solventkernals as sk

result = sk.solvate_cpu([[0.0, 0.0, 0.0]], [1.0], radii=[1.5])
print(result.energy)  # eV；坐标、半径用 Å，电荷用 e
```

`solvate_cpu` 默认溶剂为水、模型为 IEFPCM、只求能量；`derivatives="gradient"` 可同时取得 eV/Å 的梯度。完整请求可直接传给 `sk.evaluate_cpu(request)`。这两个入口固定使用单线程参考算法，即使外层程序已经初始化了 Kokkos 也不会切换执行空间。复杂的 3D-RISM 请求仍须提供溶剂位点和匹配的体相响应。

要用 OpenMP 多线程或 GPU，让宿主初始化 Kokkos 一次，随后调用原有的 `sk.evaluate(request)` 或 `sk.solvate(...)`。独立 Python 宿主可以这样管理运行时：

```python
sk.initialize_parallel()
try:
    result = sk.solvate([[0.0, 0.0, 0.0]], [1.0], radii=[1.5])
finally:
    sk.finalize_parallel()
```

如果外层程序已初始化 Kokkos，直接调用内核，由外层程序负责关闭。

## 构建 Python 接口

在项目根目录执行以下命令，使用 CPM 固定的 pybind11 构建原生扩展：

```sh
cmake --preset cpu -DLIBSOLVENT_BUILD_PYTHON=ON
cmake --build --preset cpu --target _libsolvent
export PYTHONPATH="$PWD/build/SolventKernals/cpu/libsolvent/python${PYTHONPATH:+:$PYTHONPATH}"
```

Python 模块 `solventkernals` 和兼容模块 `libsolvent` 共享同一个原生扩展和数值类型；导入模块不会自行初始化 Kokkos。`SolvationResult.hessian_source` 区分解析表面近似与梯度中心差分。

3D-RISM Python 调用可用 `rism_solvent_parameters("tip3p")` 或
`rism_solvent_parameters("spc")`（`"water"` 是 TIP3P 别名），并通过
`available_rism_solvents()` 查询预设。预设只包含两位点电荷、密度和 LJ 参数；
需要使用匹配的 `tip3p.xvv`/`spc.xvv` 体相响应；可用
`bulk = load_amber_xvv(path); apply_amber_xvv(solvent, bulk)` 导入，避免把不匹配
的响应静默配入。
`rism_long_range_treatment`、`rism_site_convolution_kernels` 和
`rism_direct_correlation` 也都在 `SolvationRequest` 上可见。数值后端对照与
外部物理精度的边界见 [3D-RISM 验证记录](validation.md)。

## PySCF 接口

兼容入口 `libsolvent.pyscf_pcm(...)` 在同一请求上返回
PySCF 习惯的 `(energy_hartree, gradient_hartree_per_bohr)`，只是单位适配，
默认选择与 PySCF PCM 相同的 SWIG 空腔和 302 点离散，并使用可扩展的
MatrixFree 求解器；显式传入 `continuum_cavity`/`continuum_solver` 可选择其他
验证路径。它并不接管 PySCF 的 SCF 或 AO 密度构造。
为了让半径与 PySCF 的 `modified_Bondi` 表一致，调用方应把对应的 `radii`
（单位 Å）显式传入；接口不会猜测 PySCF 的元素半径表。

已初始化 Kokkos 的宿主可使用 `solventkernals.pyscf_pcm.LibSolventPCM` 将 SCF 的每次溶剂请求交给 `evaluate`；兼容包 `libsolvent.pyscf_pcm` 仍使用原串行参照。两者保留
PySCF 的 `kernel(dm)`/`grad(dm)` 形状，把 PySCF 数值网格上的 AO 密度转换成
libsolvent 的电子密度四元组，再把返回的反应势积分成 AO 势矩阵：

```python
import solventkernals as sk
from solventkernals.pyscf_pcm import LibSolventPCM
from pyscf import gto, scf

mol = gto.M(atom="H 0 0 0; H 0 0 1.4", basis="sto-3g", verbose=0)
sk.initialize_parallel()  # 独立 Python 进程；已有宿主管理 Kokkos 时省略初始化和关闭
try:
    solvent = LibSolventPCM(mol)
    mf = solvent.pcm_for_scf(scf.RHF(mol))
    mf.kernel()
    gradient = mf.nuc_grad_method().kernel()
finally:
    sk.finalize_parallel()
```

也可以显式调用 `solventkernals.pyscf_pcm.patch_pyscf_pcm()`，让 `pyscf.solvent.PCM(mol)`
和 `pyscf.solvent.PCM(mf)` 走这个实现；该函数返回原始 `(PCM, pcm_for_scf)`
条目，便于进程内恢复。
PySCF SCF 的能量/AO 势路径已经接通，`tools/pyscf_libsolvent_adapter_smoke.py`
覆盖了零密度能量与核梯度、H2 RHF、AO 矩阵和 PySCF 梯度对象的冒烟验证。
含电子密度的完整分子梯度仍受 PySCF 移动数值网格和密度响应项影响；目前的
解析梯度严格对应 libsolvent 固定电子密度四元组的核几何响应，核-only 对照才是
跨程序的精度比较。

`tools/pyscf_scf_pcm_crosscheck.py` 进一步用 H2/STO-3G RHF 对比完整 SCF
接入路径。在 grid level 2 下，溶剂能量差为 `3.679218e-08 eV`，总能量差相同，
固定电子密度核梯度与 PySCF 总梯度的最大差为 `2.734944e-02 eV/Å`；这个较宽的
梯度门槛反映了尚未纳入的移动 AO 网格/Pulay 响应，不能和核-only 精度结果混用。

## PySCF 能量与解析梯度核对

`tools/pyscf_pybind_crosscheck.py` 需要一个临时 Python 环境中的 PySCF 2.14.0
和 NumPy。示例：

```bash
python3 -m venv /tmp/libsolvent-pyscf
/tmp/libsolvent-pyscf/bin/pip install 'pyscf==2.14.0' 'numpy'
/tmp/libsolvent-pyscf/bin/python tools/pyscf_pybind_crosscheck.py \
  --module-dir build/SolventKernals/cpu/libsolvent/python
```

该脚本同时调用 `solve()` 和 `pyscf_pcm()`，再构造非对称 H--He 两原子，使用两边相同的 302 点 SWIG/IEFPCM 空腔、
1.4 Å 探针和水介电常数。PySCF 侧采用零电子密度矩阵并设置总电荷为 `+3`，
因此两边只比较核电荷产生的 PCM 反应能；PySCF `PCM.grad` 的 Hartree/Bohr
梯度转换为 eV/Å 后与 libsolvent 的解析几何梯度逐分量比较。零密度的设置
避免把 PySCF 的 AO 积分、SCF 密度响应和 libsolvent 尚未提供的量混入对照，
但也意味着这不是完整 PySCF SCF/电子梯度替换测试。

在本机 AppleClang 构建和 PySCF 2.14.0 参考环境中，记录为：

| 量 | 最大绝对差 |
| --- | ---: |
| PCM 能量 | `7.793481e-10 eV` |
| 解析核梯度 | `1.999777e-10 eV/Å` |

默认门槛分别为 `1e-7 eV` 和 `1e-6 eV/Å`。这个对照验证相同 SWIG 离散、
IEFPCM 边界方程、能量单位和一阶核几何导数；不同表面离散、电子密度、SCF
收敛或完整 PySCF 分子梯度不能由该小算例外推。

PySCF 只作为外部验证程序，不是库的 CPM 运行时依赖，也不被安装到 libsolvent
的 Python 包中。
