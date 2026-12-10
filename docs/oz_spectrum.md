# OZ 响应谱存储和诊断

单节点 OZ 响应以实值直接相关场 `c` 为输入，输出实值总相关场 `h`。因此 Kokkos-FFT 可批量执行 R2C 和 C2R，仅在一个轴上保留 `0 ≤ kx ≤ floor(N/2)`。另一半可由 `F(-k) = conj(F(k))` 恢复；截取半谱不等于只取实部。特别是不同位点之间不具反演对称性的实空间响应，其谱的虚部参与卷积。FFT 计划在同一工作区复用，闭合迭代直接读取实网格。

设 S 为位点数、N 为每轴网格点数、M = floor(N/2)+1。对 S² 个位点对，插值后的径向响应占 `8 S² N² M` 字节（实数），实空间响应变换后的谱占 `16 S² N² M` 字节（复数）。例如两个位点、32³ 网格，径向响应谱从 1,048,576 B 降到 557,056 B。小网格独立的径向直接 DFT 参考仍保留 `8 S² N³` 字节；稀疏直接卷积不保存谱。用户提供的径向表或三维实空间输入形状不变。

偶数网格上，非网格点电荷的解析长程谱在 Nyquist 平面不一定满足共轭对称性。为了保留原全复数算法的实部，半谱存储 `[F(k) + conj(F(-k))] / 2`；这对任意实值响应都给出相同的实空间解。奇数网格不存在 Nyquist 平面。

`SolvationResult::rism_response_spectrum_bytes` 报告实际保留的响应谱数据，不含输入、变换计划、场、混合历史和导数工作区；它不是峰值内存。Hessian 请求返回基准几何的谱字节数，不将各位移累加。

## 复现单机对照

用相同编译器、优化级别、Kokkos/FFT 版本与后端分别构建原全复数版本和当前版本。使用[固定版本的 Amber TIP3P 响应](reference_inputs.md#tip3p-and-spc-bulk-susceptibilities)：

```sh
python3 tools/benchmark_oz_half_spectrum.py \
    --baseline "$BASE_DEMO" --candidate "$NEW_DEMO" --xvv "$TIP3P_XVV" \
    --threads 1 --grids 24 32 48 --samples 5 --output oz-times.json
```

每组网格用同一探针和 KH 闭合求解；两个程序交替先行。每个进程保留 FFT 计划，先做一次预热，再记录一次完整收敛求解，包含势、闭合、混合和热力学，不含读取 XVV 和构造计划。脚本在确认迭代次数一致、能量和残差吻合、响应谱大小正确后报告各组中位数。独立的 `SolventKernals.oz_real_fft` 测试用逐点全频 DFT 验证长程场，并对照直接解算器检查相关函数、能量和导数；不需要 XVV 文件。
