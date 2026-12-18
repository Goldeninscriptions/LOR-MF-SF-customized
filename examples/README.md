# Examples: drivers and validations

`examples/` 同时包含端到端 assembled benchmark、当前 \(T\) 映射主线的独立谱/组装
driver，以及支撑性求解后端验证。当前研究重点是 derivative-Greville 刚度近似和
原始标量 Greville 质量近似；FD 与 truncated-Cholesky 测试的存在不代表它们是主线。

| 文件 | 当前职责 |
|---|---|
| `CMakeLists.txt` | 支持从项目根构建，也支持用户要求的 `cmake ../examples` 独立入口；生成 drivers 和 validation tests |
| `assembled_driver.cpp` | 初始化 SLEPc，调用 root-only 集体几何读取，解析 options，并把 2D/3D 分派给 `AssembledLaplaceExperiment`；不实现 refinement、组装或求解 |
| `greville_mass_condition_driver.cpp` | 原始 \((p,p)\) 标量质量：标准计算 `cond(M)`、`cond(P_M)`，广义计算 `M v=lambda P_M v`；可限制到 Dirichlet 自由子系统 |
| `derivative_mass_condition_2d.cpp` | 当前刚度分解内部的两个混合次数质量块及其 \(T^TM_gT\) 近似的二维标准条件数 |
| `derivative_greville_stiffness_1d.cpp` | 一维显式 DMG 组装、GHEP、CG 真残差与 CSV 输出 |
| `derivative_greville_stiffness_2d.cpp` | 二维混合次数显式 DMG 组装，支持非正方形网格和物理矩形 |
| `derivative_greville_validation.cpp` | `p=2` 一维精确性、导数表达、二维 stride/能量/几何权重/SPD 校验 |
| `fast_diagonalization_validation.cpp`、`fast_diagonalization_mpi_validation.cpp` | 支撑性 FD 后端的串行/多 rank 正确性验证，不定义当前核心预条件器 |
| `truncated_cholesky_1d_test.cpp` | 待定 truncated-Cholesky 历史分支的回归测试 |
| `periodic_bspline_1d_test.cpp` | 一维周期 knot/基函数/质量因子回归：覆盖均匀 \(p=1,\ldots,5\) 及非均匀 knot，验证周期平移、单位分解、导数和、直接质量阵的循环性、SPD、\(p=1\) 精确性及 Kronecker 可组合性 |
| `periodic_mass_assembly_benchmark.cpp` | 直接周期质量组装微基准：分别形成 1D、2D、3D 显式质量矩阵，只测组装而不测求解或应用 |
| `periodic_mass_condition_1d.cpp` | 周期一维标量质量广义谱入口：把直接组装的 \(M,P_M\) 转为顺序 AIJ 矩阵，用 SLEPc EPS 求 \(Mv=\lambda P_Mv\)；默认完整 LAPACK EPS、单 rank和严格残差 |
| `periodic_mass_condition_2d.cpp` | 周期二维标量质量谱入口：以分布式张量 MatShell 表示 \(M,P_M\)，用完整二维 SLEPc EPS 求两组标准条件数和一组广义条件数；支持均匀及固定 `nonuniform_xy_sine` 两方向 knot profile，标准最小值使用精确周期张量 shift-and-invert |

## Driver 对象关系

主程序按以下顺序连接模块：

1. `DistributedGeometryInput` 只在 rank 0 读取文件并广播最低必要几何；
2. Solver 的 `AssembledLaplaceExperiment` 调用 Mesh `Refinement`，只在 rank 0 构造
   实际分析 Patch，再通过 `DistributedPatch` 广播；
3. `Patch::boundaries -> LexicographicOrdering -> DirichletBC -> ID` 建立全边界
   约束拓扑，制造解控制系数作为独立非零 Dirichlet lift；
4. `TensorSlabPartition` 在最慢张量方向均衡划分高阶单元、LOR cells 和连续 ID
   所有权；
5. 预计算逐方向 `BSplineBasis1D` Gauss 表，通过 `GlobalAssembly` 组装高阶 K；仅在
   `compute_solution=true` 时融合组装 F，并逐单元加入 `-K_fc g_c` 消元贡献；
6. 根据 `preconditioner_matrix_source` 组装传统 Q1 LOR、当前 derivative-Greville
   \(P_K\)，或选择对照/待定来源；
7. `compute_solution=true` 时调用所选 Solver；无预条件基线可独立关闭；
8. `compute_l2_error=true` 时调用 `ErrorAnalysis`，
   `compute_condition_number=true` 时显式调用 `GlobalAssembly` 条件数入口；rank 0
   只写实际启用的数值字段。

Solver 实验对象使用的制造解是

\[
u(x)=1+\sum_{d=1}^{\mathrm{Dim}}x_d+\psi(x),\qquad
f(x)=-\Delta\psi(x).
\]

二维实例只包含 x、y，等价于令 z=0。矩形/长方体上的 \(\psi\) 是按物理边长
缩放的张量正弦函数；曲边 Patch 上的 \(\psi\) 是四条精确多项式边界隐式因子的
乘积。两者都在边界严格为零，因此公共边界迹为仿射函数
\(g=1+\sum_d x_d\)，其精确 B-spline 系数为 `1 + sum(control_point[d])`。
Assembly 在约化系统右端加入 `-K_fc g_c`，ErrorAnalysis 再恢复边界系数；内部
bubble 则产生非零源项和可用于收敛比较的非平凡 L2 误差。

## 构建

```bash
mkdir -p build
cd build
cmake ../examples -DCMAKE_BUILD_TYPE=Release
make -j
```

## 直接运行

一维周期基础不依赖 MPI，可直接运行：

```bash
./build/periodic_bspline_1d_test
ctest --test-dir build -R periodic_bspline_1d --output-on-failure
```

该测试验证直接周期组装的构造恒等式和张量积兼容性，不等同于已经运行 \(h/p\)
大批次或完成高维周期 PDE 集成。

周期质量组装计时入口接受可选的 `degree elements`：

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  ./build/periodic_mass_assembly_benchmark 3 8
```

程序预热三次，1D/2D/3D 分别重复 200/50/20 次并报告中位数。knot vector 在计时前
生成；计时包含各方向一维因子构造和 2D/3D 显式稀疏 Kronecker 展开，不包含求解、
矩阵应用和结果对象析构。输出字段 `assembly_ms` 为中位组装时间。高维结果是从一维
因子形成显式张量矩阵的小规模串行组装，不代表已经实现一般高维周期单元/Patch 装配。

一维周期质量广义谱单例直接使用 SLEPc EPS：

```bash
./build/periodic_mass_condition_1d \
  -p 3 -n 128 -eps_type lapack -eps_tol 1e-10 \
  -eigmin_eps_stability_stop false \
  -output /tmp/periodic_mass_1d_p3_n128.log
```

该入口组装完整的 \(128\times128\) 一维 \(M\) 和 \(P_M=T^TM_gT\)，求解广义
Hermitian-definite 问题，不从二维结果开方，也不用循环符号代替 EPS。当前只支持
均匀周期 knots、`n>p` 和单 MPI rank；`-eps_type` 可取 `lapack|krylovschur`。

二维周期谱单例使用完整二维 EPS，而不是一维极值乘积：

```bash
mpirun -n 1 ./build/periodic_mass_condition_2d \
  -p 3 -n 8 -spectral_target preconditioned \
  -eps_tol 1e-10 -eps_max_it 1000 -eps_ncv 20 \
  -eigmin_eps_stability_stop false \
  -output /tmp/periodic_mass_p3_n8.log
```

`spectral_target=mass|preconditioner|preconditioned` 分别计算
\(\kappa(M)\)、\(\kappa(P_M)\) 与广义 \(\kappa(P_M^{-1}M)\)。两个标准问题的
最小值采用零位移 shift-and-invert，分别以循环带状 Woodbury 精确应用张量
\(M^{-1}\) 或 \(P_M^{-1}\)；广义 EPS 使用 \(P_M^{-1}\) 作为度量逆。结果仍来自
完整二维 EPS，当前要求 `n>p`。

非均匀小案例增加
`-knot_profile nonuniform_xy_sine`。该 profile 不使用随机数：对
`s_i=i/n` 分别应用固定的 x/y 正弦单调映射，再由
`periodic_extended_knots_1d` 复制末端/开头的 `p` 个 spans 完成周期延拓。映射与
`p` 无关，因此同一 `n` 下次数比较使用完全相同的 knot vectors；结果文件额外记录
`h_x_min/max`、`h_y_min/max` 和两个 mesh ratio。

端到端 assembled driver 示例：

```bash
mpirun -n 4 ./build/assembled_driver \
  -geometry work/input/square_2d.txt \
  -refinement k_refine \
  -p 5 -n 16,16 \
  -lor_points greville \
  -lor_pc left_gmres_fixed_jacobi \
  -fixed_jacobi_steps 4 \
  -fixed_jacobi_omega 0.6666666666666667 \
  -compute_solution true \
  -compute_l2_error true \
  -compute_condition_number false \
  -outer_rtol 1e-10 -outer_atol 1e-10 \
  -output work/results/example.log
```

### Refinement options

- `p_refine`：只改变共同次数；`-n` 必须等于输入几何的初始单元数；
- `h_refine`：只插入 knots；`-p` 必须等于输入几何的初始次数；
- `k_refine`：先升到共同目标次数，再分别达到每方向目标 `n_i`。

### LOR options

- `-lor_points greville|demko`；
- `-preconditioner_matrix_source lor_q1|truncated_cholesky_tensor|greville_mass_tensor|derivative_greville_mass|high_order_stiffness_tensor`；`derivative_greville_mass` 是当前二维刚度主线，`greville_mass_tensor` 是标量质量谱路径，`high_order_stiffness_tensor` 是 K-FD 对照，truncated-Cholesky 为待定历史分支；
- `-lor_pc` 选择完整求解方案：`left_cg_lu|right_gmres_lu|left_gmres_cg|`
  `right_gmres_cg|right_fgmres_cg|right_fgmres_amg|right_fgmres_jacobi|`
  `right_fgmres_fd|left_gmres_fd|left_gmres_k_fd|right_fgmres_k_fd|`
  `left_gmres_amg|left_gmres_jacobi|left_gmres_k_jacobi|`
  `left_gmres_k_gamg|right_gmres_k_gamg|left_gmres_fixed_jacobi`；
- 预条件方向由方案名称唯一确定；`preconditioner_side` 只作为结果元数据；
- `-inner_pc jacobi|gamg` 及 `-inner_*` 仅属于三个 `*_cg` 方案；
- `-fixed_jacobi_steps` 和 `-fixed_jacobi_omega` 仅属于固定线性方案，默认 `4` 和
  `2/3`；向其他模式传入这些不相容参数会直接报错；
- `-svd_tol`、`-svd_max_it`、`-svd_ncv` 控制四个 SLEPc 极端奇异值求解；
- `left_cg_lu`/`right_gmres_lu` 使用精确 LOR LU；
- `left_gmres_cg`/`right_gmres_cg` 是原标准 GMRES 对照；
- `right_fgmres_cg` 是方案 A1，允许变化的容差控制内层 CG；
- `right_fgmres_fd` 以分布式双 slab Fast Diagonalization 精确应用
  `derivative_greville_mass` 的逆；它不启动内层 KSP，也不组装二维 `P`；
- `left_gmres_fd` 使用同一 FD 应用但采用左预条件 GMRES；两个 `*_k_fd` 模式使用
  高阶 K 的张量因子作为对照；所有 FD 模式均为支撑性性能路径；
- `left_gmres_k_jacobi` 直接以 `diag(K)` 作为左预条件子，是不使用 LOR 的参考组；
- `left_gmres_k_gamg`/`right_gmres_k_gamg` 直接在 K 上构造 PETSc GAMG，分别作为
  左、右预条件参考组，并跳过 K_LOR 组装；
- `left_gmres_fixed_jacobi` 是方案 B，对固定线性近似逆应用标准左 GMRES；
- 三个 `*_cg` 方案的外层/内层默认容差均参考 Parallel-Computing 实际生效的
  `rtol=1e-10, atol=1e-10`，也可用命令行逐次覆盖。

### Independent feature options

- `-compute_solution true|false`：是否组装荷载并执行无预条件/LOR 两次求解；
- `-compute_l2_error true|false`：是否对两个解做 L2 积分，启用时要求 solution 为 true；
- `-compute_condition_number true|false`：是否调用四次 SLEPc 极端奇异值求解；
- K-GAMG 模式暂不支持条件数分析，选择这两个模式时该开关必须为 `false`；
- 三者默认分别为 `true`、`true`、`false`。

## 结果格式

结果文件先记录实际 refinement、p/n 和三个功能开关，然后只记录启用项：

```text
mpi_ranks
lor_pc
preconditioner_side
[inner_pc]                                      # 仅 *_cg
compute_solution
compute_l2_error
compute_condition_number
[outer_rtol, outer_atol, outer_dtol, outer_max_it]
[inner_rtol, inner_atol, inner_dtol, inner_max_it] # 仅 *_cg
[fixed_jacobi_steps, fixed_jacobi_omega]           # 仅固定 Jacobi
predicted_nnz(K), used_nnz(K), allocated_nnz(K), allocation_calls(K)
estimated_minimum_bytes(K), memory_bytes(K)
predicted_nnz(K_LOR), used_nnz(K_LOR), allocated_nnz(K_LOR)
allocation_calls(K_LOR), estimated_minimum_bytes(K_LOR), memory_bytes(K_LOR)
[cond_2(K), cond_2(K_LOR^{-1}K)]
[iterations(K), iterations(<scheme>)]
[setup_time_seconds(K), outer_solve_time_seconds(K)]
[setup_time_seconds(<scheme>), outer_solve_time_seconds(<scheme>)]
[pc_applications(<scheme>)]
[inner_iterations_total(<scheme>), inner_iterations_average(<scheme>)]
[inner_solve_time_seconds(<scheme>), inner_solve_time_average_seconds(<scheme>)]
[fixed_jacobi_steps_total(<scheme>), fixed_jacobi_time_seconds(<scheme>)]
[residual(K), relative_residual(K)]
[residual(<scheme>), relative_residual(<scheme>)]
[L2_error(K), L2_error(<scheme>)]
```

LOR 条件数以理想算子 `K_LOR^{-1}K` 或 `KK_LOR^{-1}` 标记，K-Jacobi 参考组则标记
`D_K^{-1}K`；求解、时间、
真实残差与 L2 字段使用完整 `<scheme>` 名称，避免把实际近似逆误记成精确逆。

未预条件和预条件求解都记录 setup 与完整外层时间。`*_cg` 方案输出内层 CG 成本，
固定 Jacobi 方案输出应用次数、总步数和时间；这些子成本已经包含在预条件外层时间中，
不能二者相加。所有并行时间均取最大 rank 的 wall time。

矩阵存储字段始终输出；`estimated_minimum_bytes` 是 values、column indices 和 MPIAIJ
row pointers 的可移植下界，`memory_bytes` 是当前 PETSc 实现的报告值，某些版本可能
返回 0。方括号字段只在对应开关启用时出现。条件数来自独立 SLEPc SVD，不由 CG/GMRES
迭代投影估计。两个 L2 error 都针对同一
高阶系统 `K u=F`；LOR 系统只作为预条件器，不作为另一个 PDE 解进行误差比较。
质量矩阵接口仍由 Assembly 提供，但该 Laplace Driver 不请求它，因此运行时不会
产生高阶或 LOR 质量矩阵。

`truncated_cholesky_1d_test` 是待定历史分支的快速回归测试，覆盖
`(p,k)=(3,1),(4,2),(8,4)`，核对 `D^T M^(p-1) D`、完整 Cholesky
重构、截断质量/刚度 SPD 和证书：

```bash
ctest --test-dir build --output-on-failure
./build/truncated_cholesky_1d_test
```
