# Solver implementations

本目录实现如何分析或应用预条件器；核心 \(P_K/P_M\) 数学构造位于 Assembly。
FD、GAMG、Jacobi 和内层 CG 是支撑/对照后端，不是当前研究主线。

## 当前功能说明

### SPD 谱条件数（核心测量工具）

1. **核心算法**：对单个 SPD 矩阵计算标准极端特征值；对预条件效果求解
   \(Av=\lambda Pv\) 的 `EPS_GHEP`，分别获得最小和最大特征值，不形成
   \(P^{-1}A\)。
2. **源代码文件**：接口和结果结构在
   `include/Solver/GeneralizedConditionNumber.hpp`，实现位于
   `src/Solver/GeneralizedConditionNumber.cpp`；具体质量/刚度 driver 位于
   `examples/greville_mass_condition_driver.cpp`、
   `examples/derivative_mass_condition_2d.cpp` 和 derivative-Greville 示例。
3. **数学原理**：SPD 广义 Rayleigh 商
   \(\lambda(v)=v^TAv/(v^TPv)\) 的极值给出谱等价常数。最小特征值使用标准残差
   优先、长窗口 Ritz 相对变化与误差上限共同保护的停止逻辑，结果必须保留实际误差
   和收敛原因。周期标准 \(M/P_M\) 问题另外以零位移 shift-and-invert 把最小值映射
   为逆算子的最大模特征值；逆只由张量求解动作应用。

### Fast Diagonalization（支撑能力）

1. **核心算法**：对张量和算子的一维矩阵对求
   \(A_dU_d=B_dU_d\Lambda_d\)、\(U_d^TB_dU_d=I\)，通过方向变换、逐点除以
   特征值和、再逆变换来应用二维或三维逆。
2. **源代码文件**：公开状态与统计在
   `include/Solver/FastDiagonalizationPC.hpp`，实现位于
   `src/Solver/FastDiagonalizationPC.cpp`；derivative-Greville 一维因子来自
   `DerivativeGrevilleStiffness.cpp`，高阶 K-FD 因子由同一 FD 入口选择；与 PETSc
   外层求解的连接位于 `LinearSolver.cpp` 和 `AssembledLaplaceExperiment.cpp`。
3. **数学原理**：二维算子写为
   \(\alpha A_x\otimes B_y+\beta B_x\otimes A_y\)，变换后成为对角分母
   \(\alpha\lambda_{x,i}+\beta\lambda_{y,j}\)。二维实现采用缓存通信计划的双 slab
   分布式算法；三维会复制完整变换向量，只是中等规模诊断后端，不具有可扩展性声明。

### Krylov 与近似逆应用（支撑能力）

1. **核心算法**：使用左 GMRES、右 FGMRES、一次 GAMG/Jacobi 或内层 CG 来应用所选
   \(P^{-1}\) 的近似；直接 K-GAMG/Jacobi/K-FD 是基线。
2. **源代码文件**：模式和 API 在 `include/Solver/LinearSolver.hpp`，实现位于
   `src/Solver/LinearSolver.cpp`；选项校验和输出在 `src/IO/ExperimentIO.cpp`，端到端
   编排在 `src/Solver/AssembledLaplaceExperiment.cpp`。
3. **数学原理**：外层 Krylov 只看到固定或可变的逆作用。谱条件数并不包含 PC setup、
   通信和单次 apply 成本，因此性能结论必须同时报告外迭代、真实残差、L2 误差与阶段
   时间；`outer_solve` 已包含其中所有 PCApply，不能重复相加。

| 文件 | 当前实现 | 调用关系 |
|---|---|---|
| `LinearSolver.cpp` | 统一全部已注册方案；精确 LU、内层 CG、直接 AMG/Jacobi、derivative-Greville FD、高阶 K-FD、K 基线和固定 weighted Jacobi 共用统计入口 | 输入为 GlobalAssembly 的 K、可选 selected-P、F |
| `ErrorAnalysis.cpp` | 把本 slab 所需的连续 ID 区间 scatter 到局部 halo 向量，从独立 lift 恢复非零边界系数，各 rank 只积分自己的 BSplineIEN 元素，再对误差平方做 MPI sum | 正确处理跨 slab 单元与非齐次 Dirichlet 值，不复制完整全局解 |
| `GeneralizedConditionNumber.cpp` | 两个独立 Krylov-Schur EPS 分别求最大/最小值；广义问题作用于 `M^{-1}A`，带逆回调的标准最小值默认使用零位移 shift-and-invert；最小值保留“标准残差优先，长窗口 Ritz 相对跨度 + 残差安全上限兜底”的复合判据 | 使用 `eigmax_`/`eigmin_` 前缀开放 EPS、ST、KSP 和 PC；稳定性参数为 `eigmin_eps_stability_*` |
| `FastDiagonalizationPC.cpp` | 支撑性 FD：二维双 slab 分布式变换，以及三维复制式中等规模诊断实现 | 可选择 derivative-Greville 一维因子或高阶 K 因子；不改变 \(P_K\) 的数学定义 |
| `GrevilleMassPC.cpp` | 把逐方向 Greville 配点带状 LU 与 P1 mass 三对角 Cholesky 组合成 `T^{-1}M_g^{-1}T^{-T}` PCShell | 单 rank 张量线求解；记录每次 apply 的三阶段时间/线数、外层 CG 历史和内存，拒绝用全量 gather 伪装 MPI 扩展 |
| `DistributedGrevilleMassPC.cpp` | 实现二维并行 `T^{-1}M_g^{-1}T^{-T}`；周期路径把循环一维因子化为普通带状求解加小型 Woodbury 修正，并可选择 spline mass 或 transformed mass | 同时实现矩阵自由 `M_s`/`T^TM_gT` 张量乘法和 EPS/ST 的精确 PCShell；周期标准问题分别提供 `M^{-1}`/`P_M^{-1}`，广义问题提供 `P_M^{-1}` |
| `AssembledLaplaceExperiment.cpp` | root-only 构造/细化并广播 Patch，随后编排边界、LOR、MPI 分区和组装；按三个独立开关调用两次求解、L2 与 GlobalAssembly 条件数入口 | 关闭功能时不构造其荷载、解向量、误差表或谱对象 |

`include/Solver/ManufacturedSolution.hpp` 是 header-only：它定义
`u(x)=1+sum_d x_d+bubble(x)`。轴对齐几何使用物理坐标张量正弦 bubble；当前双三次
曲边基准使用四个精确边界因子的乘积，并按乘积法则解析计算 Laplacian。bubble 在
边界为零，非零仿射迹仍通过几何控制点精确生成 B-spline 系数。

三个 `*_cg` 方案在每次 PCSHELL 应用中累计内层 CG 的迭代与 wall time；固定 Jacobi
累计确定的 polynomial steps。完整外层时间已包含这些调用，不能重复相加。
GAMG 层次由显式 `KSPSetUp(inner_ksp)` 一次构造，其成本计入预条件求解的 setup。

广义谱计算的两个路线都执行高阶 `A` matvec 加低阶 `M` 内层求解，避免将通常
更稠密的高阶 `A` 用作内层系统。直接分解只建立一次但可能产生大量 fill-in；
迭代 AMG 避免该 fill-in，却增加 V-cycle、全局归约及收敛敏感性。两条路线还需保存
至多 `ncv` 个分布式 Krylov 向量，并为正交化执行 MPI 通信。实现不对这些成本作
固定倍数假设。
