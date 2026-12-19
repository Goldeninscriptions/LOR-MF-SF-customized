# Work inputs and scripts

`work/` 保存可迁移到测试机器的几何输入和 shell 工作流。本文是本目录唯一的说明
入口；功能设计、批处理和远端运行说明均在此维护，不再另建平行 GUIDE/DESIGN 文档。
`results/`、`logs/` 与各几何的 `batch_summary_*.log` 是运行时产物，不属于算法源码。

## 当前实验优先级

本目录包含当前实验和历史研究资产，文件数量不代表研究优先级：

| 分类 | 当前解释 |
|---|---|
| 当前核心 | `run_eps_derivative_greville_condition_batch_2d.sh`、`run_derivative_mass_condition_batch_2d.sh`、`run_original_mass_condition_batch_2d.sh` 及其结果解析器；分别研究 \(P_K/K\)、混合导数质量近似、原始标量 \(P_M/M\) |
| 当前周期谱支撑 | 一维显式矩阵 EPS 高次数入口，以及 `run_periodic_mass_condition_2d.sh` 与均匀/确定性非均匀二维批次入口研究周期 \(M,P_M,P_M^{-1}M\)；一维38例批次已完成并生成工作簿 |
| 支撑/对照 | 求解器、AMG/Jacobi、FD、K-FD、强扩展和内存脚本；用于解释核心预条件器的实际成本 |
| 基线 | `lor_q1`、Greville/Demko Q1 LOR、高阶 K-GAMG/Jacobi |
| 待定历史分支 | 所有 `trunc_chol*` 脚本和结果；保留以便复核，但当前不优先推进 |
| 废案 | 原始次数 `T_p^T K_g T_p` 刚度替代和 row-sum lumping；不得从历史结果恢复为当前算法 |

数学口径与源码映射以仓库根目录 `DEVELOPMENT_GUIDE.md` 为准。新增或修改实验脚本时，
必须同步维护本表和下方文件职责；未运行、失败或配置不一致的案例不得汇总成成功结果。

## 文件职责

| 文件 | 当前职责 | 关键内容 |
|---|---|---|
| `input/square_2d.txt` | 最小二维轴对齐矩形几何 | 初始 `p=1, n=(1,1)`，物理域 `[0,2] x [0,1]` |
| `input/cube_3d.txt` | 最小三维轴对齐长方体几何 | 初始 `p=1, n=(1,1,1)`，物理域 `[0,2] x [0,1.5] x [0,1]` |
| `input/curved_quadrilateral_2d.txt` | 精确多项式双三次曲边 Patch | 初始 `p=3, n=(1,1)`；使用非零仿射迹与曲边多项式 bubble 完成求解、L2 和条件数分析 |
| `run_case.sh` | 验证参数、拒绝过期 executable，并以 `mpirun -n MPI_RANKS` 运行一个 case | 传入 rank 数、refinement、p/n、point set、LOR 模式、结果路径和可选容差；环境变量控制三个独立功能 |
| `run_batch_square_2d.sh` | 二维矩形批处理入口 | `p={3,...,7}`，`n={(4,4),(16,16),(128,128)}`；默认求解并计算 L2 |
| `run_batch_cube_3d.sh` | 三维长方体批处理入口 | `p={3,...,7}`，`n={(4,4,4),(8,8,8),(16,16,16)}`；限制三维默认规模的立方增长 |
| `run_batch_curved_quadrilateral_2d.sh` | 双三次曲边 Patch 批处理入口 | 与二维矩形采用相同 p/n sweep 和功能默认值；默认完成求解与 L2 |
| `run_batch_common.sh` | 三个入口共享的执行器 | 统一参数验证、逐 case rank 规划、运行、日志和 TSV summary；不直接运行 |
| `run_inner_tolerance_sweep_square_2d.sh` | 固定二维 case 的内层 CG 精度扫描 | 默认扫描 `inner_rtol={1e-10,1e-6,1e-4,1e-3,1e-2}`，汇总内外迭代、时间、真实残差和 L2 误差 |
| `run_greville_mass_condition_2d.sh` | 原 Greville 质量矩阵谱实验的单案例入口 | 仅保留质量矩阵 `T_p^T M_g T_p` 路线，不再包含旧刚度构造 |
| `run_eps_greville_mass_on_mass_batch_2d.sh` | 变换低阶质量阵及其预条件高阶质量阵的顺序批次 | `p=3..7,n=4..1024`，每例依次计算 `cond(P_M)` 与 `cond(P_M^{-1}M_s)`；完整质量空间、断点续跑、共享互斥锁 |
| `run_original_mass_condition_batch_2d.sh` | 原始 `(p,p)` 标量质量阵的新谱批次 | 与 `(M+K)u=b` 的 Dirichlet 自由度一致；完整二维 EPS 分别计算 `cond(M)`、`cond(P_m)` 与广义 `cond(P_m^{-1}M)`，默认只 dry-run |
| `run_periodic_mass_condition_2d.sh` | 周期 `(p,p)` 标量质量谱单例 | 启动 MPI/SLEPc，接受 `m|pm|pminv_m`；标准最小值使用零位移 shift-and-invert，默认物理域为 \((0,2)\times(0,1)\) |
| `run_periodic_mass_condition_1d.sh` | 一维均匀周期质量广义谱单例 | 直接组装一维 `M` 与 `P=T^T M_g T`，以单 rank SLEPc EPS 求 `pminv_m`；默认完整 LAPACK EPS 和严格残差 |
| `run_periodic_mass_condition_uniform_p3_p40_n128_batch_1d.sh` | 一维均匀周期高次数批次 | 固定 `n=128,p=3..40` 的38个广义谱案例；独立结果树、dry-run、断点续跑、失败后继续和 TSV 汇总 |
| `run_periodic_mass_condition_batch_2d.sh` | 周期标量质量二维大规模谱批次 | 默认沿用 `p=3..7,n=4..1024` 和三个 target，顺序执行、断点续跑、TSV 汇总；`n<=p` 记为 `unsupported`，汇总同时记录最小/最大值谱变换，默认只 dry-run |
| `run_periodic_mass_condition_shift_invert_batch_2d.sh` | 周期 shift-and-invert 新旧后端对照复跑 | 固定完整 135 组合和独立输出树；冻结旧 summary、拒绝覆盖旧结果，复用通用批次的顺序执行与断点续跑，默认只 dry-run |
| `run_periodic_mass_condition_nonuniform_batch_2d.sh` | 确定性非均匀周期二维批次 | 固定同一 135 组合；x/y 使用不同且与 `p` 无关的单调正弦 knot 映射，结果写入独立目录，默认只 dry-run |
| `run_periodic_mass_condition_uniform_high_p_n128_batch_2d.sh` | 均匀周期高次数二维批次 | 固定 `n=128`、`p=8..20`，只运行 `pminv_m` 广义谱；13个案例顺序执行、独立输出、可断点续跑，默认只 dry-run |
| `run_periodic_mass_condition_uniform_p20_p40_n128_batch_2d.sh` | 均匀周期次数延伸二维批次 | 固定 `n=128`、`p=20..40`，只运行21个 `pminv_m` 广义谱；`p=20` 与前批重叠，独立输出、可断点续跑，默认只 dry-run |
| `create_periodic_mass_condition_excel.py` | 周期谱格式化工作簿生成器 | 严格校验135行、123成功、12个不支持；输出条件数、谱精度、时间、稀疏度、宏观评价、新旧有效结果对比和原始数据 |
| `create_periodic_mass_condition_nonuniform_excel.py` | 非均匀周期谱工作簿生成器 | 校验固定135行网格和knot统计；输出条件数、谱精度、时间、稀疏度、均匀数值对比、全部原始数据及独立复现所需的非均匀规则与文件指纹，不写主观结论 |
| `create_periodic_mass_condition_uniform_high_p_n128_excel.py` | 均匀周期高次数谱工作簿生成器 | 严格校验 `p=8..20` 的13个 `n=128,pminv_m` 成功结果；输出谱极值、条件数、精度、迭代、稀疏度、时间、复现信息和原始数据，不写主观结论 |
| `create_periodic_mass_condition_uniform_p3_p24_n128_excel.py` | 均匀周期跨批合并工作簿生成器 | 合并 `p=3..7`、`p=8..20` 和延伸批次的 `p=21..24`，核对重叠点 `p=20`，输出 `p=3..24` 条件数折线图、数值表、来源和高次数瓶颈说明 |
| `create_periodic_mass_condition_uniform_p3_p40_n128_1d_excel.py` | 一维均匀周期高次数工作簿生成器 | 校验38个 `n=128,p=3..40,pminv_m` EPS/LAPACK结果；输出条件数及参考线图、谱精度、稀疏度、时间、异常说明、复现指纹和原始数据 |
| `run_derivative_greville_1d.sh` | 新 derivative-space Greville mass 一维单例 | 显式组装 `D,T,M_g,B,P,K_s`，可选 GHEP 与 CG 真残差，输出 CSV |
| `run_derivative_greville_2d.sh` | 新 derivative-space Greville mass 二维单例 | 支持非正方形 `Ex,Ey` 与物理矩形 `Lx,Ly`；两套混合次数导数空间显式组装 |
| `run_derivative_greville_1d_sweep.sh` | 新预条件器一维顺序扫描 | 默认 `p={2,3,4,6,8}`、`E={8,16,32,64,128}`，逐例释放后再运行下一例 |
| `run_derivative_greville_2d_sweep.sh` | 新预条件器二维顺序扫描 | 默认规范中的 p/网格扫描并追加 `(4,7),(7,4)` stride 回归；共享互斥锁避免内存竞争 |
| `run_eps_derivative_greville_condition_batch_2d.sh` | 新刚度预条件器二维谱条件数批次 | 默认计算 `cond(P_DMG)` 与广义 `cond(P_DMG^{-1}K_s)`；设 `TARGETS_LIST="k p pinv_k"` 时同批补充 `cond(K_s)`；逐目标独立进程，支持断点续跑、rank 规划和 TSV 汇总 |
| `run_derivative_greville_solve_batch_2d.sh` | 新刚度预条件器二维大规模求解对比 | 关闭 EPS/SVD，严格顺序比较左 GMRES+内层 CG/GAMG 与右 FGMRES+内层 CG/GAMG；记录组装、AMG/外层 setup、内外求解、迭代、真实残差、L2 和内存；默认仅生成 manifest |
| `run_fd_right_fgmres_batch_2d.sh` | Right FGMRES + FD 二维完整批次 | 固定 45 组 `p=3..7,n=4..1024` 与指定 rank 映射，顺序执行、断点续跑并生成完整状态/性能汇总；默认仅 dry-run |
| `run_fd_left_gmres_batch_2d.sh` | Left GMRES + FD 二维完整批次 | 与右 FD 批次共享 rank、续跑和汇总实现，仅切换为左预条件普通 GMRES；默认仅 dry-run |
| `run_fd_high_order_k_gmres_batch_2d.sh` | 无新 P 的高阶 K-FD 二维完整批次 | 直接从高阶一维质量/刚度张量因子构造精确 K-FD，左 GMRES，复用相同 45 组 rank/续跑/汇总实现 |
| `run_fd_high_order_k_right_fgmres_batch_2d.sh` | 右 FGMRES + 高阶 K-FD 二维完整批次 | 与左 K-FD 使用相同张量因子、45 组配置和结果字段，仅切换为右预条件 FGMRES |
| `run_direct_k_gmres_gamg_batch_2d.sh` | 不使用新 P 的高阶 K 对照批次 | 从上一批 manifest 逐例继承 p/n、MPI ranks、外层容差和 GAMG 参数，直接以 PCGAMG(K) 预条件左 GMRES；不组装新 P，顺序运行并可断点续跑 |
| `run_dmg_amg_cycle_diagnostic_p7_n256_2d.sh` | 新 P 的固定 GAMG-cycle 诊断 | 固定 `p=7,n=256²`，顺序运行右 FGMRES + 1/2/3次残差校正V-cycle；记录层次DOF/nnz、复杂度、cycle时间、单cycle残差衰减，并保留 PETSc log/ksp/info 输出 |
| `make_derivative_greville_solve_comparison_excel.py` | 新 P 与直接 K-GAMG 求解结果工作簿 | 校验三种方法逐例使用相同 ranks/外层容差，生成综合对比、时间/迭代/残差透视表、原始明细和说明 |
| `run_derivative_greville_benchmark_compare_2d.sh` | 原 assembled benchmark 的公平对比入口 | 在相同高阶问题、边界 lift、停止准则下顺序运行原 `lor_q1` 与新 `derivative_greville_mass`，每次同时记录无预条件解 |
| `run_trunc_chol_gamg_tuning_2d.sh` | truncated-Cholesky + 左 GMRES + 内层 CG/GAMG 的四阶段调优 | 依次扫描内层 rtol、GAMG threshold、V-cycle level smoother 步数，再做 p/n 可迁移性扫描；默认只 dry-run |
| `run_trunc_chol_gamg_rtol_p8_n1024_2d.sh` | `p=8,n=1024x1024` 的专用内层 rtol 扫描入口 | 复用四阶段调优器、使用独立 RUN_ID、默认只 dry-run，支持断点续跑 |
| `run_trunc_chol_fgmres_gamg_diagnostic_p8_n1024_2d.sh` | `p=8,n=1024x1024` 的右 FGMRES + 内层 CG/GAMG 诊断扫描 | 固定 `k=4,bp=true`、更严格的内外层绝对容差，并扫描 `inner_rtol=1e-8..1e-3`；默认只 dry-run |
| `run_pc_comparison_p4_p7_n512_n1024_2d.sh` | `p=4..7,n={512,1024}²` 的九种 selected-P 公平对照入口 | 两类 P 各比较右侧三种应用和左 GMRES+GAMG，另含 Greville 一步 CG/Jacobi；共 72 cases，默认只 dry-run |
| `run_pc_comparison_p7_n512_2d.sh` | 上述扩展实验的兼容实现路径 | 保留早期脚本路径；默认参数现已与九组扩展实验一致 |
| `run_pc_comparison_cube_3d_p4_p7_n32_n64.sh` | `p=4..7,n={32,64}³` 的九种方法对照 | 七种 selected-P 方法加 K-Jacobi/K-GAMG，排除 A4/B5，共 72 cases；默认由 case planner 选择 ranks，且只 dry-run |
| `run_pc_baseline_high_order_k_p4_p7_n512_n1024_2d.sh` | 与二维扫描对应的高阶 K 基准 | K1 为左 GMRES+Jacobi(K)，K2 为左 GMRES+GAMG(K)；共 16 cases，写入独立结果目录 |

几何文件中的 p/n 注释供用户阅读；解析器只从 knot vectors 推断实际初始值。控制点
带显式 tensor index，文本书写顺序不影响几何。

`run_case.sh` 会比较 C++/CMake 输入和 `build/assembled_driver` 的修改时间。如果源码
更新后尚未重新构建，它会在启动 MPI 前停止并给出构建命令，避免新脚本向旧程序传入
其尚不认识的 PETSc 选项。

## 功能说明：T 映射谱实验

### 核心算法

- 刚度主线先用精确 \(D_x,D_y\) 进入
  \((p-1,p)\oplus(p,p-1)\) 导数空间，再以两套 consistent Greville mass 形成
  \(P_K\)；
- 导数质量实验直接比较两个精确混合次数质量块与各自的 \(T^TM_gT\) 近似；
- 标量质量主线在原始 \((p,p)\) 空间形成
  \(P_M=T_{(p,p)}^TM_g^{(p,p)}T_{(p,p)}\)，不含导数差分；
- 单矩阵条件数使用标准 SPD 特征值，预条件后条件数使用广义 SPD 特征值，不显式形成
  逆或 \(P^{-1}A\)。

### 源代码与脚本

| 目标 | C++ driver | 批处理入口 | 主要输出 |
|---|---|---|---|
| \(K,P_K\) 与 \(K/P_K\) | `assembled_driver.cpp` | `run_eps_derivative_greville_condition_batch_2d.sh` | `TARGETS_LIST="k p pinv_k"` 下的两组标准条件数和一组广义条件数 |
| 混合导数质量块 | `derivative_mass_condition_2d.cpp` | `run_derivative_mass_condition_batch_2d.sh` | exact/Greville 两类二维标准条件数 |
| 标量 \(M,P_M,M/P_M\) | `greville_mass_condition_driver.cpp` | `run_original_mass_condition_batch_2d.sh` | 三组二维谱结果 |
| 周期标量 \(M,P_M,M/P_M\) | `periodic_mass_condition_2d.cpp` | `run_periodic_mass_condition_batch_2d.sh`、`run_periodic_mass_condition_nonuniform_batch_2d.sh` | 均匀或确定性非均匀 knots 上完整二维 EPS 的两组标准谱与一组广义谱 |
| 一维周期标量 \(M/P_M\) | `periodic_mass_condition_1d.cpp` | `run_periodic_mass_condition_uniform_p3_p40_n128_batch_1d.sh` | 均匀周期 `n=128,p=3..40` 上完整一维广义 EPS 谱 |

各组脚本默认覆盖各自声明的 \(p,n\) 网格，逐案例顺序执行，支持断点续跑，并把失败、
未选择和成功分开记录。原始标量质量和混合导数质量脚本支持 `BATCH_DRY_RUN=1`；
刚度脚本没有 dry-run，应先用 `DEGREES_LIST`、`SIZES_LIST` 和 `TARGETS_LIST` 缩小到
单个案例。标准矩形采用 \((0,2)\times(0,1)\)，Dirichlet 版本只限制原始标量/解空间
自由度，不删除导数空间行。

固定一维均匀周期 `n=128,p=3..40` 的新批次默认只预览38个命令：

```bash
./work/run_periodic_mass_condition_uniform_p3_p40_n128_batch_1d.sh
```

正式运行并允许个别高次数失败后继续：

```bash
BATCH_DRY_RUN=0 RESUME=1 CONTINUE_ON_ERROR=1 \
./work/run_periodic_mass_condition_uniform_p3_p40_n128_batch_1d.sh
```

每个案例直接组装一维 \(M\) 与 \(P_M=T^TM_gT\)，再由 SLEPc EPS 求解
\(Mv=\lambda P_Mv\)。默认 `EPS_TYPE=lapack`、`EPS_TOL=1e-10`、单 MPI rank，且
关闭 Ritz 稳定性提前停止；可显式设 `EPS_TYPE=krylovschur` 作为后端对照。结果写入
`work/results/periodic_mass_condition_uniform_p3_p40_n128_batch_1d/`，日志写入对应
`work/logs/` 目录。`manifest.tsv` 固化设置，`summary.tsv` 区分 `success`、`failure`
和 dry-run 的 `not_run`；重复正式命令会复用配置一致的成功日志。

该批次38例现已全部完成并记录为 `success`。生成格式化工作簿：

```bash
python3 work/create_periodic_mass_condition_uniform_p3_p40_n128_1d_excel.py
```

输出为：

```text
work/results/periodic_mass_condition_uniform_p3_p40_n128_batch_1d/periodic_mass_condition_uniform_p3_p40_n128_1d.xlsx
```

工作簿保留全部38行原始结果，并分别绘制全次数图和 `p=3..38` 趋势图；参考线3仅作
数值对照。说明页原样记录 `p=39` 的 `λmin` 异常和 `p=40` 的 `λmax/κ` 跳升。

二维周期批次不做 Dirichlet 消元，每方向有 `n` 个周期自由度，总自由度为 `n^2`。先预览：

```bash
P_LIST="3" N_LIST="8" BATCH_DRY_RUN=1 \
./work/run_periodic_mass_condition_batch_2d.sh
```

确认后将 `BATCH_DRY_RUN=0`；完整默认批次去掉 `P_LIST/N_LIST` 覆盖。结果写入
`work/results/periodic_mass_condition_batch_2d/summary.tsv`，保留 EPS 极值、迭代、
误差、收敛原因、谱变换、MPI ranks 和计时。标准 \(M/P_M\) 的最小值使用零位移
shift-and-invert 和相应精确周期张量逆；最大值使用 shift，广义问题精确应用
\(P_M^{-1}\)。`spectral_backend=slepc_eps_full_2d`，不以 Fourier 公式或一维极值
乘积替代二维 EPS。断点续跑时，旧成功日志仍会复用，并在新 summary 中标为
`legacy_shift_smallest_real`；旧失败案例会使用新方法重跑。

要让新后端从空结果树完整复跑同一组 135 个组合，同时保留首批目录，运行：

```bash
BATCH_DRY_RUN=0 RESUME=1 CONTINUE_ON_ERROR=1 \
./work/run_periodic_mass_condition_shift_invert_batch_2d.sh
```

该专用入口不接受 `P_LIST/N_LIST/TARGETS_LIST` 来改变实验网格，固定登记
`5 x 9 x 3 = 135` 行，其中 123 行实际执行、12 行因 `n<=p` 为 `unsupported`。
首批结果保持在：

```text
work/results/periodic_mass_condition_batch_2d/
work/logs/periodic_mass_condition_batch_2d/
```

新批次写入：

```text
work/results/periodic_mass_condition_batch_2d_shift_invert/summary.tsv
work/results/periodic_mass_condition_batch_2d_shift_invert/p<P>/n<N>x<N>/*.log
work/logs/periodic_mass_condition_batch_2d_shift_invert/
```

首次启动会把旧 `summary.tsv` 冻结复制到新结果目录的 `baseline_summary.tsv`，并写出
`comparison_manifest.tsv`。之后续跑不会覆盖已经冻结且与当前旧 summary 不同的基线
快照。`RESUME=1` 只复用新结果树中的成功日志，因此不会把旧方法结果误当成新方法
结果。若只想核对 135 个命令和 rank 规划，省略 `BATCH_DRY_RUN=0` 即可。

固定均匀周期网格 `128x128` 的高次数扫描使用独立入口，只计算
`pminv_m`，即完整二维广义问题 \(Mv=\lambda P_Mv\)：

```bash
# 默认dry-run，列出p=8,...,20的13个任务
./work/run_periodic_mass_condition_uniform_high_p_n128_batch_2d.sh

# 正式顺序运行；重复同一命令可断点续跑
BATCH_DRY_RUN=0 RESUME=1 CONTINUE_ON_ERROR=1 \
./work/run_periodic_mass_condition_uniform_high_p_n128_batch_2d.sh
```

默认使用2个MPI ranks和单线程BLAS，可通过 `MPI_RANKS` 覆盖。EPS默认仍为
`EPS_TOL=1e-8`、`EPS_NCV=40`、`EPS_MAX_IT=10000`，并保留现有最小Ritz值稳定性
后备判据及特征对残差记录。结果与控制台日志分别写入：

```text
work/results/periodic_mass_condition_uniform_high_p_n128_batch_2d/
work/logs/periodic_mass_condition_uniform_high_p_n128_batch_2d/
```

`manifest.tsv` 固化次数、网格、目标、MPI ranks和EPS设置；`summary.tsv` 保存13个
案例的谱极值、条件数、迭代、误差、收敛判据与计时。该入口不计算单独的
\(\kappa(M)\) 或 \(\kappa(P_M)\)。

该批次现已完成，13个案例全部为 `success`，且最小特征值全部由 `residual` 判据
收敛。生成格式化工作簿：

```bash
python3 work/create_periodic_mass_condition_uniform_high_p_n128_excel.py
```

输出文件为：

```text
work/results/periodic_mass_condition_uniform_high_p_n128_batch_2d/periodic_mass_condition_uniform_high_p_n128.xlsx
```

工作簿包含 `条件数总览`、`谱精度与迭代`、`等价稀疏度`、`运行时间`、
`实验与复现说明` 和 `原始数据` 六张表；只记录数值、状态和复现信息，不添加
p-robustness 等结果判断。

把上述批次与早期 `p=3..7,n=128,pminv_m` 结果合并，并补入延伸批次中仍可靠的
`p=21..24`，运行：

```bash
python3 work/create_periodic_mass_condition_uniform_p3_p24_n128_excel.py
```

输出为：

```text
work/results/periodic_mass_condition_uniform_p3_p24_n128_combined/periodic_mass_condition_uniform_p3_p24_n128.xlsx
```

该工作簿逐行标记三段数据来源，严格核对后两批重叠的 `p=20`，并在 `条件数总览`
中嵌入 `κ(P⁻¹M)` 随 `p` 变化的折线图。`实验与瓶颈说明` 记录 `p=25,26` 的循环
符号参考偏差，以及 `p=27..40` 的双精度正定性失败；这些点不进入 `p=3..24` 的
有效数值表。原有两个工作簿保持不变。

继续扫描 `p=20,...,40` 时使用另一个独立入口；`p=20` 被有意保留为与上一批的
重叠校验点：

```bash
# 默认dry-run，列出21个任务
./work/run_periodic_mass_condition_uniform_p20_p40_n128_batch_2d.sh

# 正式顺序运行；重复同一命令可断点续跑
BATCH_DRY_RUN=0 RESUME=1 CONTINUE_ON_ERROR=1 \
./work/run_periodic_mass_condition_uniform_p20_p40_n128_batch_2d.sh
```

该批仍固定均匀周期 `128x128`，只计算 `pminv_m`，默认使用2个MPI ranks并沿用
`EPS_TOL=1e-8`、`EPS_NCV=40`、`EPS_MAX_IT=10000`。结果写入：

```text
work/results/periodic_mass_condition_uniform_p20_p40_n128_batch_2d/
work/logs/periodic_mass_condition_uniform_p20_p40_n128_batch_2d/
```

`manifest.tsv` 记录21个次数、重叠次数、MPI ranks和EPS设置；`summary.tsv` 保留
谱极值、条件数、迭代、误差、判据和计时。正式运行已完成全部21次尝试：
`p=20..26` 共7例成功，`p=27..40` 共14例失败。`p=27..38` 的EPS最小广义
Ritz值为非正并被SPD检查拒绝；`p=39,40` 在SLEPc以 \(P\) 为内积做正交化时报告
度量数值不定。该现象与一维 \(P=T^TM_gT\) 的条件数随次数快速增长、二维张量积
进一步平方放大一致；现有结果不得把失败点汇总为有效条件数。
此外，循环符号诊断表明 `p=25,26` 虽为 `success`，所得条件数相对参考值已分别
偏离约 `5.1e-3` 和 `2.35e-1`，不能只根据EPS残差判为可靠。

确定性非均匀对照使用独立入口：

```bash
# 默认 dry-run，先核对 135 行计划
./work/run_periodic_mass_condition_nonuniform_batch_2d.sh

# 正式顺序运行并允许失败后继续；再次执行同一命令即可断点续跑
BATCH_DRY_RUN=0 RESUME=1 CONTINUE_ON_ERROR=1 \
./work/run_periodic_mass_condition_nonuniform_batch_2d.sh
```

该批次不含随机扰动。对 `s_i=i/n` 固定使用

\[
F_x(s)=s+\frac{0.35}{2\pi}\sin(2\pi s),\qquad
F_y(s)=s+\frac{0.25}{4\pi}
\left[\sin(4\pi s+\pi/3)-\sin(\pi/3)\right].
\]

同一 `n` 的所有 `p` 使用同一断点集，不同 `n` 从同一连续映射采样；两映射严格
单调且网格比随 `n` 有界。延拓仍复制末端 `p` 个 spans 到左侧、开头 `p` 个 spans
到右侧。结果和控制台日志分别位于
`work/results/periodic_mass_condition_nonuniform_batch_2d/` 与
`work/logs/periodic_mass_condition_nonuniform_batch_2d/`；`manifest.tsv` 固化映射，
`summary.tsv` 额外记录 profile、四个 span 极值和两个 mesh ratio。该目录与两批均匀
结果完全分离。

该批次已完成，`summary.tsv` 含 123 个 `success`、12 个按设计记录的
`unsupported`，没有 `failed`。生成独立可复现工作簿：

```bash
python3 work/create_periodic_mass_condition_nonuniform_excel.py
```

输出文件为：

```text
work/results/periodic_mass_condition_nonuniform_batch_2d/periodic_mass_condition_numbers_2d_nonuniform.xlsx
```

工作簿的数据展示沿用前一周期谱工作簿的条件数、谱精度、稀疏度、时间和原始数据
粒度；另附非均匀映射、周期延拓、运行命令、EPS参数和SHA-256文件指纹。表内只给出
数值、状态和相对比值，不给出 p/h-robustness 等主观判断。

全量结果完成后生成与此前条件数实验同风格的 Excel：

```bash
python3 work/create_periodic_mass_condition_excel.py
```

输出文件为：

```text
work/results/periodic_mass_condition_batch_2d_shift_invert/periodic_mass_condition_numbers_2d_shift_invert.xlsx
```

工作簿含8张表：`条件数总览`、`谱极值与精度`、`运行时间`、`等价稀疏度`、
`宏观评价`、`新旧有效结果对比`、`原始数据` 和 `说明`。灰色单元格表示 `n<=p`
的12个不支持组合；旧批失败而新批成功的9个案例只标记状态，不虚构旧数值。

### 数学口径和限制

`M_{p-1}\approx T^TM_gT` 是一般次数下需要验证的谱近似，不应写成精确恒等式。
刚度实验的“质量阵”是两个混合次数块的直和，标量质量实验才是普通 \((p,p)\) 质量阵。
所有 \(M_g\) 都是 P1/Q1 consistent mass；旧的原始空间 \(T_p^TK_gT_p\) 刚度替代和
row-sum lumping 属于废案。完整公式和尺寸以根目录 `DEVELOPMENT_GUIDE.md` 为准。

## 功能说明：Fast Diagonalization

### 核心算法

FD 对每个方向求广义特征分解

\[
A_dU_d=B_dU_d\Lambda_d,\qquad U_d^TB_dU_d=I,
\]

再以方向变换、除以张量特征值和、逆变换应用逆。对当前 \(P_K\)，一维因子是

\[
A_d=R_d^TD_d^TT_{q,d}^TM_{g,q,d}T_{q,d}D_dR_d,
\qquad
B_d=R_d^TT_{p,d}^TM_{g,p,d}T_{p,d}R_d.
\]

高阶 K-FD 基线则使用精确一维 B-spline 刚度/质量因子。FD 只改变逆的应用方式，
既不重新定义 \(P_K\)，也不是当前研究主线。

### 源代码与验证

- `include/Solver/FastDiagonalizationPC.hpp`：2D/3D 上下文、算子来源和阶段统计；
- `src/Solver/FastDiagonalizationPC.cpp`：一维广义特征分解、二维双 slab 通信与 3D
  复制式诊断实现；
- `src/Assembly/DerivativeGrevilleStiffness.cpp`：当前 \(P_K\) 的一维 FD 因子；
- `src/Solver/LinearSolver.cpp`：`right_fgmres_fd`、`left_gmres_fd`、
  `left_gmres_k_fd`、`right_fgmres_k_fd`；
- `examples/fast_diagonalization_validation.cpp` 与
  `fast_diagonalization_mpi_validation.cpp`：显式矩阵残差、布局往返和 MPI 正确性验证。

二维后端复制一维 eigendata，但不 gather 全局二维向量；它在 PETSc Vec、Y slab 和 X
slab 间使用预先缓存的 `MPI_Alltoallv` 计划。适用范围是实双精度、单张量积 patch、
全 Dirichlet、单位参数区间和坐标对齐仿射矩形。rank 数不能超过任一方向自由度数。
三维后端会在每个 rank 复制完整变换向量，只适合中等规模正确性/内存诊断，不能称为
可扩展 3D FD。

快速验证命令：

```bash
./build/fast_diagonalization_validation
mpirun -n 2 ./build/fast_diagonalization_mpi_validation \
  -p 3 -ex 8 -ey 12 -lx 2 -ly 1
ctest --test-dir build -R fast_diagonalization --output-on-failure
```

### 二维 45 组批处理

四个入口分别为：

```bash
./work/run_fd_right_fgmres_batch_2d.sh
./work/run_fd_left_gmres_batch_2d.sh
./work/run_fd_high_order_k_gmres_batch_2d.sh
./work/run_fd_high_order_k_right_fgmres_batch_2d.sh
```

默认均只生成计划；增加 `--execute` 后顺序运行。扫描
`p={3,4,5,6,7}`、`n={4,8,...,1024}`，支持 `--p`、`--n`、`--run-id`、
`--run-dir`、默认断点续跑和 `--no-resume`。derivative-Greville FD 使用
`derivative_greville_mass`，高阶 K-FD 使用 `high_order_stiffness_tensor`。公共 rank
映射为 `n<=64:1`、`128:2`、`256:7`、`512:27`、`1024:56`。

脚本默认固定 OMP/OpenBLAS/MKL/BLIS 为单线程并检查 CPU affinity。输出目录位于
`work/results/fast_diagonalization_2d/`，每个 run 包含 `manifest.tsv`、覆盖全部 45
组状态的 `summary.tsv`、`failures.tsv`、`cases/`、`logs/` 和 `status/`。只有模式、
矩阵来源、rank、FD 生命周期、正收敛原因、真实残差和 L2 字段均有效的结果才可复用；
失败不阻断后续案例，也不能标成成功。`outer_setup_s` 已包含 FD setup，
`outer_solve_s` 已包含全部 FD apply，不能重复相加。

## 远端构建与批处理

远端 macOS/Linux 机器先维护 `conf/system_lib_loading.cmake`，然后构建：

```bash
cmake -S examples -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

普通几何批次先 dry-run，再顺序执行，避免共享 CPU/内存：

```bash
BATCH_DRY_RUN=1 MAX_MPI_RANKS=32 ./work/run_batch_square_2d.sh
BATCH_DRY_RUN=1 MAX_MPI_RANKS=32 ./work/run_batch_cube_3d.sh
BATCH_DRY_RUN=1 MAX_MPI_RANKS=32 ./work/run_batch_curved_quadrilateral_2d.sh
```

`MPI_RANK` 固定所有案例的 rank 数，`MAX_MPI_RANKS` 只限制自动规划，`MPIEXEC` 可改写
launcher。正式运行应保持 `OMP_NUM_THREADS=1` 及 BLAS 单线程，除非实验明确研究混合
并行。每个案例保留独立日志；失败后继续，批次最终以非零状态报告。重新运行前可缩小
案例列表或直接调用 `run_case.sh`。任何远端结果都必须记录实际 ranks、线程、容差和
配置哈希，不能仅凭文件存在判断成功。

## 内层 CG 容差扫描

二维 `p=3, n=(512,512)` 的默认扫描可直接运行：

```bash
MPI_RANK=27 ./work/run_inner_tolerance_sweep_square_2d.sh
```

建议先用小网格 dry-run 检查远端配置：

```bash
BATCH_DRY_RUN=1 SWEEP_N=32,32 MPI_RANK=2 \
  ./work/run_inner_tolerance_sweep_square_2d.sh
```

扫描脚本默认使用 `INNER_PC=gamg`；设置 `INNER_PC=jacobi` 会生成独立的基线目录和
TSV。`INNER_RTOLS` 用空格分隔自定义扫描点；`INNER_ATOL` 默认 `1e-50`，避免绝对容差
掩盖相对容差实验。`SWEEP_P`、`SWEEP_N`、`OUTER_RTOL`、`OUTER_ATOL` 和
`COMPUTE_L2_ERROR` 也可由环境变量覆盖。结果汇总写入独立 TSV，不覆盖普通批处理。

### 待定 truncated-Cholesky 单算例

以下入口只为复核历史结果保留，不代表当前优先级。

新 tensor 来源通过环境变量传递，不改变 `run_case.sh` 的 8/12 个位置参数：

```bash
PRECONDITIONER_MATRIX_SOURCE=truncated_cholesky_tensor \
TRUNC_CHOL_K=2 COMPUTE_TRUNCATION_CERTIFICATE=true \
COMPUTE_SPECTRAL_CONDITION_NUMBER=true EPS_TOL=1e-8 EPS_NCV=100 \
./work/run_case.sh 2 input/square_2d.txt k_refine 4 16,16 \
  greville left_cg_lu results/truncated_p4.log
```

这些变量及 `EPS_MAX_IT` 会由 `run_batch_common.sh` 传给二维/三维批处理。
`VERIFY_TENSOR_IDENTITY=true` 可开启独立张量恒等式验证；
`TRUNC_CHOL_MAX_MEMORY_BYTES` 设置装配前的保守内存上限（默认 64 GiB）。
二维和三维批处理中的 `COMPUTE_CONDITION_NUMBER`、EPS/SVD 开关均可由环境变量
覆盖，并已编码进结果文件名以避免不同配置互相覆盖。

## 历史基线谱实验

以下是传统 LOR/早期 Greville tensor 的基线入口。新实验应优先使用上文三组当前
T 映射谱脚本，除非目的明确是复核旧数据。

两个专用广义谱测试入口只组装高阶/LOR 矩阵并执行 EPS，不求 PDE 解或 SVD：

```bash
./work/test_generalized_condition_2d_p7_n1024.sh
./work/test_generalized_condition_3d_p5_n32.sh
```

默认分别使用 56 和 8 个 MPI rank，可用 `MPI_RANKS` 覆盖。两个脚本的最大、最小
特征值求解均对 `M^{-1}A` 使用紧容差 CG+PETSc GAMG；末尾附加的参数
会原样传给 driver，可覆盖任意 `eigmax_`/`eigmin_` 选项。

Greville tensor 新预条件子的完整二维条件数批次使用：

```bash
MAX_MPI_RANKS=56 ./work/run_eps_greville_condition_batch_2d.sh
python3 ./work/make_greville_condition_number_excel.py
```

该批次保留 UCX 原生传输选择，严格等待一个 `mpirun` 退出后再启动下一个。默认
`RESUME=true`；失败后再次执行会跳过已经收敛的结果。`DEGREES_LIST`、`SIZES_LIST`
和 `TARGETS_LIST` 可用于局部重跑，例如只测试
`DEGREES_LIST=7 SIZES_LIST=1024 TARGETS_LIST=pinv_k`。

最小特征值默认还启用受残差保护的长期稳定性判据。只有在至少 300
次迭代后，最近 100 个有效 Ritz 更新（通常覆盖至少 100 次外层迭代）的
Ritz 值相对跨度不超过 `5e-6`，并且
SLEPc 相对误差估计已经低于 `1e-2` 时，才会在标准 `eps_tol` 尚未满足的情况下
提前接受。可分别用 `EIGMIN_STABILITY_WINDOW`、`EIGMIN_STABILITY_TOL`、
`EIGMIN_STABILITY_RESIDUAL` 和 `EIGMIN_STABILITY_MIN_IT` 调整；设
`-eigmin_eps_stability_stop false` 可完全禁用。结果文件会明确记录采用
`residual` 还是 `ritz_stability`，以及最终实际相对残差和窗口跨度。

## 待定历史分支：truncated-Cholesky 与其对照

本节保留可复现实验命令，但不再指导当前算法设计。若重新启用该方向，应先更新
根开发指南中的状态分类。

专用 truncated-Cholesky 扫描使用：

```bash
RUN_ID=manual-2d BATCH_DRY_RUN=1 ./run_trunc_chol_sweep_2d.sh
RUN_ID=manual-3d BATCH_DRY_RUN=1 ./run_trunc_chol_sweep_3d.sh
# 审阅 manifest.tsv 后，由用户自行设置 BATCH_DRY_RUN=0。
```

默认求解方式为 `SOLVER_MODES="left_gmres_cg_jacobi"`，还可选择 `lu`、
`left_gmres_cg_jacobi`、`right_gmres_cg_jacobi`、`left_gmres_cg_gamg`、
`right_gmres_cg_gamg`、`cg_jacobi` 或 `cg_gamg`。显式左右名称映射到普通
GMRES + 内层 CG/Jacobi 或 CG/GAMG，短名称映射到右 FGMRES。边界开关
默认同时扫描 `true false`。正式 sweep 默认设置
`COMPUTE_UNPRECONDITIONED_SOLUTION=false` 并关闭 EPS/SVD/张量恒等式验证。
`summary.tsv` 中 `not_applicable` 表示算法没有相应概念（如 AMG-only/LU 的内层
CG 次数），`NA` 表示失败、未开始或结果中没有该量，`not_computed` 是 driver 对
明确禁用功能的状态。时间单位为秒，内存字段为字节。
曲边入口必须继续使用默认 `lor_q1`。

专用 sweep 默认使用外层 `rtol=1e-6, atol=1e-9`，内层 CG
`rtol=atol=1e-6`。这些容差被显式写入 manifest、配置哈希和 driver 参数；如需
覆盖，仍可设置 `OUTER_RTOL`、`OUTER_ATOL`、`INNER_RTOL` 和 `INNER_ATOL`。

准备左普通 GMRES + 内层 CG/Jacobi 批处理：

```bash
RUN_ID=left-gmres-cg-jacobi-2d \
  BATCH_DRY_RUN=1 ./run_trunc_chol_sweep_2d.sh
RUN_ID=left-gmres-cg-jacobi-3d \
  BATCH_DRY_RUN=1 ./run_trunc_chol_sweep_3d.sh
```

左预条件普通 GMRES 可能按预条件残差判停，结果筛选应同时检查输出中的
`relative_true_residual`，不能只看 PETSc 的 KSP reason。

准备左普通 GMRES + 内层 CG/GAMG 对照组：

```bash
RUN_ID=left-gmres-cg-gamg-2d SOLVER_MODES="left_gmres_cg_gamg" \
  BATCH_DRY_RUN=1 ./run_trunc_chol_sweep_2d.sh
RUN_ID=left-gmres-cg-gamg-3d SOLVER_MODES="left_gmres_cg_gamg" \
  BATCH_DRY_RUN=1 ./run_trunc_chol_sweep_3d.sh
```

### GAMG 四阶段参数调优

独立脚本 `run_trunc_chol_gamg_tuning_2d.sh` 不修改或覆盖已有 sweep 结果。固定外层
左 GMRES 与内层 CG/GAMG，按以下阶段手动运行：

```bash
# 1. p=8,n=256：固定 threshold/smoother，扫描内层 rtol
RUN_ID=gamg-study TUNING_STAGE=rtol BATCH_DRY_RUN=1 \
  ./run_trunc_chol_gamg_tuning_2d.sh
RUN_ID=gamg-study TUNING_STAGE=rtol BATCH_DRY_RUN=0 \
  ./run_trunc_chol_gamg_tuning_2d.sh

# 2. 根据 summary_rtol.tsv 选择仍保持真实残差和 L2 的最大 rtol
RUN_ID=gamg-study TUNING_STAGE=threshold SELECTED_INNER_RTOL=1e-6 \
  BATCH_DRY_RUN=0 ./run_trunc_chol_gamg_tuning_2d.sh

# 3. 固定选择的 rtol/threshold，扫描每层平滑步数
RUN_ID=gamg-study TUNING_STAGE=smooth SELECTED_INNER_RTOL=1e-6 \
  SELECTED_GAMG_THRESHOLD=0.05 BATCH_DRY_RUN=0 \
  ./run_trunc_chol_gamg_tuning_2d.sh

# 4. 把选中的三元组用于 p=4..8、n=32,64,128,256
RUN_ID=gamg-study TUNING_STAGE=transfer SELECTED_INNER_RTOL=1e-6 \
  SELECTED_GAMG_THRESHOLD=0.05 SELECTED_GAMG_SMOOTH_STEPS=2 \
  BATCH_DRY_RUN=0 ./run_trunc_chol_gamg_tuning_2d.sh
```

每阶段分别生成 `manifest_<stage>.tsv` 和 `summary_<stage>.tsv`。汇总包含
`T_setup_pc_s`、`T_setup_total_s`、`N_inner`、`N_outer`、`T_solve_s`、真实相对残差
和 `L2_error`；调优首先比较 `T_solve_s`，不能仅以 `N_inner` 最少作为最优标准。
`GAMG_SMOOTH_STEPS` 控制 V-cycle 各 level smoother 的迭代步数，不是插值算子的
`pc_gamg_agg_nsmooths`。脚本支持 `RESUME=1`、`TIMEOUT_SEC`、`FAIL_FAST`、
`MPI_RANK` 和 `MAX_MPI_RANKS`。

昂贵的 `p=8,n=1024x1024` rtol 对照使用独立入口，不会覆盖上述 `p=8,n=256`
结果：

```bash
BATCH_DRY_RUN=1 ./run_trunc_chol_gamg_rtol_p8_n1024_2d.sh
BATCH_DRY_RUN=0 ./run_trunc_chol_gamg_rtol_p8_n1024_2d.sh
```

默认扫描 `1e-10 1e-8 1e-7 1e-6 1e-5 1e-4 1e-3 1e-2`，可用
`INNER_RTOLS` 缩小集合。固定 RUN_ID 为 `p8-n1024-gamg-rtol`，因此中断后以同一命令
重启会复用成功标记；可通过 `RUN_ID` 显式改名。

右 FGMRES 诊断组使用独立入口和结果目录，保留上述全部结果：

```bash
BATCH_DRY_RUN=1 ./run_trunc_chol_fgmres_gamg_diagnostic_p8_n1024_2d.sh
BATCH_DRY_RUN=0 ./run_trunc_chol_fgmres_gamg_diagnostic_p8_n1024_2d.sh
```

该组默认复用上一组实际采用的 107 ranks，并固定
`outer_rtol=1e-8, outer_atol=1e-10, inner_atol=1e-12, k=4, bp=true`；扫描点为
`inner_rtol={1e-8,1e-7,1e-6,1e-5,1e-4,1e-3}`。这里 `1e-3` 只是待比较的最后一个
扫描点，不是调优器或通用求解器的默认容差。结果应同时比较 `N_inner`、
`relative_true_residual` 与 `L2_error`，从中选择不再明显受代数误差影响的最大容差。

### p=4..7、512²/1024² 九种 selected-P 方法对照

专用入口 `run_pc_comparison_p4_p7_n512_n1024_2d.sh` 使用 `square_2d`，默认扫描
`p={4,5,6,7}` 与 `n={(512,512),(1024,1024)}`。512² 默认使用 27 ranks，1024²
默认使用 107 ranks，并采用共同的外层容差
`rtol=1e-6,atol=1e-9`。需要嵌套 CG 的
方法默认使用 `inner_rtol=1e-3,inner_atol=1e-12`；较小的绝对容差用于避免它掩盖
本次指定的相对容差。每个 p/n 组合运行九组方法：

1. A1：truncated-Cholesky `P` + 右 FGMRES + 内层 CG/GAMG；
2. A2：truncated-Cholesky `P` + 右 FGMRES + 直接 GAMG；
3. A3：truncated-Cholesky `P` + 右 FGMRES + 直接 `diag(P)^{-1}` Jacobi；
4. A4：truncated-Cholesky `P` + 左普通 GMRES + 直接 GAMG；
5. B1：Greville Q1-LOR `P` + 右 FGMRES + 内层 CG/GAMG；
6. B2：Greville Q1-LOR `P` + 右 FGMRES + 直接 GAMG；
7. B3：Greville Q1-LOR `P` + 右 FGMRES + 直接 `diag(P)^{-1}` Jacobi；
8. B4：Greville Q1-LOR `P` + 右 FGMRES + 一步内层 CG/Jacobi；
9. B5：Greville Q1-LOR `P` + 左普通 GMRES + 直接 GAMG。

其中 B4 的“一次内迭代”严格实现为一次 CG/Jacobi 迭代；它达到迭代上限时，
`inner_failed_applications` 可能非零，这是固定一步近似逆的诊断信息，不等同于外层
批处理失败。A2/A3/B2/B3 不启动内层 CG，因此其内层迭代字段为
`not_applicable`。

先预览计划，再用相同 `RUN_ID` 正式运行：

```bash
BATCH_DRY_RUN=1 ./work/run_pc_comparison_p4_p7_n512_n1024_2d.sh
BATCH_DRY_RUN=0 ./work/run_pc_comparison_p4_p7_n512_n1024_2d.sh
```

可显式指定资源，例如：

```bash
RUN_ID=p4-p7-n512-n1024-nine-way \
  BATCH_DRY_RUN=0 ./work/run_pc_comparison_p4_p7_n512_n1024_2d.sh
```

`MPI_RANK_512` 和 `MPI_RANK_1024` 可分别覆盖默认 ranks；`MPI_RANK` 会统一覆盖
两个网格。`DEGREES` 与 `ELEMENT_CASES` 可缩小扫描集合。`GAMG_THRESHOLD` 与
`GAMG_SMOOTH_STEPS` 同时作用于 A1/A2/A4/B1/B2/B5；默认分别为 `0.0` 和 `1`，
并通过统一的 `inner_` PETSc 前缀传递。

默认结果位于
`work/results/pc_comparison_2d/<RUN_ID>/`，其中 `manifest.tsv` 保存实际参数与命令，
`summary.tsv` 每组一行，包含 K/P 构造时间、AMG setup、外层 setup/solve、PC apply、
内层 CG、L2 与端到端时间，以及迭代数、应用次数、reason、真实残差、nnz 和内存。
`not_applicable` 表示算法没有该概念；`not_recorded` 表示理论上存在但当前无法可靠
取得。公平比较应使用端到端时间或明确的非嵌套阶段；`T_pc_apply_s` 和
`T_inner_CG_s` 都嵌套在 `T_outer_solve_s` 中，不能重复相加。

可用 `OUTER_RTOL`、`OUTER_ATOL`、`INNER_RTOL`、`INNER_ATOL`、`INNER_MAX_IT`、
`TRUNC_CHOL_K`、`TRUNC_CHOL_BOUNDARY_PROTECTION`、`GAMG_THRESHOLD` 和
`GAMG_SMOOTH_STEPS` 做显式覆盖。默认
`TRUNC_CHOL_K=auto`，逐 p 计算 `ceil(p/2)`。脚本关闭 EPS/SVD 和无预条件重复求解，
只计算九组预条件解、真实残差与物理域 L2 误差。尤其应比较 A4/B5 与对应右预条件
组的 `relative_true_residual`、`L2_error`，不能仅依据左 GMRES 的 KSP reason。

### 3D cube 七种 selected-P 方法与两个高阶 K 基准

三维入口固定使用 `cube_3d`，扫描 `p={4,5,6,7}` 和
`n={(32,32,32),(64,64,64)}`。它生成 A1/A2/A3/B1/B2/B3/B4，并增加：

1. K1：高阶 `K` + 左普通 GMRES + `PCJACOBI(K)`；
2. K2：高阶 `K` + 左普通 GMRES + `PCGAMG(K)`。

脚本不包含 A4/B5，共九种方法、72 个 case：

```bash
RUN_ID=cube3d-p4-p7-n32-n64-nine-way \
  BATCH_DRY_RUN=1 ./work/run_pc_comparison_cube_3d_p4_p7_n32_n64.sh
RUN_ID=cube3d-p4-p7-n32-n64-nine-way \
  BATCH_DRY_RUN=0 ./work/run_pc_comparison_cube_3d_p4_p7_n32_n64.sh
```

默认 `MPI_RANK=default`，因此每个 p/n 由 `case_planner` 根据实际自由度选择 ranks；
可以用 `MAX_MPI_RANKS` 限制自动规划，或用 `MPI_RANK` 为全部 72 个 case 固定相同
ranks。例如：

```bash
MAX_MPI_RANKS=64 BATCH_DRY_RUN=0 \
  ./work/run_pc_comparison_cube_3d_p4_p7_n32_n64.sh
```

输出写入
`work/results/pc_comparison_cube_3d/<RUN_ID>/`，目录结构和 `summary.tsv` 字段与二维
批次相同。三维规模对内存更敏感；默认 64 GiB 预检上限可用
`TRUNC_CHOL_MAX_MEMORY_BYTES` 覆盖，超过上限的 case 会记录为 `skipped_memory`，不会
继续装配 P。

### 二维高阶 K 基准

独立基准脚本只运行以下两种方法，不组装 truncated-Cholesky 或 Greville LOR 矩阵：

1. K1：高阶 `K` + 左普通 GMRES + `PCJACOBI(K)`；
2. K2：高阶 `K` + 左普通 GMRES + `PCGAMG(K)`。

它与二维 selected-P 批次使用相同的 `p={4,5,6,7}`、
`n={(512,512),(1024,1024)}`、外层容差和默认 ranks，共 16 个 case：

```bash
RUN_ID=high-order-k-p4-p7-n512-n1024 \
  BATCH_DRY_RUN=1 ./work/run_pc_baseline_high_order_k_p4_p7_n512_n1024_2d.sh
RUN_ID=high-order-k-p4-p7-n512-n1024 \
  BATCH_DRY_RUN=0 ./work/run_pc_baseline_high_order_k_p4_p7_n512_n1024_2d.sh
```

结果位于 `work/results/pc_baseline_high_order_k_2d/<RUN_ID>/`。直接 PETSc PC 没有经过
计时 shell，所以单独的 PC setup/apply 次数与时间标为 `not_separately_timed` 或
`not_recorded`；这些成本已经包含在 `T_outer_setup_s` 和 `T_outer_solve_s` 中。
K-GAMG 使用无前缀参数 `-pc_gamg_threshold` 和 `-mg_levels_ksp_max_it`，脚本仍通过
统一的 `GAMG_THRESHOLD`、`GAMG_SMOOTH_STEPS` 环境变量配置。

前述 `p=8,n=1024` 容差扫描显式固定为 `left_gmres_cg`，用于保留左预条件标准
GMRES 对照。PETSc
对该组合监测预条件残差，宽松且
随右端项变化的内层 CG 可能导致它先于原方程真实残差收敛；因此不能只按耗时选择
容差，必须同时检查 TSV 中的 `relative_residual_LOR` 与 `L2_error_LOR`。右预条件
FGMRES 已作为独立的 `right_fgmres_cg` 配置提供，不能与本扫描的迭代数直接混为
同一方法。

单 case 和普通批处理同样接受 `OUTER_RTOL`、`OUTER_ATOL`、`OUTER_DTOL`、
`OUTER_MAX_IT` 以及对应的 `INNER_*` 环境变量。`run_case.sh` 的四个尾部位置参数
优先级最高。

## 单算例

```bash
./work/run_case.sh \
  MPI_RANKS GEOMETRY_FILE REFINEMENT P N_TUPLE LOR_POINTS LOR_PC OUTPUT_FILE \
  [OUTER_RTOL OUTER_ATOL INNER_RTOL INNER_ATOL]
```

例如：

```bash
./work/run_case.sh \
  4 \
  work/input/square_2d.txt \
  k_refine 5 16,16 \
  greville left_gmres_fixed_jacobi \
  work/results/k_refine_p5_n16x16_left_gmres_fixed_jacobi.log
```

合法枚举值：

```text
REFINEMENT = p_refine | h_refine | k_refine
LOR_POINTS = greville | demko
LOR_PC = left_cg_lu | right_gmres_lu | left_gmres_cg |
         right_gmres_cg | right_fgmres_cg | right_fgmres_amg |
         right_fgmres_jacobi | right_fgmres_fd | left_gmres_fd |
         left_gmres_k_fd | right_fgmres_k_fd | left_gmres_amg |
         left_gmres_jacobi | left_gmres_k_jacobi |
         left_gmres_k_gamg | right_gmres_k_gamg |
         left_gmres_fixed_jacobi
INNER_PC = jacobi | gamg  # 仅用于三个 *_cg 方案
```

`right_fgmres_fd` 使用分布式双 slab FD；MPI rank 必须不超过两个方向的
自由度数。算法、源码、数学和批处理说明统一见下文“功能说明：Fast
Diagonalization”。

## 批处理

三个几何入口各自保存 case 配置并复用 `run_batch_common.sh`。二维矩形的默认配置为：

```bash
refinement="k_refine"
degrees=(3 4 5 6 7)
element_cases=("4,4" "16,16" "128,128")

lor_points="greville"
# lor_points="demko"

mpi_rank=${MPI_RANK:-default}
# 其他八个完整方案及其配套参数在实际脚本中以注释块列出。
# 当前只暴露方案 B：
lor_pc="left_gmres_fixed_jacobi"
outer_rtol="1.0e-10"
outer_atol="1.0e-10"
outer_dtol="1.0e4"
outer_max_it="10000"
fixed_jacobi_steps="4"
fixed_jacobi_omega="0.6666666666666667"

compute_solution=true
compute_l2_error=true
compute_condition_number=false

svd_tol="1.0e-8"
svd_max_it="100000"
svd_ncv="100"
```

实际的三个几何入口都把九种方案写成独立配置块。切换时应先注释当前整个方案 B 块，
再取消注释目标块中的方案名和配套参数；不要同时暴露两个 `lor_pc` 赋值。公共执行器
会在 dry-run 中打印当前方案真正使用的参数。每个方案块都显式给出外层
`outer_rtol`、`outer_atol`、`outer_dtol` 和 `outer_max_it`，可以直接用于批处理精度扫描。

单算例也可以用环境变量覆盖 SVD 设置，例如：

```bash
COMPUTE_SOLUTION=true \
COMPUTE_L2_ERROR=false \
COMPUTE_CONDITION_NUMBER=true \
SVD_MAX_IT=200000 SVD_NCV=160 \
./work/run_case.sh ...
```

`COMPUTE_L2_ERROR=true` 要求 `COMPUTE_SOLUTION=true`。条件数分析与求解、L2
误差相互独立；默认关闭，以免普通批处理中隐式启动四次昂贵的 SLEPc 奇异值求解。

批处理 summary 的 `elapsed_s` 是包括几何、组装、求解和误差分析在内的整例时间。
求解器的 setup、外层时间与嵌套预条件成本保存在每个 case 的结果文件
和控制台日志中，适合用于论文中的求解阶段对比。

分别预览三个批处理而不启动计算：

```bash
BATCH_DRY_RUN=1 ./work/run_batch_square_2d.sh
BATCH_DRY_RUN=1 ./work/run_batch_cube_3d.sh
BATCH_DRY_RUN=1 ./work/run_batch_curved_quadrilateral_2d.sh
```

正式运行时选择对应几何入口，例如：

```bash
./work/run_batch_square_2d.sh
```

每个入口使用独立的 `work/results/<geometry>/`、`work/logs/<geometry>/` 和
`work/batch_summary_<geometry>.log`，case 名包含预条件方向、内层预条件器及
solve/L2/condition 三个开关。
单个 case 失败后脚本继续余下计划，最后以非零状态报告整个 batch 存在失败。

三个入口统一默认执行组装、求解和 L2 误差分析，并关闭条件数分析。三者使用同一个
非零仿射 Dirichlet lifting；轴对齐几何和曲边几何分别使用正弦与多项式内部 bubble，
二维自然忽略第三坐标。
