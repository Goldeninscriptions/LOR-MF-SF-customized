# LOR-MF-SF customized

面向高阶 B-spline 离散的 CPU/MPI 研究原型。当前研究中心是基于 Greville 配置矩阵
\(T\) 与低阶一致质量阵 \(M_g\) 的分解近似，而不是 truncated-Cholesky 或 FD。
完整数学定义、源码职责和研究状态以 [DEVELOPMENT_GUIDE.md](DEVELOPMENT_GUIDE.md)
为准。

## 当前主线

仓库当前研究两类不能混淆的 \(T\) 映射预条件器：

1. 高阶刚度：在精确导数分解基础上，用两个混合次数导数空间的
   \(T^TM_gT\) 近似导数质量阵；
2. 高阶标量质量：直接在原始 \((p,p)\) 空间用 \(T^TM_gT\) 近似 \(M\)。

二维刚度预条件器为

\[
P_K=\frac{L_y}{L_x}(T_xD_xR)^TM_{g,x}(T_xD_xR)
   +\frac{L_x}{L_y}(T_yD_yR)^TM_{g,y}(T_yD_yR),
\]

其中 \(T_x\) 属于 \((p-1,p)\)，\(T_y\) 属于 \((p,p-1)\)。其内部质量结构是这两个
导数分量的分块直和，不是普通 \((p,p)\) 标量质量阵。

二维标量质量预条件器为

\[
P_M=T_{(p,p)}^TM_g^{(p,p)}T_{(p,p)},
\]

这里 \(T_{(p,p)}\) 和 \(M_g^{(p,p)}\) 都属于原始次数空间，不含导数差分。两条路径
均使用 P1/Q1 consistent mass，不使用 row-sum lumping。

## 研究状态

| 分类 | 内容 |
|---|---|
| 当前核心 | derivative-Greville 刚度近似 \(P_K\)；原始标量质量近似 \(P_M\)；二者的谱性质与实际求解成本 |
| 支撑能力 | 一维最大连续周期 B-spline、周期 \(M,T,M_g,T^TM_gT\) 及二维周期标量质量 EPS 批次；PETSc/SLEPc、显式稀疏组装、AMG/Jacobi/CG、FD、性能和内存统计 |
| 基线对照 | Greville/Demko Q1 LOR、高阶 \(K\)-GAMG/Jacobi、高阶 \(K\)-FD |
| 待定 | truncated-Cholesky tensor、matrix-free、sum factorization、一般几何、可扩展 3D FD |
| 废案 | 以原始空间 \(T_p^TK_gT_p\) 代替当前刚度构造；row-sum lumping |

FD 只是应用 \(P_K^{-1}\) 或高阶 \(K^{-1}\) 的支撑性后端。二维实现采用分布式双
slab；三维实现会复制变换向量，只用于中等规模诊断，不能视为可扩展 3D 方案。
truncated-Cholesky 的源码、测试和历史脚本保留作为研究记录，但不再占据主线位置。

## 核心代码

| 路径 | 职责 |
|---|---|
| `include/Assembly/DerivativeGrevilleStiffness.hpp`、`src/Assembly/DerivativeGrevilleStiffness.cpp` | \(D,R,T,M_g,P_K,K\) 的 1D/2D 构造 |
| `include/Assembly/GrevilleMassPreconditioner.hpp`、`src/Assembly/GrevilleMassPreconditioner.cpp` | 原始标量 \(M,T,M_g,P_M\) 的一维因子与张量组合 |
| `include/Element/PeriodicBSplineBasis1D.hpp`、`src/Element/PeriodicBSplineBasis1D.cpp` | 周期 knot 延拓、模 \(E\) 基函数折叠、周期值/导数和 Greville 点 |
| `include/Assembly/PeriodicGrevilleMassPreconditioner.hpp`、`src/Assembly/PeriodicGrevilleMassPreconditioner.cpp` | 在物理 spans 上直接积分一维周期 \(M\)，并构造 \(T,M_g,T^TM_gT\) 因子 |
| `src/Assembly/GlobalAssembly.cpp` | 高阶 \(K/M/F\)、Dirichlet 消元和 PETSc 稀疏组装 |
| `src/Solver/GeneralizedConditionNumber.cpp` | SPD 标准/广义特征值条件数；周期标准最小值支持零位移 shift-and-invert，不显式构造逆 |
| `src/Solver/AssembledLaplaceExperiment.cpp` | 新刚度预条件器与现有 benchmark 的集成 |
| `src/Solver/LinearSolver.cpp` | 左/右 Krylov 和各种 PC 应用方式 |
| `examples/derivative_greville_validation.cpp` | 导数、尺寸、索引、能量、边界和 SPD 回归 |
| `examples/derivative_mass_condition_2d.cpp` | 混合导数质量阵与 \(T^TM_gT\) 的二维谱实验 |
| `examples/greville_mass_condition_driver.cpp` | 标量 \(M,P_M,M/P_M\) 的二维谱实验 |
| `examples/periodic_mass_assembly_benchmark.cpp` | 直接周期质量在 1D/2D/3D 显式张量矩阵上的串行组装计时 |
| `examples/periodic_mass_condition_1d.cpp` | 用一维显式周期 \(M,P_M\) 和 SLEPc EPS 计算广义 \(M/P_M\) 条件数 |
| `examples/periodic_mass_condition_2d.cpp` | 用完整二维 SLEPc EPS 计算周期 \(M,P_M,M/P_M\) 条件数 |

更完整的逐文件映射见各目录 README 和
[DEVELOPMENT_GUIDE.md](DEVELOPMENT_GUIDE.md#3-核心源码映射)。

## 工程能力与边界

- 2D/3D 单 patch、普通非有理 open-knot B-spline；
- 一维最大连续周期 B-spline（简单 knot、\(E>p\)）及可供后续张量积使用的稀疏
  周期质量因子；
- 一维显式周期标量质量的广义 SLEPc EPS 高次数批次，以及二维周期标量质量的
  分布式张量 MatShell 与标准/广义 SLEPc EPS 谱批次；
- 各方向独立 knot vector 和单元数，direction 0/x-fast 编号；
- p/h/k refinement、全边界 Dirichlet、非零仿射 lift；
- MPI slab 高阶/LOR 组装、PETSc KSP、SLEPc EPS/SVD 和 L2 误差；
- 谱、求解、误差、内存和阶段时间可独立记录；
- 大规模脚本默认顺序执行并支持断点续跑。

当前不支持 NURBS、高维周期 PDE/边界拓扑、多 patch、一般曲边度量下的新 \(T\)
构造，或完整的 matrix-free/sum-factorization 实现。周期基础尚未接入现有
2D/3D Patch、Dirichlet 或端到端 PDE 求解；目前二维周期支持仅限张量标量质量谱。

## 从全新 clone 构建

复现谱实验需要 CMake 3.18+、C++17 编译器、MPI，以及使用同一 MPI ABI 构建的
PETSc 和 SLEPc。批处理脚本还使用 Bash、`mpirun`/`mpiexec` 和 `flock`。先下载：

```bash
git clone https://github.com/Goldeninscriptions/LOR-MF-SF-customized.git
cd LOR-MF-SF-customized
```

仓库不会为新机器硬编码 PETSc/SLEPc 路径。复制并修改示例配置，或者使用仓库外的
机器配置：

```bash
cp conf/system_lib_loading.linux.example.cmake \
   conf/system_lib_loading.cmake
# 编辑其中的 LOR_PETSC_DIR、LOR_PETSC_ARCH、LOR_SLEPC_DIR，
# 以及与 PETSc ABI 一致的 LOR_MPI_C_COMPILER/LOR_MPI_CXX_COMPILER。
```

然后从仓库根目录构建。若配置文件放在仓库外，将第一条命令改为
`cmake -S . -B build -DSYSTEM_LIB_LOADING_FILE=/absolute/path/to/system_lib_loading.cmake`。
更完整的机器配置说明见 [conf/README.md](conf/README.md)。

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

至少应生成 `build/assembled_driver`、`build/case_planner` 和
`build/greville_mass_condition_driver`。核心 derivative-Greville 验证可单独运行：

```bash
./build/derivative_greville_validation
```

FD 验证属于支撑后端测试，不代表当前研究优先级：

```bash
./build/fast_diagonalization_validation
mpirun -n 2 ./build/fast_diagonalization_mpi_validation \
  -p 3 -ex 8 -ey 12 -lx 2 -ly 1
```

## 单算例

端到端高阶 Laplace benchmark 通过公共脚本运行：

```bash
PRECONDITIONER_MATRIX_SOURCE=derivative_greville_mass \
COMPUTE_UNPRECONDITIONED_SOLUTION=false \
./work/run_case.sh 4 work/input/square_2d.txt \
  k_refine 3 16,16 greville right_fgmres_amg \
  work/results/example_dmg.log
```

`run_case.sh` 会校验 executable 是否过期、matrix source 与 solver mode 是否兼容，
并把实际 MPI ranks、容差、矩阵来源、残差和计时写入日志。常用矩阵来源是：

- `derivative_greville_mass`：当前刚度主线；
- `greville_mass_tensor`：原始标量质量的 EPS/张量实验；
- `lor_q1`：传统 LOR 基线；
- `high_order_stiffness_tensor`：高阶 \(K\)-FD 对照；
- `truncated_cholesky_tensor`：待定历史分支。

求解模式与所有环境变量以 `work/run_case.sh` 的校验逻辑和
[examples/README.md](examples/README.md) 为准，不在此重复维护容易失真的完整枚举。

## 复现当前两个核心二维谱实验

两组实验都使用物理矩形 \((0,2)\times(0,1)\)、每方向相同的 knot spans
\(n\times n\)、`k_refine` 最高连续性和全 Dirichlet 自由子系统。完整扫描为
\(p=3,4,5,6,7\) 与 \(n=4,8,\ldots,1024\)。每个目标在独立 MPI 进程中顺序
执行，前一案例退出并释放 PETSc 对象后才启动下一案例。

先固定 MPI×BLAS 为单线程，避免每个 rank 再启动一组 BLAS 线程：

```bash
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export BLIS_NUM_THREADS=1
export MKL_DYNAMIC=FALSE
```

### 实验一：高阶刚度 \(K\)、\(P_K\) 和 \(P_K^{-1}K\)

这里的 \(P_K\) 是当前 derivative-Greville 刚度预条件器。先用一个
\(p=3,n=8\) 小案例检查构建、MPI 和 SLEPc 配置：

```bash
TARGETS_LIST="k p pinv_k" \
DEGREES_LIST="3" SIZES_LIST="8" \
MAX_MPI_RANKS=1 RESUME=true CONTINUE_ON_ERROR=false \
./work/run_eps_derivative_greville_condition_batch_2d.sh
```

成功后运行完整 135 个目标：

```bash
TARGETS_LIST="k p pinv_k" \
MAX_MPI_RANKS=56 RESUME=true CONTINUE_ON_ERROR=true \
./work/run_eps_derivative_greville_condition_batch_2d.sh
```

该脚本的历史默认目标仍是 `p pinv_k`；因此复现完整对比时必须显式写出
`TARGETS_LIST="k p pinv_k"`。`target` 字段的含义为：

| target | 实际谱问题 | 报告的条件数 |
|---|---|---|
| `k` | 标准 SPD 问题 \(Kv=\lambda v\) | \(\kappa(K)\) |
| `p` | 标准 SPD 问题 \(P_Kv=\lambda v\) | \(\kappa(P_K)\) |
| `pinv_k` | 广义 SPD 问题 \(Kv=\lambda P_Kv\) | \(\kappa(P_K^{-1}K)\) |

输出位于：

```text
work/results/eps_derivative_greville_condition_batch_2d/summary.tsv
work/results/eps_derivative_greville_condition_batch_2d/failures.tsv
work/results/eps_derivative_greville_condition_batch_2d/p<P>/n<N>x<N>/*.log
work/logs/eps_derivative_greville_condition_batch_2d/
```

### 实验二：高阶标量质量 \(M\)、\(P_M\) 和 \(P_M^{-1}M\)

先预览一个小案例；此命令不启动 MPI：

```bash
P_LIST="3" N_LIST="8" BATCH_DRY_RUN=1 \
./work/run_original_mass_condition_batch_2d.sh
```

确认命令后运行该小案例：

```bash
P_LIST="3" N_LIST="8" BATCH_DRY_RUN=0 \
RESUME=1 CONTINUE_ON_ERROR=0 \
./work/run_original_mass_condition_batch_2d.sh
```

最后运行完整 135 个目标：

```bash
BATCH_DRY_RUN=0 RESUME=1 CONTINUE_ON_ERROR=1 \
./work/run_original_mass_condition_batch_2d.sh
```

质量实验中的三个 target 为：

| target | 实际谱问题 | 报告的条件数 |
|---|---|---|
| `m` | 标准 SPD 问题 \(Mv=\lambda v\) | \(\kappa(M)\) |
| `pm` | 标准 SPD 问题 \(P_Mv=\lambda v\) | \(\kappa(P_M)\) |
| `pminv_m` | 广义 SPD 问题 \(Mv=\lambda P_Mv\) | \(\kappa(P_M^{-1}M)\) |

输出位于：

```text
work/results/eps_original_mass_condition_batch_2d/summary.tsv
work/results/eps_original_mass_condition_batch_2d/p<P>/n<N>x<N>/*.log
work/logs/eps_original_mass_condition_batch_2d/
```

### 实验三：周期标量质量一维高次数 EPS 批次

固定均匀周期网格 `n=128`，扫描 `p=3,...,40`，只计算广义问题
\(Mv=\lambda P_Mv\)。先预览38个任务：

```bash
./work/run_periodic_mass_condition_uniform_p3_p40_n128_batch_1d.sh
```

确认后正式运行；重复同一命令会跳过已有成功结果：

```bash
BATCH_DRY_RUN=0 RESUME=1 CONTINUE_ON_ERROR=1 \
./work/run_periodic_mass_condition_uniform_p3_p40_n128_batch_1d.sh
```

该批次使用单 MPI rank，默认 `EPS_TYPE=lapack`、`EPS_TOL=1e-10`，关闭最小 Ritz
稳定性提前停止。结果写入
`work/results/periodic_mass_condition_uniform_p3_p40_n128_batch_1d/`，控制台日志写入
对应的 `work/logs/` 目录；`summary.tsv` 会把失败点保留为 `failure`，不会生成伪条件数。

本批38例现已全部完成。生成包含条件数图、谱精度、稀疏度、时间、复现说明和原始
数据的工作簿：

```bash
python3 work/create_periodic_mass_condition_uniform_p3_p40_n128_1d_excel.py
```

输出为
`work/results/periodic_mass_condition_uniform_p3_p40_n128_batch_1d/periodic_mass_condition_uniform_p3_p40_n128_1d.xlsx`。
工作簿原样保留 `p=39,40` 的异常记录，并另给出 `p=3..38` 趋势图；水平线3只是
数值参考，不在结果表中作为已证明上界。

### 实验四：周期标量质量二维 EPS 批次

周期问题不做端点 Dirichlet 消元，每方向有 `n` 个自由度。先预览小案例：

```bash
P_LIST="3" N_LIST="8" BATCH_DRY_RUN=1 \
./work/run_periodic_mass_condition_batch_2d.sh
```

运行小案例或完整默认扫描：

```bash
P_LIST="3" N_LIST="8" BATCH_DRY_RUN=0 \
RESUME=1 CONTINUE_ON_ERROR=0 \
./work/run_periodic_mass_condition_batch_2d.sh

BATCH_DRY_RUN=0 RESUME=1 CONTINUE_ON_ERROR=1 \
./work/run_periodic_mass_condition_batch_2d.sh
```

若要保留首批结果并用新 shift-and-invert 后端完整复跑全部 135 个组合，使用独立入口：

```bash
BATCH_DRY_RUN=0 RESUME=1 CONTINUE_ON_ERROR=1 \
./work/run_periodic_mass_condition_shift_invert_batch_2d.sh
```

该入口固定同一组 `p/n/target`，不会写入旧结果树；它把旧 summary 冻结为新目录中的
`baseline_summary.tsv`，新结果写到
`work/results/periodic_mass_condition_batch_2d_shift_invert/`。135 个组合中有 123 个
实际 EPS 任务且现已全部成功，另外 12 个 `n<=p` 组合明确记录为 `unsupported`。
格式化工作簿可复现生成：

```bash
python3 work/create_periodic_mass_condition_excel.py
```

输出为
`work/results/periodic_mass_condition_batch_2d_shift_invert/periodic_mass_condition_numbers_2d_shift_invert.xlsx`。

固定均匀周期网格 `128x128`、次数 `p=8..20` 且只计算
\(\kappa(P_M^{-1}M)\) 的独立批次为：

```bash
# 预览13个任务
./work/run_periodic_mass_condition_uniform_high_p_n128_batch_2d.sh

# 正式运行并允许断点续跑
BATCH_DRY_RUN=0 RESUME=1 CONTINUE_ON_ERROR=1 \
./work/run_periodic_mass_condition_uniform_high_p_n128_batch_2d.sh
```

结果写入
`work/results/periodic_mass_condition_uniform_high_p_n128_batch_2d/`，不会覆盖此前批次。
该批次13个案例现已全部成功。生成汇总工作簿：

```bash
python3 work/create_periodic_mass_condition_uniform_high_p_n128_excel.py
```

输出为
`work/results/periodic_mass_condition_uniform_high_p_n128_batch_2d/periodic_mass_condition_uniform_high_p_n128.xlsx`。

将早期批次的 `p=3..7`、该批次的 `p=8..20` 和延伸批次的 `p=21..24` 合并为同一
工作簿：

```bash
python3 work/create_periodic_mass_condition_uniform_p3_p24_n128_excel.py
```

输出为
`work/results/periodic_mass_condition_uniform_p3_p24_n128_combined/periodic_mass_condition_uniform_p3_p24_n128.xlsx`。
工作簿含 `p=3..24` 的谱极值、条件数、误差、迭代、时间、稀疏度和来源，并在
`条件数总览` 中绘制条件数随 `p` 变化的折线图；说明页记录当前高次数浮点正定性
瓶颈以及未纳入 `p>=25` 的原因，不覆盖原工作簿。

在同一均匀周期 `128x128` 网格上继续运行 `p=20,...,40`、只计算
\(\kappa(P_M^{-1}M)\) 的批次：

```bash
# 预览21个任务；p=20是与上一批的重叠校验点
./work/run_periodic_mass_condition_uniform_p20_p40_n128_batch_2d.sh

# 正式运行并允许断点续跑
BATCH_DRY_RUN=0 RESUME=1 CONTINUE_ON_ERROR=1 \
./work/run_periodic_mass_condition_uniform_p20_p40_n128_batch_2d.sh
```

结果写入
`work/results/periodic_mass_condition_uniform_p20_p40_n128_batch_2d/`，不会覆盖前一批。
本批21例已全部尝试：`p=20..26` 成功，`p=27..40` 因高次数下双精度数值正定性
丢失而失败；失败点没有有效的 \(\kappa(P_M^{-1}M)\) 结果。`p=25,26` 虽返回
`success`，独立循环符号核对已显示明显数值偏差，也不应直接作为可靠谱结果使用。

额外的确定性非均匀周期对照使用两方向不同的解析 knot pattern，但沿用完全相同的
`p=3..7`、`n=4..1024` 和三个谱 target。默认只预览：

```bash
./work/run_periodic_mass_condition_nonuniform_batch_2d.sh

BATCH_DRY_RUN=0 RESUME=1 CONTINUE_ON_ERROR=1 \
./work/run_periodic_mass_condition_nonuniform_batch_2d.sh
```

该入口不使用随机数：相同 `n` 的所有 `p` 共用同一物理断点，不同 `n` 从固定的
连续正弦映射采样。x/y 映射不同，周期外延拓分别复制当前周期末端和开头的 `p` 个
span。结果写入 `work/results/periodic_mass_condition_nonuniform_batch_2d/`，不会覆盖
均匀批次。该批次现已完成：135 个登记组合中 123 个成功，12 个 `n<=p` 组合按
设计记为 `unsupported`。可生成包含完整复现说明的工作簿：

```bash
python3 work/create_periodic_mass_condition_nonuniform_excel.py
```

输出为
`work/results/periodic_mass_condition_nonuniform_batch_2d/periodic_mass_condition_numbers_2d_nonuniform.xlsx`。
其中记录两方向解析 knot 公式、周期延拓、运行参数、输入文件指纹和全部原始数据；
结果页只陈列数值及相对比值，不写入 robustness 结论。

默认沿用上一标量质量实验的 `p=3..7`、`n=4,8,...,1024` 和
`m|pm|pminv_m` 三个 target。当前周期基础要求 `n>p`，不满足的组合在 summary
中记为 `unsupported`。三个条件数均由完整二维 SLEPc EPS 计算；广义问题只在
ST 内部以循环带状 Woodbury 精确应用 \(P_M^{-1}\)；两个标准问题的最小值使用
零位移 shift-and-invert，分别精确应用周期张量 \(M^{-1}\) 或 \(P_M^{-1}\)。最大值
仍使用普通 shift，且不以 Fourier 公式或一维极值乘积替代完整二维 EPS。输出位于：

```text
work/results/periodic_mass_condition_batch_2d/summary.tsv
work/results/periodic_mass_condition_batch_2d/p<P>/n<N>x<N>/*.log
work/logs/periodic_mass_condition_batch_2d/
```

这些完整批次在大 \(p,n\) 下仍然昂贵，不要并发启动多组实验。
中断后使用完全相同的命令即可断点续跑；只有日志存在、目标匹配且
`eigensolver_status = converged` 的案例才会复用。`MAX_MPI_RANKS` 约束刚度批次的
自动 rank 规划；两个质量批次使用脚本内固定的相同 \(n\) rank 映射。各 summary 都
保存实际 `mpi_ranks`、所用谱变换、极端特征值、条件数、EPS 迭代/误差和时间。

这里写作 \(P^{-1}K\) 或 \(P^{-1}M\) 只是广义谱的简称。代码求解
\(Kv=\lambda P_Kv\) 与 \(Mv=\lambda P_Mv\)，不会显式构造逆矩阵或普通
非对称乘积。其他混合导数质量块实验、结果解析器和可覆盖参数见
[work/README.md](work/README.md)。失败、未运行和不完整日志不得记为成功。

## 结果解释

- 单个 SPD 矩阵的条件数使用标准特征值问题；
- 预条件后条件数使用广义特征值问题，不形成 \(P^{-1}A\)；
- `outer_solve_time_seconds` 已包含 PC 应用，不能与 PC 累计时间再次相加；
- 比较求解效率时，应同时查看 \(P\) 构造、outer setup、outer solve、迭代、真实残差、
  L2 误差、MPI ranks 和线程配置；
- 低条件数不自动意味着低 wall time，尤其当预条件器更稠密或应用涉及通信时。

## 目录

| 路径 | 职责 |
|---|---|
| `DEVELOPMENT_GUIDE.md` | 当前优先级、核心数学、源码映射和实现不变量 |
| `conf/` | PETSc/SLEPc、编译器和机器配置 |
| `include/`、`src/` | IO、Mesh、Element、Assembly、Solver 接口和实现 |
| `examples/` | drivers、validation 和 CTest 定义 |
| `work/` | 输入、批处理、解析器、结果和历史实验资产 |

维护原则：代码功能、研究优先级或数学口径改变时，先更新开发指南，再同步根目录和受
影响模块 README；每个子目录只维护一个 `README.md` 作为说明入口，不另建平行的
guide/design Markdown；未实际运行的实验不得在文档中写成已有数值结论。
