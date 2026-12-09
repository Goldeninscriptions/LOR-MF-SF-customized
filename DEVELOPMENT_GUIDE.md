# LOR-MF-SF 当前开发指南

> 文档基线：2026-12-09。本文是当前研究优先级、数学定义和源码职责的总入口。
> 修改算法、命令行接口、实验口径或文件职责时，必须同步更新本文及受影响目录的
> `README.md`。历史脚本仍可保留，但不能据此推断当前研究优先级。

## 1. 当前研究主线

当前最关注的不是 truncated-Cholesky，也不是 Fast Diagonalization（FD），而是用
Greville 点上的低阶一致质量阵和配置矩阵 \(T\)，近似高阶 B-spline 质量结构。
研究对象分成两个必须严格区分的分支：

1. **刚度分支（核心）**：先用精确导数差分把高阶刚度写成导数空间质量阵，再以
   对应混合次数空间的 \(T^T M_gT\) 近似导数质量阵；
2. **标量质量分支（核心）**：直接以原始次数 \((p,p)\) 空间的
   \(T^T M_gT\) 近似高阶 B-spline 质量阵。

当前重点是理解这两类近似的谱性质、随 \(h/p\) 的变化、稀疏度、组装成本，以及它们
作为线性系统预条件器时的实际代价。AMG、Jacobi、内层 Krylov 和 FD 都是应用或对照
后端，不定义核心预条件器。

### 1.1 状态分类

| 状态 | 内容 | 说明 |
|---|---|---|
| 当前核心 | derivative-Greville 刚度近似 \(P_K\) | 显式 1D/2D 组装、谱分析和求解集成是主要代码路径 |
| 当前核心 | Greville 标量质量近似 \(P_M\) | 研究 \(M\)、\(P_M\) 及广义问题 \(Mv=\lambda P_Mv\) |
| 支撑能力 | EPS/SLEPc、PETSc KSP、AMG/Jacobi/CG | 用于测量和应用核心预条件器，不是新的数学构造 |
| 支撑能力 | FD 与高阶 \(K\)-FD | 性能与内存对照；二维为分布式实现，三维为中等规模诊断后端 |
| 基线对照 | Greville/Demko Q1 LOR、高阶 \(K\)-GAMG/Jacobi | 保留用于公平比较，不作为当前新算法 |
| 待定 | truncated-Cholesky tensor 路线 | 代码和历史实验保留，当前不投入主要开发资源，不删除 |
| 待定 | matrix-free、sum factorization、一般几何和可扩展 3D | 未来方向，尚不能写成已有能力 |
| 废案 | 用原始空间 \(T_p^TK_gT_p\) 代替当前刚度构造 | 混淆原始空间和导数空间，不是本项目当前 \(P_K\) |
| 废案 | row-sum lumping 替代一致 \(M_g\) | 当前定义明确使用 P1/Q1 consistent mass，不实现 lumping |

“待定”表示保留证据和实现、但当前不优先；“废案”表示不能再作为当前算法使用。
不得仅因某项是基线或待定就删除其代码、测试或结果。

## 2. 核心数学

### 2.1 一维刚度：精确导数分解与近似

令原始 B-spline 次数为 \(p\ge2\)，\(q=p-1\)。精确导数差分为

\[
(D_pc)_i=\frac{p}{t_{i+p+1}-t_{i+1}}(c_{i+1}-c_i).
\]

导数空间由原 knot vector 首尾各删除一个 knot 得到，次数为 \(q\)。在齐次全
Dirichlet 情形，只通过限制矩阵 \(R\) 删除原始系数空间的边界列；不能删除导数空间
的边界行或 Greville 顶点。精确约化刚度为

\[
K=R^TD_p^TM_{p-1}D_pR.
\]

在导数空间 Greville 点上构造
\(T_{p-1}[j,i]=N_i^{p-1}(g_j)\)，并在同一 Greville 网格装配 P1 consistent mass
\(M_g^{(p-1)}\)。当前近似为

\[
B=T_{p-1}D_pR,
\qquad
P_K=B^TM_g^{(p-1)}B.
\]

这里 \(M_{p-1}\approx T_{p-1}^TM_g^{(p-1)}T_{p-1}\) 是待研究的谱近似，不应写成
无条件精确等式。\(p=2\) 的一维验证可在浮点误差内得到 \(P_K=K\)，但二维不据此
强行断言精确相等。

### 2.2 二维刚度：两个混合次数导数空间

原始解空间为 \((p,p)\)，采用 x-fast 编号

\[
\operatorname{id}(i,j)=i+n_xj.
\]

两个精确导数映射分别为

\[
D_x:V^{(p,p)}\to V^{(p-1,p)},\qquad
D_y:V^{(p,p)}\to V^{(p,p-1)}.
\]

因此刚度内部的自然质量算子不是普通 \((p,p)\) 标量质量阵，也不是单个
\((p-1,p-1)\) 质量阵，而是向量导数空间上的分块结构

\[
\mathcal M_{\partial}=
\begin{bmatrix}
\frac{L_y}{L_x}M_x^{(p-1,p)}&0\\
0&\frac{L_x}{L_y}M_y^{(p,p-1)}
\end{bmatrix}.
\]

令 \(T_x,T_y\) 分别来自这两个混合次数空间自己的 Greville 网格，并分别装配 Q1
consistent mass \(M_{g,x},M_{g,y}\)。定义

\[
B_x=T_xD_xR,\qquad B_y=T_yD_yR,
\]

则当前二维刚度预条件器是

\[
P_K=\frac{L_y}{L_x}B_x^TM_{g,x}B_x
   +\frac{L_x}{L_y}B_y^TM_{g,y}B_y.
\]

物理矩形 \((0,2)\times(0,1)\) 对应权重 \(1/2\) 与 \(2\)。高阶 \(K\) 和 \(P_K\)
必须使用相同物理权重。边界限制仍只作用于原始 \((p,p)\) 系数空间。

### 2.3 二维标量质量：原始 \((p,p)\) 空间

对纯质量项或 \((M+K)u=b\) 中的高阶 B-spline 质量阵，映射不经过 \(D_x,D_y\)，
也不使用上节的混合次数分块空间。每个方向在原始次数 \(p\) 空间构造

\[
T_d[j,i]=N_i^p(g_j),\qquad M_{g,d}=\text{P1 consistent mass}.
\]

二维张量形式为

\[
T_{(p,p)}=T_y\otimes T_x,
\qquad
M_g^{(p,p)}=L_xL_y(M_{g,y}\otimes M_{g,x}),
\]

\[
P_M=T_{(p,p)}^TM_g^{(p,p)}T_{(p,p)}.
\]

全 Dirichlet 时比较同一自由标量子系统，即使用 \(R^TMR\) 与 \(R^TP_MR\)。这套
\(T\) 和 \(M_g\) 与刚度内部的 \(T_x,T_y,M_{g,x},M_{g,y}\) 在尺寸和空间含义上都
不同，文档、日志和图表不得混称为同一个“质量阵”。

### 2.4 条件数口径

- 单个 SPD 矩阵 \(A\) 的条件数由标准特征值问题求
  \(\kappa(A)=\lambda_{\max}(A)/\lambda_{\min}(A)\)；
- 预条件效果由广义 SPD 问题求，例如
  \(Kv=\lambda P_Kv\) 或 \(Mv=\lambda P_Mv\)；
- 不显式构造 \(P^{-1}K\)、\(P^{-1}M\) 或任何逆矩阵；
- EPS 极值、残差、收敛原因和采用的 Ritz 稳定性判据都必须保留，不能只保存条件数；
- “条件数较小”不等价于“求解时间较短”，PC setup/apply、通信和内层迭代必须单列。

## 3. 核心源码映射

### 3.1 数学构造

| 文件 | 当前职责 |
|---|---|
| `include/Assembly/DerivativeGrevilleStiffness.hpp` | 公开 \(D,R,T,M_g,B,P_K,K\) 的 1D/2D 结果结构、混合空间尺寸和 FD 一维因子 API |
| `src/Assembly/DerivativeGrevilleStiffness.cpp` | 实现导数 knot、严格 Greville 点、x-fast 导数映射、P1/Q1 一致质量和显式稀疏乘积 |
| `include/Assembly/GrevilleMassPreconditioner.hpp` | 公开原始次数标量质量的 \(M,T,M_g,T^TM_gT\) 一维因子及张量组合 |
| `src/Assembly/GrevilleMassPreconditioner.cpp` | 实现原始空间 Greville 标量质量近似；不含 row-sum lumping |
| `src/Assembly/GlobalAssembly.cpp` | 独立装配高阶 \(K/M/F\)，处理自由度、非齐次 Dirichlet 右端和 PETSc 稀疏存储 |
| `src/Element/BSplineBasis1D.cpp` | B-spline 值与导数，是 \(T\)、高阶积分和导数验证的共同基础 |

### 3.2 谱分析、求解与集成

| 文件 | 当前职责 |
|---|---|
| `include/Solver/GeneralizedConditionNumber.hpp`、`src/Solver/GeneralizedConditionNumber.cpp` | SLEPc `EPS_GHEP` 极值、误差、计时及最小 Ritz 长窗口稳定性判据 |
| `src/Solver/AssembledLaplaceExperiment.cpp` | 将 `derivative_greville_mass` 接入现有高阶 Laplace benchmark，并保持原边界 lift/误差路径 |
| `src/Solver/LinearSolver.cpp` | 左/右 Krylov、一次 AMG/Jacobi、内层 CG 等应用方式；这些是后端而非 \(P_K\) 定义 |
| `src/IO/ExperimentIO.cpp` | 校验 matrix source、solver mode、维度限制并写出统一实验字段 |
| `include/Solver/DistributedGrevilleMassPC.hpp`、对应 `.cpp` | 原始标量质量 \(P_M\) 的二维分布式张量应用和 MatShell/EPS 支撑 |
| `include/Solver/FastDiagonalizationPC.hpp`、对应 `.cpp` | 支撑性 FD 后端；二维分布式，三维复制式诊断实现；不是当前研究主线 |

### 3.3 驱动、验证和批处理

| 文件 | 当前职责 |
|---|---|
| `examples/derivative_greville_stiffness_1d.cpp` | 一维 \(K/P_K\) 显式组装、GHEP 与真残差实验 |
| `examples/derivative_greville_stiffness_2d.cpp` | 二维混合次数、非方网格和物理矩形实验 |
| `examples/derivative_greville_validation.cpp` | 导数表达、尺寸、stride、能量、边界、SPD 与 \(p=2\) 一维回归 |
| `examples/derivative_mass_condition_2d.cpp` | 比较二维精确混合导数质量与 Greville 近似质量的标准条件数 |
| `examples/greville_mass_condition_driver.cpp` | 比较原始二维标量 \(M\)、\(P_M\) 和 \(Mv=\lambda P_Mv\) |
| `examples/assembled_driver.cpp` | 端到端 Laplace 求解、误差和性能入口 |
| `work/run_eps_derivative_greville_condition_batch_2d.sh` | \(P_K\) 与 \(K/P_K\) 的二维谱批次；显式选择 `TARGETS_LIST="k p pinv_k"` 时同时计算 \(K\) |
| `work/run_derivative_mass_condition_batch_2d.sh` | 精确混合导数质量与其 \(T^TM_gT\) 近似的二维谱批次 |
| `work/run_original_mass_condition_batch_2d.sh` | 原始标量 \(M,P_M,M/P_M\) 的二维谱批次 |

`work/` 中其他求解、FD、truncated-Cholesky 和历史批处理是实验资产；其存在不改变
本节所列研究优先级。

## 4. 实现不变量

1. `p` 始终表示 polynomial degree，导数空间次数是 `q=p-1`。
2. 统一 direction-0/x-fast 编号；跨模块必须通过 helper 或断言核对尺寸和 stride。
3. 高阶 \(K\) 和 \(M\) 必须由独立 B-spline 积分装配，不能为得到期望条件数而修改。
4. Greville 低阶质量必须是 consistent mass；不得静默改成 lumped mass。
5. 只消去原始高阶解空间的 Dirichlet 自由度；不对导数空间再施加原边界条件。
6. 谱问题不显式形成逆；线性求解必须报告原系统真实相对残差和 L2 误差。
7. 大批次顺序执行并支持断点续跑；失败或未运行不得标为成功。
8. 任何性能结论都要同时说明 MPI ranks、线程数、容差、矩阵来源和计时边界。
9. 每个子目录只以自己的 `README.md` 作为目录级说明入口，不再新增平行的
   `*GUIDE.md`、`*_DESIGN.md` 或 `*_BATCH*.md`；功能源码旁的 README 必须明确写出
   核心算法、相关源文件和数学原理/适用边界。

## 5. 现有工程基线

仓库仍提供二维/三维单 patch、普通非有理 open-knot B-spline、p/h/k refinement、
全 Dirichlet 消元、MPI slab 组装、PETSc/SLEPc 和制造解误差分析。当前不支持 NURBS、
周期边界、多 patch、一般曲边度量下的新 \(T\) 预条件器、完整 matrix-free/SF，或
可扩展分布式 3D FD。

构建入口：

```bash
cmake -S examples -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

开发时优先运行与改动直接相关的小测试；大规模谱或求解批次只在用户明确要求时运行。

## 6. 当前下一步

当前优先事项按顺序为：

1. 继续验证 \(M_{\partial}\) 与 \(T^TM_gT\)、\(K\) 与 \(P_K\) 的谱关系；
2. 继续验证原始标量 \(M\) 与 \(P_M\) 的谱关系，并严格与导数质量结构分开；
3. 为 \((\alpha M+\beta K)u=b\) 研究组合预条件器
   \(\alpha P_M+\beta P_K\)，但在完成集成和验证前只标记为“待实现”；
4. 比较显式稀疏应用的组装、内存、PCApply 和端到端时间；
5. FD、AMG/Jacobi 调参和 truncated-Cholesky 仅在服务上述问题或作为公平对照时推进。

若优先级改变，应先更新第 1 节状态表，再更新源码映射、模块 README 和实验说明。
