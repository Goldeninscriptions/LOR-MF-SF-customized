# LOR-MF-SF 当前开发指南

> 文档基线：2026-12-14。本文是当前研究优先级、数学定义和源码职责的总入口。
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
| 支撑能力 | 周期 B-spline 标量质量谱实验 | 已有一维周期基函数与 \(M,T,M_g,T^TM_gT\) 因子、一维显式矩阵 EPS 批次，以及二维分布式 MatShell/SLEPc EPS 条件数批次；尚未接入高维周期 PDE |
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

### 2.5 一维周期标量质量基础

在物理区间 \([a,b]\) 上取 \(E\) 个简单 knot spans、次数 \(p\)，当前周期实现要求
最大连续性且 \(E>p\)。均匀情形令 \(h=(b-a)/E\)，扩展 knot vector 为

\[
U_r=a+(r-p)h,\qquad r=0,\ldots,E+2p.
\]

因此三次情形在 \([0,1]\) 两侧各延拓三个网格步长，而不是重复端点；非均匀情形则
把末尾 \(p\) 个 knot 间距复制到左侧、开头 \(p\) 个间距复制到右侧。扩展向量上有
\(E+p\) 个普通 B-spline；通过 \(i\mapsto i\bmod E\) 折叠为 \(E\) 个周期自由度，

\[
\Phi_j(x)=\sum_{i\bmod E=j}\widetilde N_i^p(x).
\]

精确周期质量阵的生产路径在每个物理 knot span 上直接积分周期基函数，

\[
M_{jk}=\int_a^b\Phi_j(x)\Phi_k(x)\,dx.
\]

数学上也可先组装扩展空间质量阵再按周期自由度合并；项目不实现或公开该路径。
每个周期系数选取一个 lifted Greville 点
\(g_i=p^{-1}\sum_{r=1}^pU_{i+r}\)，评价时再映射到 \([a,b)\)。配置矩阵为
\(T_{ji}=\Phi_i(g_j)\)；\(M_g\) 是连接最后一个与第一个 Greville 顶点的周期 P1
consistent mass，当前周期标量近似仍为

\[
P_M^{\mathrm{per}}=T^TM_gT.
\]

均匀网格上的 \(M,M_g,P_M^{\mathrm{per}}\) 应为循环矩阵。二维标量质量谱实验采用

\[
M^{2D}=M_y\otimes M_x,\qquad
P_M^{2D}=P_{M,y}^{\mathrm{per}}\otimes P_{M,x}^{\mathrm{per}},
\]

以分布式 MatShell 应用两个张量算子，并由完整二维 SLEPc EPS 分别求
\(\kappa(M^{2D})\)、\(\kappa(P_M^{2D})\) 和广义问题
\(M^{2D}v=\lambda P_M^{2D}v\)。两个标准问题的最小特征值使用零位移
shift-and-invert，并分别通过周期一维因子的循环带状 Woodbury 精确应用
\((M^{2D})^{-1}\) 或 \((P_M^{2D})^{-1}\)；最大特征值仍用普通 shift 变换。
广义问题在 EPS/ST 内层精确应用 \((P_M^{2D})^{-1}\)。这些逆只作为谱变换的
求解器动作，不显式形成逆矩阵，也不以一维极值乘积或 Fourier 公式代替完整二维
EPS。该能力仅覆盖张量标量质量谱；高维周期刚度、一般周期 PDE 边界拓扑和端到端
PDE 求解仍属待实现。

一维谱入口则直接把上述 \(E\times E\) 的 \(M\) 和 \(P_M^{\mathrm{per}}\) 转为
PETSc 顺序 AIJ 矩阵，并由 SLEPc EPS 求解完整广义 Hermitian-definite 问题
\(Mv=\lambda P_M^{\mathrm{per}}v\)。固定 \(E=128\) 的高次数批次默认使用 EPS 的
LAPACK 后端、单 MPI rank 和严格残差判据，不启用 Ritz 稳定性提前停止；它既不从
二维条件数开方，也不用 Fourier 符号替代 EPS。由于度量矩阵自身仍可能在极高次数
下丢失双精度正定性，批次必须保留失败状态并禁止把失败点写成有效条件数。

非均匀二维对照使用确定性且与次数 \(p\) 无关的归一化映射。在
\(s_i=i/E\) 上定义

\[
F_x(s)=s+\frac{0.35}{2\pi}\sin(2\pi s),
\qquad
F_y(s)=s+\frac{0.25}{4\pi}
\left[\sin(4\pi s+\pi/3)-\sin(\pi/3)\right],
\]

并取 \(x_i=L_xF_x(s_i)\)、\(y_i=L_yF_y(s_i)\)。两方向使用不同的非均匀
周期 knot pattern；映射导数分别不小于 \(0.65\) 和 \(0.75\)，因此严格单调且网格比
随 \(E\) 有界。相同 \(E\) 的所有 \(p\) 共用同一组 knots，不同 \(E\) 是同一连续
分布的嵌套采样口径。物理区间外仍严格复制本周期末端/开头各 \(p\) 个 span，而不是
随机扰动或重复端点。此时一维因子一般不再是 circulant，但仍是带首尾耦合的循环
带状矩阵；现有 Woodbury 后端从实际稀疏系数提取普通带状部分和边界修正，不假设
平移不变，因此继续用于精确的谱变换逆动作。

## 3. 核心源码映射

### 3.1 数学构造

| 文件 | 当前职责 |
|---|---|
| `include/Assembly/DerivativeGrevilleStiffness.hpp` | 公开 \(D,R,T,M_g,B,P_K,K\) 的 1D/2D 结果结构、混合空间尺寸和 FD 一维因子 API |
| `src/Assembly/DerivativeGrevilleStiffness.cpp` | 实现导数 knot、严格 Greville 点、x-fast 导数映射、P1/Q1 一致质量和显式稀疏乘积 |
| `include/Assembly/GrevilleMassPreconditioner.hpp` | 公开原始次数标量质量的 \(M,T,M_g,T^TM_gT\) 一维因子及张量组合 |
| `src/Assembly/GrevilleMassPreconditioner.cpp` | 实现原始空间 Greville 标量质量近似；不含 row-sum lumping |
| `include/Element/PeriodicBSplineBasis1D.hpp`、`src/Element/PeriodicBSplineBasis1D.cpp` | 生成/验证周期延拓 knot，复用普通 Cox--de Boor 评价并按模 \(E\) 折叠，提供周期值、导数和 Greville 点 |
| `include/Assembly/PeriodicGrevilleMassPreconditioner.hpp`、`src/Assembly/PeriodicGrevilleMassPreconditioner.cpp` | 在物理 spans 上直接积分一维周期精确 \(M\)，并组装循环 \(M_g\)、\(T\) 和 \(T^TM_gT\)；作为高维张量积的支撑因子 |
| `src/Assembly/GlobalAssembly.cpp` | 独立装配高阶 \(K/M/F\)，处理自由度、非齐次 Dirichlet 右端和 PETSc 稀疏存储 |
| `src/Element/BSplineBasis1D.cpp` | B-spline 值与导数，是 \(T\)、高阶积分和导数验证的共同基础 |

### 3.2 谱分析、求解与集成

| 文件 | 当前职责 |
|---|---|
| `include/Solver/GeneralizedConditionNumber.hpp`、`src/Solver/GeneralizedConditionNumber.cpp` | SLEPc `EPS_HEP/EPS_GHEP` 极值、误差、计时及最小 Ritz 长窗口稳定性判据；标准最小值可由回调配置零位移 shift-and-invert |
| `src/Solver/AssembledLaplaceExperiment.cpp` | 将 `derivative_greville_mass` 接入现有高阶 Laplace benchmark，并保持原边界 lift/误差路径 |
| `src/Solver/LinearSolver.cpp` | 左/右 Krylov、一次 AMG/Jacobi、内层 CG 等应用方式；这些是后端而非 \(P_K\) 定义 |
| `src/IO/ExperimentIO.cpp` | 校验 matrix source、solver mode、维度限制并写出统一实验字段 |
| `include/Solver/DistributedGrevilleMassPC.hpp`、对应 `.cpp` | open 与 periodic 标量质量的二维分布式张量 MatShell；周期 EPS 可选择循环带状 Woodbury 精确应用 \(M^{-1}\) 或 \(P_M^{-1}\) |
| `include/Solver/FastDiagonalizationPC.hpp`、对应 `.cpp` | 支撑性 FD 后端；二维分布式，三维复制式诊断实现；不是当前研究主线 |

### 3.3 驱动、验证和批处理

| 文件 | 当前职责 |
|---|---|
| `examples/derivative_greville_stiffness_1d.cpp` | 一维 \(K/P_K\) 显式组装、GHEP 与真残差实验 |
| `examples/derivative_greville_stiffness_2d.cpp` | 二维混合次数、非方网格和物理矩形实验 |
| `examples/derivative_greville_validation.cpp` | 导数表达、尺寸、stride、能量、边界、SPD 与 \(p=2\) 一维回归 |
| `examples/derivative_mass_condition_2d.cpp` | 比较二维精确混合导数质量与 Greville 近似质量的标准条件数 |
| `examples/greville_mass_condition_driver.cpp` | 比较原始二维标量 \(M\)、\(P_M\) 和 \(Mv=\lambda P_Mv\) |
| `examples/periodic_bspline_1d_test.cpp` | 验证周期 knot、跨周期值/导数、单位分解、直接组装质量阵的循环/SPD 性及二维 Kronecker 可组合性 |
| `examples/periodic_mass_assembly_benchmark.cpp` | 串行 Release 计时直接周期积分的 1D 因子组装，以及由这些因子显式 Kronecker 展开的 2D/3D 周期质量阵组装 |
| `examples/periodic_mass_condition_1d.cpp` | 把一维周期 \(M\) 与 \(P_M\) 组装为顺序 AIJ 矩阵，用 SLEPc EPS 直接求广义谱极值与条件数；默认支持完整 LAPACK EPS 后端 |
| `examples/periodic_mass_condition_2d.cpp` | 用完整二维 SLEPc EPS 计算周期 \(M\)、\(P_M\) 与广义 \(M/P_M\) 的谱极值和条件数 |
| `examples/assembled_driver.cpp` | 端到端 Laplace 求解、误差和性能入口 |
| `work/run_eps_derivative_greville_condition_batch_2d.sh` | \(P_K\) 与 \(K/P_K\) 的二维谱批次；显式选择 `TARGETS_LIST="k p pinv_k"` 时同时计算 \(K\) |
| `work/run_derivative_mass_condition_batch_2d.sh` | 精确混合导数质量与其 \(T^TM_gT\) 近似的二维谱批次 |
| `work/run_original_mass_condition_batch_2d.sh` | 原始标量 \(M,P_M,M/P_M\) 的二维谱批次 |
| `work/run_periodic_mass_condition_2d.sh`、`run_periodic_mass_condition_batch_2d.sh` | 周期标量质量的单例与通用顺序二维 EPS 批次；默认复用 \(p=3..7,n=4..1024\) 网格并记录当前不支持的 \(n\le p\) 组合 |
| `work/run_periodic_mass_condition_1d.sh`、`run_periodic_mass_condition_uniform_p3_p40_n128_batch_1d.sh` | 一维均匀周期广义谱单例及固定 \(n=128,p=3,\ldots,40\) 批次；默认用 EPS/LAPACK、单 rank、严格残差并支持断点续跑 |
| `work/run_periodic_mass_condition_shift_invert_batch_2d.sh` | 固定复跑完整 135 组合的 shift-and-invert 对照入口；写入独立结果/日志目录并快照旧 summary，不修改首批结果 |
| `work/run_periodic_mass_condition_nonuniform_batch_2d.sh` | 以固定的两套不同非均匀周期 knot pattern 复用同一 135 组合；独立输出、可断点续跑，默认只生成计划 |
| `work/run_periodic_mass_condition_uniform_high_p_n128_batch_2d.sh` | 固定均匀周期网格 \(128^2\)，顺序计算 \(p=8,\ldots,20\) 的13个广义谱 \(Mv=\lambda P_Mv\)；独立输出、可断点续跑，默认只生成计划 |
| `work/run_periodic_mass_condition_uniform_p20_p40_n128_batch_2d.sh` | 在同一均匀周期网格 \(128^2\) 上顺序计算 \(p=20,\ldots,40\) 的21个广义谱；只运行 `pminv_m`，以 \(p=20\) 与前批重叠校验，独立输出且默认只生成计划 |
| `work/create_periodic_mass_condition_excel.py` | 校验新周期批次 135 行状态并生成格式化 Excel，汇总条件数、谱精度、时间、稀疏度、\(h\)-不变性及新旧共同有效结果差异 |
| `work/create_periodic_mass_condition_nonuniform_excel.py` | 校验非均匀周期批次的135行状态、profile和网格统计，生成含条件数、谱精度、时间、稀疏度、原始数据、解析knot规则、周期延拓、运行参数及文件指纹的工作簿；不写主观结论 |
| `work/create_periodic_mass_condition_uniform_high_p_n128_excel.py` | 校验高次数均匀周期批次的13个广义谱结果，生成条件数、谱精度、迭代、稀疏度、时间、复现信息和全部原始字段工作簿；不写主观结论 |
| `work/create_periodic_mass_condition_uniform_p3_p24_n128_excel.py` | 合并均匀周期 `n=128` 的三段批次结果为 `p=3,...,24` 工作簿；逐行记录来源、校验 `p=20` 重叠值，嵌入条件数随次数变化图，并记录 `p>=25` 的当前数值瓶颈 |
| `work/create_periodic_mass_condition_uniform_p3_p40_n128_1d_excel.py` | 校验一维均匀周期 `n=128,p=3,...,40` 的38个 EPS 结果，生成条件数及参考线图、谱精度、稀疏度、时间、异常说明、复现指纹和全部原始字段工作簿 |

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
10. 周期方向不重复端点自由度：在扩展 knot 上评价后必须按模 \(E\) 折叠；周期
    精确 \(M\) 直接积分折叠后的周期基函数，\(M_g\) 必须包含末 Greville 点到首点
    加一个周期后的闭合单元。

## 5. 现有工程基线

仓库仍提供二维/三维单 patch、普通非有理 open-knot B-spline、p/h/k refinement、
全 Dirichlet 消元、MPI slab 组装、PETSc/SLEPc 和制造解误差分析；此外已有一维
最大连续周期 B-spline、其标量质量因子和二维张量标量质量谱实验。当前不支持 NURBS、高维周期 PDE/边界拓扑、
多 patch、一般曲边度量下的新 \(T\) 预条件器、完整 matrix-free/SF，或可扩展分布式
3D FD。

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
3. 基于已完成的二维均匀/确定性非均匀周期 \(M\)、\(P_M^{\mathrm{per}}\) 与广义
   EPS 批次，决定周期刚度和 PDE 求解器的集成顺序；
4. 为 \((\alpha M+\beta K)u=b\) 研究组合预条件器
   \(\alpha P_M+\beta P_K\)，但在完成集成和验证前只标记为“待实现”；
5. 比较显式稀疏应用的组装、内存、PCApply 和端到端时间；
6. FD、AMG/Jacobi 调参和 truncated-Cholesky 仅在服务上述问题或作为公平对照时推进。

若优先级改变，应先更新第 1 节状态表，再更新源码映射、模块 README 和实验说明。

## 7. 近期开发日志

- **2026-12-14**：加入一维最大连续周期 B-spline 基础。实现均匀及简单非均匀周期 knot 延拓、
  扩展基函数按模 \(E\) 折叠、周期值/一阶导数/Greville 点，以及一维周期
  \(M,T,M_g,T^TM_gT\)。精确 \(M\) 在物理 spans 上直接积分。新增
  \(p=1,\ldots,5\) 回归，验证周期平移、单位分解、导数和、循环性、正定性、
  \(p=1\) 精确退化和 Kronecker 张量兼容性。高维周期 PDE 与谱上界实验尚未实现。
- **2026-12-14 性能补充**：新增 `periodic_mass_assembly_benchmark`，只计矩阵组装：
  knot 预先生成，计时内构造每个方向的一维因子并显式形成 2D/3D Kronecker 矩阵，
  不含求解、矩阵应用和对象析构。该入口只保留直接周期质量组装，不保留其他质量
  组装实现。Xeon Platinum 8180、Release、单进程、单线程的 \((p,E)=(3,8)\)
  代表性结果约为 1D `0.04 ms`、2D `0.10 ms`、3D `2.5 ms`；结果只说明当前
  串行小规模实现，不能外推为并行或大规模性能结论。
- **2026-12-14 二维周期谱补充**：新增 `periodic_mass_condition_2d` 及单例/批处理
  脚本。二维 \(M\) 与 \(P_M\) 以分布式张量 MatShell 应用，三类条件数均由完整
  二维 SLEPc EPS 计算；广义 EPS 仅在 shift/invert 内部使用循环带状 Woodbury
  精确应用周期 \(P_M^{-1}\)。默认扫描沿用上一标量质量实验的
  \(p=3,\ldots,7\)、\(n=4,8,\ldots,1024\)，当前基础要求 \(n>p\)，其余组合在
  summary 中明确记为 `unsupported`；首批运行及后续收敛修复见下一条。
- **2026-12-14 二维周期谱收敛修复**：首批大规模结果中 9 个标准问题的最小值
  搜索达到 `EPS_MAX_IT`，114 个案例成功、12 个 \(n\le p\) 组合按设计不支持，
  且全部广义问题均完成。标准 \(M\) 与 \(P_M\) 的最小
  特征值改用零位移 shift-and-invert，分别使用周期张量 \(M^{-1}\) 与
  \(P_M^{-1}\) 的循环带状 Woodbury 精确动作；最大值和广义问题口径不变。
  Ritz 长窗口稳定性提前停止仍保留，因为实验目标是谱极值及条件数，同时日志继续
  独立记录特征值稳定跨度和特征对相对残差。原失败点 \((p,n,target)=(7,128,P_M)\)
  与 \((7,256,M)\) 的定点复测均在最小值 2 次 EPS 迭代内完成；后者所得条件数与
  \(n=64\) 新后端结果的相对差约 \(1.4\times10^{-13}\)。完整失败集留给批次断点续跑。
- **2026-12-14 周期谱新旧后端对照批次**：新增独立全量复跑入口，固定
  \(p=3,\ldots,7\)、\(n=4,8,\ldots,1024\) 和 `m|pm|pminv_m`，共登记 135 个
  组合，其中 12 个 \(n\le p\) 组合仍记为 `unsupported`。新批次写入
  `periodic_mass_condition_batch_2d_shift_invert`，启动时把旧 `summary.tsv` 快照为
  `baseline_summary.tsv`，并拒绝把新输出指向旧结果或日志树；旧快照对应历史
  `legacy_shift_smallest_real`，新 summary 则以 `eps_min_transform` 记录
  `zero_shift_invert_exact_tensor`。全量复跑现已完成：123 个支持组合全部成功，
  12 个 \(n\le p\) 组合按设计为 `unsupported`。
- **2026-12-14 周期谱工作簿**：新增可复现的 Excel 生成入口，读取 shift-and-invert
  批次 `summary.tsv` 和冻结的旧 `baseline_summary.tsv`，要求恰有 123 个成功与
  12 个 `unsupported`。工作簿保留全部原始字段，并分别展示条件数、谱极值/误差、
  EPS 时间、等价稀疏度、固定 \(p\) 的跨 \(n\) 相对跨度及114个新旧共同有效案例；
  不把旧批9个失败案例伪装成可比较数值。
- **2026-12-15 非均匀周期谱批次与工作簿**：`periodic_mass_condition_2d` 新增
  `-knot_profile nonuniform_xy_sine`，在两个方向使用上述不同、确定性、与 \(p\) 无关
  的单调映射，并继续按周期复制边界 spans。新增独立 135 组合批次入口；结果日志和
  summary 记录 profile、四个方向 span 极值及两个网格比。全批次现已完成：123 个
  支持组合成功，12 个 \(n\le p\) 组合为 `unsupported`，没有失败。新增独立工作簿
  生成器，固化解析knot公式、周期延拓、构建/运行/EPS参数、SHA-256指纹和全部原始
  字段；数据页只展示数值、状态及相对比值，不加入 p/h-robustness 主观结论。
- **2026-12-15 均匀周期高次数批次与工作簿**：新增固定 \(n_x=n_y=128\)、
  \(p=8,\ldots,20\) 的独立批次入口，只计算广义问题
  \(Mv=\lambda P_Mv\) 及 \(\kappa(P_M^{-1}M)\)。共13个支持组合，沿用完整二维
  SLEPc EPS、周期张量 \(P_M^{-1}\) 精确动作、残差与Ritz稳定性记录；默认dry-run，
  正式结果与先前均匀批次分目录保存。通用周期批处理的dry-run同步改为遵循显式
  `MPI_RANKS`，使预览命令与正式运行使用相同的rank数。全批次现已完成，13个案例
  均为 `success` 且最小特征值均由 `residual` 判据收敛。新增独立工作簿生成器，
  汇总谱极值、条件数、迭代、误差、稀疏度和时间，并保留复现设置、文件指纹及全部
  原始字段。
- **2026-12-15 均匀周期次数延伸批次与高次数数值诊断**：新增固定 \(n_x=n_y=128\)、
  \(p=20,\ldots,40\) 的独立批次入口，继续只计算广义问题
  \(Mv=\lambda P_Mv\)。共21个支持组合；\(p=20\) 有意与已完成的
  \(p=8,\ldots,20\) 批次重叠，用于跨批结果核对。批次沿用相同二维EPS、默认
  2个MPI ranks、单线程BLAS、容差和稳定性记录，结果写入新的独立目录。正式运行中
  \(p=20,\ldots,26\) 的7例成功，\(p=27,\ldots,40\) 的14例失败：前12个失败点的
  最小广义Ritz值被算成非正数，\(p=39,40\) 则在SLEPc的 \(P\)-内积正交化阶段直接
  报告度量数值不定。一维因子诊断显示 \(p=27\) 时
  \(\kappa(P^{1D})\approx7.21\times10^{10}\)，二维张量度量的条件数约为其平方，
  已远超双精度稳定表示范围；因此当前证据指向高次数下的浮点正定性丢失，而非
  knot周期延拓或批处理状态错误。均匀循环符号的独立一维诊断还显示，虽然
  \(p=25,26\) 被EPS标为成功，其二维条件数相对符号参考值已分别偏离约
  \(5.1\times10^{-3}\) 和 \(2.35\times10^{-1}\)；因此这两点不能仅凭小残差视为
  可靠，而 \(p\le24\) 尚未出现同量级的劣化。
- **2026-12-15 均匀周期跨批工作簿**：新增独立生成器，把全量shift-and-invert
  批次的 \(p=3,\ldots,7\)、高次数批次的 \(p=8,\ldots,20\) 和延伸批次的
  \(p=21,\ldots,24\) 合并为固定 \(128^2\) 网格上的22行有效结果。生成时逐字段
  核对两批重复的 \(p=20\)，保留每行来源和输入SHA-256，并在条件数总览中嵌入
  \(\kappa(P_M^{-1}M)\) 随 \(p\) 的折线图。说明页记录 \(p=25,26\) 的参考偏差、
  \(p=27,\ldots,38\) 的非正Ritz值、\(p=39,40\) 的度量数值不定和二维张量度量的
  条件数尺度；原有分批工作簿不被覆盖。
- **2026-12-18 一维均匀周期高次数 EPS 批次**：新增一维周期质量谱驱动，把直接
  组装的 \(M\) 与 \(P_M=T^TM_gT\) 转为 \(128\times128\) 顺序 AIJ 矩阵，并用
  SLEPc EPS 求解 \(Mv=\lambda P_Mv\)。固定批次扫描 \(p=3,\ldots,40\)，默认使用
  EPS/LAPACK、单 MPI rank、`tol=1e-10`，关闭 Ritz 稳定性提前停止；逐例结果、控制台
  日志、manifest 和 summary 分目录保存，支持 dry-run、断点续跑与失败后继续。
  小规模回归已通过；在 \(p=3,n=128\) 时一维条件数的平方与既有二维结果的相对差约
  \(3.1\times10^{-15}\)。完整38例批次现已运行完成且均记录为 `success`；原始结果
  中 \(p=3,\ldots,38\) 的条件数严格递增，而 \(p=39,40\) 与该序列不连续，需结合
  高次数浮点正定性诊断解释，不能仅凭EPS残差判定目标矩阵谱的可靠性。
- **2026-12-19 一维周期高次数工作簿**：新增可复现 Excel 生成器，严格校验38行
  `n=128,pminv_m,EPS/LAPACK` 成功记录和全部结果/控制台文件。工作簿保留原始数值，
  分别绘制全部 \(p=3,\ldots,40\) 结果与 \(p=3,\ldots,38\) 趋势，并加入水平参考线3；
  说明页明确记录 \(p=39\) 的最小值异常和 \(p=40\) 的最大值跳升，但不把参考线3
  写成已经证明的谱上界。
