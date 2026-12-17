# F 的区域补全与背景校准

本包在已冻结的区域 J 融合 F 上，分别验证区域遗漏和弱区域对应两个问题。十二项 valid 与三个族胜者的普通／跨组合 test 已完成并封存。原基线仍为唯一 valid 主选；新增方案的 ordinary exact 下降，cross coverage 前排改善，不能概括为全面增强或全部失败。实验属于查看既往结果后提出的研究，不改写历史选择过程，也不自动替换项目主方法。

公共运行与结果管理见[项目说明](../../../doc/项目说明.md)，正式 test 比较统一维护在[消融实验](../../../doc/消融实验.md)。来源配方见[区域 J 与面积融合](../f_region_area_fusion/README.md)；这里只记录本轮专属设计与入口。

## 固定区域与评分

基线为此前 valid 选出的 `add_a0p4_b0p25`：cc8、最小面积 5、Top-4、冻结 h512 `best_nce`、seed=2026、单向贪心一对一匹配，以及查询区域 `sqrt(area)` 加权聚合。区域对分数保留原运算顺序：

```text
C = clip(cos(h_query, h_candidate), 0, 1)
T = exp(-0.5 * Hellinger(J_query, J_candidate))
A = exp(-0.5 * abs(log(r_query) - log(r_candidate)) / 1.5)
S = 0.75 * (0.4*C + 0.6*T) + 0.25*A
```

`J` 是原始区域全部缺陷点的 128 维径向位置与形态联合分布，`r` 为区域原始缺陷面积除以有效晶圆面积。这里的区域结构强度为 0.5，与此前整图 `exp(-2D_J)` 不同；没有新增整图融合或最优匹配。公式在文稿中可写为 `0.30C+0.45T+0.25A`，实现不改变嵌套浮点算术。

三种区域方案都先逐像素核对原 cc8 Top-4；前面的旧区域、旧 h512 特征、区域 J、面积与径向描述符保持原顺序、原 dtype 和逐字节一致。

| 方案 | 固定规则 | 主要比较问题 |
| --- | --- | --- |
| `base4` | 完整复用原 Top-4，不增加区域 | 历史基线重放 |
| `top8` | 原 Top-4 后最多补 4 个面积至少 5 的剩余完整 cc8 区域 | Top-4 截断遗漏 |
| `residual8` | 从原 Top-4 之外的全部原始缺陷点出发，包括被最小面积规则丢弃的小片；按像素间距离平方不超过 8 的邻接图求传递闭包，保留面积至少 5 的前 4 组 | 能否用可追溯的碎片归组补充遗漏 |

新增区域均按原始面积降序、首个行优先像素索引升序排列。实际旧区域不足 4 个时，从其后接续编号；新增最多 4 个，总数不超过 8。归组只改变哪些缺陷像素属于同一区域，不填正常像素，也不将原 Top-4 像素纳入补充区域。距离不超过 `sqrt(8)` 的邻近归组思想与项目现有 NPFC-pre 有关联，不宣称原创分割算法；本轮区别在于冻结原 Top-4 后，只对其余全部缺陷点归组，并保留小片供合并。

新增区域使用原三通道固定 52×52 窗口、resize 至 96×96，由冻结 CNN 编码并采用原 NumPy L2 归一化；无重训或微调。每张原图的全部原始缺陷点只做一次 tensor voting，再按各方案的完整原始 mask 池化 J。原 Top-4 的描述符重算核对通过后仍复制历史值。新增大跨度区域可能被固定窗口截断，缓存另存原图区域面积和窗口保留率，不将完整 mask 的几何量冒充 CNN 已观察到的全部像素。

## 固定训练参考与净证据

从原冻结 train Top-4 缓存中，用 seed=2026 在非空训练晶圆间无放回抽取 4,096 张，每张再均匀抽取一个区域。该参考身份只生成一次，并在三个区域方案、valid 和 test 之间共享；不使用标签，不从 valid/test 构建参考库，也不按每个方案重新抽样。

对每个待检索区域 `i`，计算它与这 4,096 个参考区域的原始分数 `S`，用 NumPy `quantile(method='linear')` 得到预设背景分位数 `tau_i`。每个方案固定比较四项：`none`、`q75`、`q90`、`q95`。

```text
none: E_ij = S_ij
q75/q90/q95: E_ij = max((S_ij - tau_i) / (1 - tau_i), 0)
tau_i == 1: E_ij = 0
```

净证据同时完成区域间重标定和低分拒配，因此不是“只改变拒配”的纯消融。分位数表示对固定训练参考的相对位置，不是匹配正确概率或已验证的误报率。候选标签与候选图库分数分布均不参与阈值计算。

贪心匹配按 `E_ij` 降序进行，零证据不配对；并列规则保持原查询区域／候选区域索引顺序。最终仍除以查询的**全部已选区域** `sqrt(area)` 权重之和，未匹配区域贡献零，不改成只除以成功匹配区域。候选多余区域不直接扣分。补全方案会同时改变可参与匹配的区域及查询聚合分母，不能把成绩差异全部归因于像素保留率。

## valid 选择与 test 门禁

固定网格为 `3 个区域方案 × 4 个净证据设置 = 12 项 valid`，必须全部完成并通过核验，再按固定 500 个 query 的整数 Top-10 命中总数选择。命中同分依次优先原基线、较少的最大区域数、较弱的背景分位数，最后按方案名排序；不按浮点显示后的百分比打破并列。

除基线 `base4_none` 外，预设三个互斥实验族：

| 实验族 | valid 成员 | 冻结后正式 test |
| --- | --- | --- |
| 背景校准与拒配 | `base4_q75/q90/q95` | 族内 valid 胜者 1 项 |
| 区域补全 | `top8_none`、`residual8_none` | 族内 valid 胜者 1 项 |
| 区域补全＋背景校准 | `top8/residual8 × q75/q90/q95` | 族内 valid 胜者 1 项 |

唯一主方案是 **12 项中的全局 valid 胜者**，可能仍为原基线；不能改成在三项 test 中挑最高者。三个族胜者都在普通 test 和跨组合 coverage test 上评价，共六项新 test 评价，回答各方向的预设比较。原基线另生成完整分数用于历史重放，不将这份重放再次登记为新 test 方法。

普通协议保持 valid 500 query × 3,598 候选、test 7,199 query × 7,198 候选，均仅排除自身。跨组合协议只额外排除相同完整 multi-hot 组合，使用完整过滤候选库重新排名，不过滤旧 Top-500。保留原 exact/coverage 定义、K=1/5/10/20/50/100/500、总体／类别宏平均／单混合／标签数量分组；跨组合仍为原六项 coverage 指标，不增加新的覆盖等级指标。两种协议分表，test 不改权重、参考、分位数、区域规则或主方案。

## 本轮 valid 结果与冻结决定

正式输出根为 `artificial/f_region_evidence_20261120T213736+0800/`。根 manifest 记录实际开始于 **2026-11-20 21:38:15（+08:00）**；目录名中的21:37:36不是实际开始时间。十二项 valid 已全部完成并核验，于 **21:44:51（+08:00）**冻结选择。全轮于22:22:18（+08:00）完成并通过根封存，实际用时44分03秒；下表只列valid，test及独立分析见下一节。

下表由十二份原始报告及[valid索引](../../../artifacts/artificial/f_region_evidence_20261120T213736+0800/evaluation_index_valid.json)程序化摘录，按[冻结选择](../../../artifacts/artificial/f_region_evidence_20261120T213736+0800/selection.json)的原顺序展示。三个指标均为总体百分数；`E75/E90/E95` 分别表示前述背景分位数净证据，`S` 表示原始区域对分数。选择只依据 exact P@10 的整数命中数，其余指标用于报告。

| valid名次 | 区域与净分数（实验ID） | 冻结角色 | Top-10命中数／5,000 | exact P@10 | exact mAP@100 | Coverage-nDCG@10 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 1 | 原Top-4，S（`base4_none`） | 唯一主选 | 2613 | 52.2600 | 16.2784 | 84.5690 |
| 2 | 补足最多8个cc8区域，S（`top8_none`） | 补全族胜者 | 2536 | 50.7200 | 15.6008 | 84.4076 |
| 3 | 原Top-4，E75（`base4_q75`） | 背景校准族胜者 | 2477 | 49.5400 | 14.8888 | 84.2099 |
| 4 | 补足最多8个cc8区域，E75（`top8_q75`） | 组合族胜者 | 2421 | 48.4200 | 14.8404 | 84.1396 |
| 5 | 补充残余归组，E75（`residual8_q75`） | — | 2356 | 47.1200 | 13.6817 | 83.3855 |
| 6 | 原Top-4，E90（`base4_q90`） | — | 2351 | 47.0200 | 13.7473 | 84.0956 |
| 7 | 补充残余归组，E90（`residual8_q90`） | — | 2332 | 46.6400 | 13.4321 | 83.3977 |
| 8 | 补充残余归组，S（`residual8_none`） | — | 2329 | 46.5800 | 12.6093 | 82.8561 |
| 9 | 补足最多8个cc8区域，E90（`top8_q90`） | — | 2328 | 46.5600 | 14.1176 | 83.7436 |
| 10 | 补足最多8个cc8区域，E95（`top8_q95`） | — | 2235 | 44.7000 | 13.0611 | 83.1109 |
| 11 | 补充残余归组，E95（`residual8_q95`） | — | 2231 | 44.6200 | 12.7045 | 82.5741 |
| 12 | 原Top-4，E95（`base4_q95`） | — | 2204 | 44.0800 | 12.5791 | 83.4408 |

全局主选仍为原基线 `base4_none`（2,613／5,000，52.26%）。三个非基线族按事先规则分别冻结 `base4_q75`、`top8_none`、`top8_q75`；它们进入 test 是预设的族内验证，不表示它们在 valid 超过原基线，也不能在 test 后把其中最高者改为主选。十二项中原基线的上述三个展示指标均最高；这限定了本轮冻结配方与网格的有效性，尚不能推断所有区域补全或校准方式都不可行。

valid 基线对原来源的全部500个query、250,000行Top-500顺序与分数逐项重放，误差为0，见[历史重放](../../../artifacts/artificial/f_region_evidence_20261120T213736+0800/baseline_replay_valid.json)。各方案原Top-4特征／描述符字节保持一致，见[原区域保护审计](../../../artifacts/artificial/f_region_evidence_20261120T213736+0800/preserved_regions_valid.json)。[区域公式与贪心审计](../../../artifacts/artificial/f_region_evidence_20261120T213736+0800/formula_audit_valid.json)每项覆盖37类代表各20个候选，共740对，十二项合计8,880个方案配对；最大原始分量误差1.1102×10⁻¹⁵，聚合误差4.4409×10⁻¹⁶。[背景校准审计](../../../artifacts/artificial/f_region_evidence_20261120T213736+0800/calibration_audit_valid.json)对每种区域方案的37个代表区域逐一核对全部4,096个训练参考及线性分位数，最大阈值误差3.3307×10⁻¹⁶。以上均是 valid 证据，不扩大称为已完成 test 或全量独立区域公式复算。

## test 结果与独立分析

普通与跨组合test各包含三个valid冻结族胜者；原基线与WBBS只引用历史报告。以下数值为总体百分数，主方案始终是valid全局胜者`base4_none`，不因组合族的cross成绩较高而改选。完整K、分组和区间见[消融实验第12节](../../../doc/消融实验.md#12-区域补全与背景校准)。

**普通test**

| 方法 | exact P@10 | exact mAP@100 | Coverage-nDCG@10 |
| --- | ---: | ---: | ---: |
| 原Top-4基线 $F_4(S)$ | 59.7819 | 12.4575 | 87.8135 |
| Top-4净证据 $F_4(E_{75})$ | 56.9815 | 11.1720 | 87.3440 |
| 补充cc8 $F_8(S)$ | 58.5762 | 11.8645 | 87.9018 |
| 补充cc8＋净证据 $F_8(E_{75})$ | 55.9300 | 11.0552 | 87.4487 |
| WBBS $W$ | 58.1289 | 13.2996 | 87.8320 |

**跨组合test**

| 方法 | Coverage-nDCG@10 | FullCoverage P@10 | FullCoverage mAP@100 |
| --- | ---: | ---: | ---: |
| 原Top-4基线 $F_4(S)$ | 75.3510 | 36.3981 | 2.4194 |
| Top-4净证据 $F_4(E_{75})$ | 76.1955 | 38.2720 | 2.5953 |
| 补充cc8 $F_8(S)$ | 76.0963 | 37.5149 | 2.4323 |
| 补充cc8＋净证据 $F_8(E_{75})$ | 76.7081 | 38.8221 | 2.5498 |
| WBBS $W$ | 74.8829 | 35.0660 | 2.7083 |

组合族相对原基线的cross nDCG／FullCoverage P@10提高1.3572／2.4239个百分点，95%条件配对区间分别[1.1467,1.5581]／[2.1169,2.7226]；ordinary exact P@10则低3.8519个百分点，区间[−4.1909,−3.5102]。相对WBBS，组合族cross nDCG／P@10高1.8253／3.7561个百分点，但FullCoverage mAP@100低0.1585个百分点，区间[−0.2174,−0.0995]。该收益适用于缺少同组合候选时的前排覆盖，不能扩大为完整组合精确检索或较深排名均受益。

独立分析按原query_id配对、37种完整组合分层，2,000次bootstrap，seed2026；区间只反映固定模型／gallery条件下的query重采样，不校正多重比较、valid选择或既往test探索，不代表跨seed稳定性。全部区间见[paired_bootstrap.csv](../../../artifacts/artificial/f_region_evidence_analysis_20261120T222259+0800/paired_bootstrap.csv)。

**区域审计。** valid累计缺陷像素保留率为base4 66.2307%、top8 71.6805%、residual8 94.6182%；test分别为66.2091%、71.6878%、94.6032%。原Top-4 h512／描述符逐字节保持一致，重算差异0。residual8未获valid族内选中，因此只有test缓存审计，没有test检索成绩。更多像素不等于更完整的缺陷语义；top8新增区域平均占聚合权重25.8669%，占已保留像素9.9749%，前者为匹配前`Σ新增sqrt(area)/Σ全部sqrt(area)`，后者为`Σ新增area/Σ全部已保留area`，两者都是逐query比例均值，均不是实际得分贡献。原始mask、归组成员、背景阈值与贡献均可追溯；37类×rank1/10/100的解释样例不作为全query匹配统计或因果证明。

**完成范围。** 十二项valid及六项test评价全部核验；ordinary与cross每项分别检查51,818,402／50,395,860个缓存候选分数，保存分数误差0，最大指标误差分别2.1094×10⁻¹⁵／4.4409×10⁻¹⁶。区域公式与校准是独立抽查，不是第二遍全量区域评分。429／583个阶段来源文件分别绑定SHA；56,063个历史文件保护不变。根封存在服务器完整核验，本地同步轻量报告，大排名和缓存保留服务器。本轮新增18项（12项valid、3项普通test、3项跨组合test），登记共440项，原422项记录及既有来源条目逐项深度不变；官方collect/check、快照与大型派生表两套归档pack/verify均通过。[登记审计](../../../artifacts/artificial/f_region_evidence_20261120T213736+0800/registration_audit.json)保存新增身份与核验凭据。来源见[根完成标记](../../../artifacts/artificial/f_region_evidence_20261120T213736+0800/completed.json)、[普通test索引](../../../artifacts/artificial/f_region_evidence_20261120T213736+0800/evaluation_index_test.json)、[跨组合索引](../../../artifacts/artificial/f_region_evidence_20261120T213736+0800/evaluation_index_cross_test.json)及[独立分析manifest](../../../artifacts/artificial/f_region_evidence_analysis_20261120T222259+0800/analysis_manifest.json)。

## 运行入口

在仓库根目录使用原 NumPy/PyTorch 环境。正式新增区域特征默认在 CUDA 提取；CPU 选项供实现检查。为保持原分数重放，真实运行要求三个 BLAS/OpenMP 线程变量均为 1：

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
python -m unittest discover -s f_region_evidence/tests -v
python -m f_region_evidence.run --dry-run
python -m f_region_evidence.run --stage valid --check-inputs
python -u -m f_region_evidence.run --stage valid --device cuda --prepare-workers 4 --workers 8
```

默认创建 `artificial/f_region_evidence_<时间>/`；实际开始时间与 run_id 以持久化 manifest／各评价身份为准。可通过 `--output-root` 指定一个全新独立目录。valid 结束后，使用该目录及已经封存的选择继续：

```bash
python -u -m f_region_evidence.run --stage test --resume-root artificial/<本轮目录> \
  --device cuda --prepare-workers 4 --workers 8
```

`--stage all` 是默认值，依次执行完整 valid、冻结选择、普通 test 与跨组合 test。`--stage test` 必须显式指定 `--resume-root`，且十二项 valid 的完成文件、选择、索引及签名一致。完整缓存可按签名复用；未完成的直接目标目录拒绝覆盖，未完成 attempt 保留用于排查，不承诺任意阶段或逐 batch 断点续跑。模型、来源、科学源码、配置或受绑定的数值环境变化需新目录。

## 产物、验证与解释边界

主要产物如下，所有路径均在本轮独立根目录内：

- `run_manifest.json`、`reference.json`、`inputs_valid.json`、`inputs_test.json`：设计、固定训练参考、两阶段来源 SHA 绑定及真实运行身份。test 特征与评价报告只在 valid 选择冻结后加载；共同原始 NPZ 的读取用于冻结数据协议核对及按 split 提取原图。
- `cache/{valid,test}/{base4,top8,residual8}/`：特征、原图 mask、完整区域描述符、`region_trace.jsonl` 与覆盖／窗口审计。trace 保存 sample_id、区域像素索引、原 cc8 成员及保留原因。
- `calibration/{valid,test}/{proposal}/`：所有真实区域的三组背景阈值、参考身份及封存证据。
- `score_cache/{valid,test}/{variant}/`：float64 全候选分数；valid 为 500×3,599，test 为 7,199×7,199。自身位置保存零但永不进入候选排名；跨组合复用完整分数。
- `valid/`、`test/`、`cross_test/`：各评价身份、Top-500 排名、逐查询／类别及聚合报告、独立核验与完成标记；`selection.json` 和 `valid_completed.json` 冻结选择，`comparison_*.csv` 汇总相应协议成绩。
- `preserved_regions_*.json`、`formula_audit_*.json`、`calibration_audit_*.json`、`baseline_replay_*.json`：旧区域全部字节核对、区域公式／贪心抽查、训练参考背景校准抽查，以及原基线全部查询 Top-500 顺序与分数重放。
- `explanations/{valid,test}/{variant}/examples.json`：预设每种完整标签组合的首个固定查询，展示其第 1、10、100 名候选的匹配、阈值与贡献，不按 test 成功案例挑图。标签只用于分组展示。

完整候选排名与指标由独立实现从已封存的完整分数缓存核验；区域公式与背景校准另做预设代表查询抽查。该核验范围不是第二遍全量独立区域公式计算。正式完成需子项与根封存、来源和科学源码复核、历史文件保护全部通过，再按项目规则登记、生成汇总并打包校验归档。

已有模型、NPZ、冻结清单、训练参考、旧区域缓存及所有历史排名／报告均只读。`base4_none` 必须重现原区域 J 配方，不因本轮实验修改原来源或阈值来通过重放。

本轮可解释的是每个区域为何按固定规则被保留或归组、哪些区域对应被背景阈值削弱／拒绝，以及它们对最终分数的贡献；不把连通区域等同于缺陷语义，不把贡献分解等同于区域必要性的因果证明。碎片可能是噪声，邻近归组可能混合不同缺陷，新增区域的固定窗口也可能丢失信息；本轮结果已显示目标取舍，以上风险不能仅凭总体检索成绩归因；更高像素覆盖和可视化贡献都不自动证明语义机制。
