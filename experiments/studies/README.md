# 独立检索实验代码

这 25 个实验包记录了晶圆图检索从局部区域表示、整图融合到论文主方法的演变。当前主方法的阅读顺序是 **旋转 CNN 训练 → 融合配权与检索 → 消融 → 区域解释**。各包的 README 给出自己的配置、运行命令和评价范围。

## 当前主方法与论文证据

| 实验包 | 研究问题与用途 |
| --- | --- |
| [cnn_augmentation](cnn_augmentation/README.md) | 比较裁剪、Cutout、噪声、旋转和平移五种区域输入增强。当前方法取任意角旋转训练的第 100 轮，在原始视图上提取特征。 |
| [cnn_rotation_fusion](cnn_rotation_fusion/README.md) | 固定旋转编码器，在验证集比较 12 组加法权重，并评价普通与跨缺陷组合检索。当前方案为深度相似度 × 0.34、结构相似度 × 0.51、面积相似度 × 0.15 三项相加。 |
| [paper_c_rotation](paper_c_rotation/README.md) | 在当前编码器和权重下运行 C1–C5 受控消融，比较各评分项对检索的贡献。 |
| [paper_d_rotation](paper_d_rotation/README.md) | 从当前方法的真实排名复原区域对应和评分分项，通过遮蔽检验解释与分数变化是否一致。 |
| [paper_c_ablation](paper_c_ablation/README.md) | 旧编码器与旧配权的 C 组消融，追溯早期论文证据时使用。 |
| [paper_d_explanation](paper_d_explanation/README.md) | 旧编码器与旧配权的 D 组解释，保留当时的样例、分项评分与遮蔽设计。 |

## 区域表示与评分

| 实验包 | 研究问题与用途 |
| --- | --- |
| [b1_structure_fusion](b1_structure_fusion/README.md) | 在局部匹配、整图分数与角向信息组成的基线上，引入形态与径向位置的联合分布。 |
| [b1_ablation](b1_ablation/README.md) | 复用 B1 的冻结模型和特征，逐项去除局部、整图、角向等成分，核对各成分对排名的影响。 |
| [cnn_refinement](cnn_refinement/README.md) | 分别测试两种区域编码器改进：训练时丢弃窗口上下文、从负例中筛除高相似邻居。 |
| [f_region_structure](f_region_structure/README.md) | 将联合分布引入区域配对，比较固定结构描述和可学习的区域表示。 |
| [f_region_score_search](f_region_score_search/README.md) | 固定区域特征，在验证集对照加法、乘法及混合评分，选择区域评分公式。 |
| [f_region_score_test](f_region_score_test/README.md) | 对上一项验证集选出的等权加法方案执行完整测试。 |
| [f_region_area_fusion](f_region_area_fusion/README.md) | 在验证集比较 CNN、区域结构和相对面积的 29 组融合评分，对冻结的前十组执行测试。 |
| [f_region_j_cross_test](f_region_j_cross_test/README.md) | 对旧区域结构融合配权做跨组合覆盖评价，检查查询标签在不同组合候选中的覆盖情况。 |
| [f_region_evidence](f_region_evidence/README.md) | 研究遗漏区域和较弱的区域对应，测试区域补全及背景校准。 |
| [f_region_wbbs](f_region_wbbs/README.md) | 固定外层区域配对，检验区域内部的点级最佳伙伴匹配能否改善结构评分。 |
| [f_representation_audit](f_representation_audit/README.md) | 诊断冻结区域特征的同类分离、同类负例及窗口上下文依赖。 |

## 整图与多方法融合

这些包中的 F 是局部匹配分数，G 是 WaPIRL 整图深度分数，J 是整图形态与径向联合分布的相似度，W 是 WBBS 分数。各实验采用的 F 版本见对应说明。跨组合评价会排除与查询具有相同完整标签组合的候选。

| 实验包 | 研究问题与用途 |
| --- | --- |
| [gj_fusion](gj_fusion/README.md) | 单独比较整图 G 与结构 J 的加权加法和加权乘法。 |
| [fgw_fusion](fgw_fusion/README.md) | 用几组固定公式检验局部 F、整图 G 和 WBBS 分数的融合。 |
| [fgw_grid_search](fgw_grid_search/README.md) | 在验证集对 F、G、WBBS 做配权搜索，完整网格含 166 项。 |
| [fgw_topk_test](fgw_topk_test/README.md) | 将验证集冻结的前十组公式用于普通测试，候选库保留其他同组合样本。 |
| [fgw_cross_test](fgw_cross_test/README.md) | 对同十组公式执行跨组合测试，用标签覆盖评价排序。 |
| [fgj_cross_test](fgj_cross_test/README.md) | 在跨组合协议下比较 F、G、J、WBBS 单项及两组加法，共六项对照。 |
| [fw_cross_test](fw_cross_test/README.md) | 在跨组合协议下检验单独 F 与 F×WBBS。 |
| [fw_add_cross_test](fw_add_cross_test/README.md) | 在相同候选范围下补充 F 与 WBBS 的等权加法，供与乘法对照。 |

## 在服务器上复核或运行

从项目根目录运行下面的命令可查看 B1 入口的参数。

```bash
experiments/studies/legacy python b1_ablation/run.py --help
```

各包 README 中原有的 `python`、`bash` 或 `tmux` 命令，都可以从这个入口执行。需要连续使用多条命令时，运行 `experiments/studies/legacy bash` 打开兼容终端，完成后输入 `exit`。通过此入口启动的 tmux 任务可用 `experiments/studies/legacy tmux ls` 查看。

服务器使用 Linux 的 bubblewrap，在命令运行期间向该进程提供原项目布局。已发表运行对源码绝对路径和字节哈希的校验仍使用当时的路径。源码、已有输出目录和日志使用服务器上的同一份文件；新运行按对应实验的原规则写入已有输出目录。日常阅读、编辑和 Git 操作在正常项目目录中进行。

在服务器普通终端里，B1 的历史运行保存在 `artifacts/artificial/b1_ablation_…/` 和 `artifacts/artificial/b1_structure_all_…/`，旋转 CNN 模型和主方法成绩从 `artifacts/results/` 查找。在兼容终端里仍使用论文当时的 `artificial/`、`results/` 和 `artifacts/` 路径。重新采集成绩、执行依赖旧结果路径的脚本时也使用该入口。完整映射见服务器 `artifacts/目录说明.md`。早期 A–G、手工方法及监督实验仍可从[实验总览](../README.md)查找。
