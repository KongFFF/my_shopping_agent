# 方案一交付：全失败组正优势的公开语义审阅

研究已完成：A_351_500、A_651_800各6组，合计12组/48条/72个组内轨迹对。仅用本地既存材料，无训练、模型采样或新环境回放。

- [完整研究报告](方案一_全失败组正优势语义审阅报告.md)：结论、全部组统计、案例与敏感性。
- [计算汇总](计算汇总.md)：12组索引及4种审阅口径。
- `cases/G01.md`至`cases/G12.md`：全部四轨迹先审内容与揭示后的奖励、优势、六对比较。
- `packets/G01.json`至`G12.json`：奖励遮蔽的完整公开动作/观察；同名Markdown是去重字段摘要，搜索结果等内容以JSON为准。末尾动作的响应为空，不代表动作成功。
- `protocol.md`、`public_reviews.json`、`review_lock.json`：原始规则、揭示前判断及锁定哈希；`protocol_amendment_after_reveal.md`披露揭示后补齐同分类别。
- `sample_private.json`、`source_manifest.json`、`freeze.json`：确定性抽样、真实来源映射及初始哈希。
- `revealed_results.json`、`reward_reveal_manifest.json`：精确数值、互斥分类、全部72对与奖励来源哈希。

从项目根目录复算（只需Python标准库）：

```powershell
python -X utf8 tools/analyze_fs_f_semantic_review.py
```

脚本检查公开审阅/抽样/源文件哈希，重新核对各窗口哈希排名的前6个候选、四轨迹顺序、F/FS标记、native失败、非恒定奖励、R减组均值、12/48/72总数及分类分母，重建奖励揭示数据、案例卡与计算汇总。它不会修改原训练材料、Final评分、公开审阅或冻结协议，也不会自动重写主报告。

`tools/prepare_fs_f_semantic_review.py`保存首次生成奖励遮蔽材料的算法；为保护原始冻结状态，输出目录已存在时拒绝覆盖。`review_lock.json`中的`reward_reveal_started:false`记录的是写入锁时尚未揭示的历史里程碑；当前已揭示的证据在reward_reveal_manifest.json，二者没有冲突。

语义判断由助手完成，依赖明确写出的公开证据和解释口径，没有独立人类评审。抽样准备时已见过来源元数据，奖励遮蔽流程不构成独立盲评。复算能够复现固定判断到结果的计算，不保证另一位评审者得到相同语义判断。源材料完整性受原有认证覆盖限制。
