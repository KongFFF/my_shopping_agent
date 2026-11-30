# 购物Agent：成功参照组重加权

**v0.1.0-offline：代码与离线复算交付。** 微调权重暂不公开分发，GPU实机验收按资源安排后补。[发布说明](docs/release.md) · [模型获取说明](docs/models.md)

完成Qwen3.5-2B的SFT/GRPO复现，研究全失败组比较信号与更新贡献分配。γ=2在500步两项人工成功率各高于原GRPO 2个百分点；B800购买可接受率80.0%，比同端点原GRPO高2个百分点。更强降权没有进一步改善。

[最终实验报告](docs/最终实验报告.md) · [实验条件](docs/experiment_conditions.md) · [安装说明](docs/installation.md) · [统一运行入口](docs/running.md) · [验收范围](docs/build_status.md)

当前默认交付分支为`delivery`；旧`main`仅保留研究历史。[旧main归档快照](https://github.com/KongFFF/my_shopping_agent/tree/archive-main-before-delivery-20261130)保留原始内容，固定复核仍可选择`v0.1.0-offline`标签。

## 当前可执行的复现

在本目录使用Python 3.10以上，无需GPU、模型或API凭据：

```bash
python scripts/delivery.py verify
python scripts/delivery.py results
python scripts/delivery.py studies --output outputs/studies_run1
```

研究复算会解压约159 MiB输入到新输出目录，科学结果与冻结参考逐项比较；不会重新生成语义判断或覆盖冻结证据。第二次运行请使用新的输出目录。

安装了PyTorch后验证组权重、裁剪梯度与微批累积：

```bash
python scripts/test_method.py
```

## 目录

|目录|内容|
|---|---|
|[docs](docs/build_status.md)|最终报告、实验条件和当前验收范围|
|[src](src/shopping_agent/group_weight.py)|正式方法API与标准库离线入口|
|[vendor](vendor/shopping-grpo/README.md)|固定上游源码及已记录运行修正|
|[evidence](evidence/results/human_final_endpoints.json)|人工/自动结果、两项研究、原始输入压缩包|
|[provenance](provenance/source_selection.json)|原始来源和构建指纹|
|[assets](assets/models.json)|外置模型目录；不包含模型张量|

## 来源与贡献

环境、基础Harness与Reward v3来自[YYHDBL/shopping-grpo-longhorizon](https://github.com/YYHDBL/shopping-grpo-longhorizon)，固定提交a583dba4c149be09622ce58ad6f7a160db77bb41。本项目贡献是复现、成功参照组重加权实现、强度/训练端点比较及两项信号研究；第三方来源和源码文件头保留。

Windows/Anaconda的测试入口只对测试子进程设置MKL顺序线程层，避免重复OpenMP库；不使用允许重复库的绕过开关。

## 安装、训练、导出和评测

统一入口：`python scripts/pipeline.py --help`。默认打印计划；明确追加`--execute`才实际运行。完整说明见上方安装和运行文档。独立标准库CPU环境已实际验收，方法与操作流水线13项CPU测试通过。GPU执行使用独立Linux CUDA环境；本轮没有启动训练、权重合并或完整评测。
