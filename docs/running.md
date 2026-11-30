# 统一训练、导出与评测入口

`python scripts/pipeline.py --help`列出全部子命令。下方命令默认只预览；检查计划后自行追加`--execute`执行。GPU及环境执行限Linux；计划和离线复算支持Windows。路径均相对交付目录或由参数指定。

## SFT：从原始基座训练

```bash
python scripts/pipeline.py train --stage sft --model assets/models/qwen-base --output outputs/sft_run1
```

显式指定普通SFT800／200、3 epoch、最大长度24576、batch1、梯度累积8、LR1e-4、warmup3%、LoRA16／32／0.05、SDPA和梯度检查点。不会自动合并模型或发起评测；预计过滤超长轨迹后为799条、300次更新，以实际日志为准。

训练完成后单独导出：

```bash
python scripts/pipeline.py export --kind sft --base-model assets/models/qwen-base --adapter outputs/sft_run1/adapter --output outputs/sft_export1
```

导出要求同一流水线的训练计划、匹配基座及`checkpoint-300/trainer_state.json`。合并后在`merged/delivery_identity.json`写入新SFT300文件指纹。新训练权重不会被标为历史SFT300，也不保证与历史Final成绩逐题相同。

## GRPO：A／B／C和完整恢复

使用已验收历史SFT300：

```bash
python scripts/pipeline.py train --stage grpo --arm B --model assets/models/sft300 --updates 350 --output outputs/b350
python scripts/pipeline.py train --stage grpo --arm B --model assets/models/sft300 --updates 500 --resume outputs/b350/checkpoints/global_step_350 --output outputs/b500
```

使用刚完成的SFT导出时，将模型路径设为`outputs/sft_export1/merged`，并添加`--sft-identity new-run`。默认`archived`严格核对历史SFT300的八份文件；`new-run`核对新流水线的身份收据与内容。

`--arm A/B/C`分别选择原基线、γ2、γ4。A只安装原padding兼容；B/C接入冻结weighting hook，保留UID分组、全批有效token归一化、原奖励和动态筛组。实际训练使用历史完整组合配置，仅替换交付路径、阶段边界、输出与显式方法hook，不回退到未做内存修正的默认配置。

支持350、500、650、750、800这些有效更新边界。首15次更新warmup，恢复不重新warmup；恢复必须提供完整模型、优化器、extra状态、数据状态和world_size1配置，并校验PT压缩结构CRC。由本入口产生的恢复点还检查实验组和SFT身份；历史外部检查点需根据原收据核对归属后显式提供匹配的`--resume-arm`。

B800最后阶段单列：

```bash
python scripts/pipeline.py train --stage grpo --arm B --model assets/models/sft300 --updates 800 --resume outputs/b750/checkpoints/global_step_750 --profile b800_finish --output outputs/b800
```

`b800_finish`只允许B、750恢复、800目标，将连续跳过阈值设为50。其余配置为10，不把历史尾段差异隐藏进全程默认值。端点相同不代表复现了历史的所有偶发OOM、满盘或物理采样成本。

执行时保存`run_plan.json`、实际`configs/train.yaml`、训练诊断和`weights.jsonl`。默认保留检查点，不自动删除旧点；需预留足够磁盘。失败命令保留`command_N.log`和失败记录，不能将失败目录当作新运行重用。

## GRPO检查点导出

```bash
python scripts/pipeline.py export --kind grpo --checkpoint assets/models/b800/global_step_800 --base-model assets/models/sft300 --output outputs/b800_export1
```

先核验SFT300身份、world_size1和actor文件，再使用历史单rank gloo＋`use_cpu_initialization`的FSDP导出，得到`hf_unmerged`与`lora_adapter`；第二阶段将适配器合并到导出器还原的`hf_unmerged`底座，**不是把GRPO适配器直接挂到原始Qwen**。中间检查rank16／alpha32、有限张量和非零LoRA B。完成后写模型文件指纹与身份收据。

如果GRPO来自新的SFT300，`--base-model`指向新SFT导出并添加`--sft-identity new-run`。合并和导出均只在显式执行时发生，本轮未加载权重测试这条GPU栈流程。

## 模型服务和固定评测

先安装并启动购物环境，在另一个终端提供OpenAI兼容模型服务：

```bash
python scripts/pipeline.py serve --model outputs/b800_export1/merged --port 8000 --execute
```

评测命令：

```bash
python scripts/pipeline.py evaluate --suite dev50 --served-model shopping-agent --output outputs/b800_dev1
python scripts/pipeline.py evaluate --suite final200 --served-model shopping-agent --output outputs/b800_final1
```

默认连接5700环境和8000模型服务，可通过`--env-url`和`--llm-base-url`指定。固定temperature0、top-p1、512生成token、35步、24576上下文及原观察预算，关闭压缩。Dev50／Final200使用固定任务顺序，执行完成检查任务数与逐题ID顺序。

本地服务默认API key为EMPTY；远端服务用环境变量`SHOPPING_LLM_API_KEY`，或通过`--api-key-env`指定变量名。打印和保存的计划不包含其值。结果是原自动评分，与冻结人工Final计数分别保存。

GPU任务的输出目录必须全新或为空，拒绝覆盖证据、源码和配置目录。需要跟踪进度时，在另一个终端查看相应`outputs/.../command_N.log`。服务命令前台运行，不自动杀掉其他服务或启动额外评测。

[安装说明](installation.md) · [实验条件](experiment_conditions.md) · [首页](../README.md)
