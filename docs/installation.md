# 独立安装

所有命令以交付目录为当前目录。统一入口默认只打印计划；追加`--execute`才实际执行。计划不读取模型张量、不发起评测请求。

## CPU：校验、结果与研究复算

Python 3.10以上即可，使用标准库，不需要pip、GPU或模型。

```bash
python scripts/pipeline.py install --profile cpu --execute
```

Linux使用`.venv-cpu/bin/python`，Windows使用`.venv-cpu/Scripts/python.exe`：

```bash
.venv-cpu/bin/python scripts/delivery.py verify
.venv-cpu/bin/python scripts/delivery.py results
.venv-cpu/bin/python scripts/delivery.py studies --output outputs/studies_cpu_run1
```

方法测试另需PyTorch，可在已有PyTorch环境执行`python scripts/test_method.py`，或在单独的Python虚拟环境安装`requirements/method.txt`。CPU复算环境故意不安装PyTorch。Windows测试入口只对测试子进程设置MKL顺序线程层，避免Anaconda重复OpenMP库冲突。

## Linux CUDA：SFT、GRPO、导出和模型评测

先提供`uv`命令和可用CUDA驱动，再执行：

```bash
python scripts/pipeline.py install --profile gpu
python scripts/pipeline.py install --profile gpu --execute
```

安装使用固定上游的`uv.lock`和`--frozen`，创建交付目录内的`.venv-gpu`，不使用A或AutoDL已有虚拟环境。Python固定3.12，Transformers固定提交`7ea2320c76117e6742364808a666ef6f2fb40a67`。Torch 2.11.0、veRL 0.8.0、vLLM 0.25.1、Ray 2.56.1、TensorDict 0.10.0、NumPy 2.2.6等版本沿用历史锁。

安装后自动运行`install_compat.py`：先检查包版本和Transformers提交，再将8份已捕获的兼容源码应用到**这份交付版的GPU虚拟环境**。拒绝写入系统环境；原字节保存在`outputs/install/compat_backup/`，变化记录在`outputs/install/compatibility.json`。不执行未经核对的全局site-packages修改。

## ShopSimulator环境

环境使用独立Python3.10虚拟环境和原固定requirements，避免其NumPy1.26.4与训练环境NumPy2.2.6混装。

```bash
python scripts/pipeline.py install --profile environment --execute
python scripts/pipeline.py environment --action build --execute
python scripts/pipeline.py environment --action serve --port 5700 --execute
```

构建会解压固定商品压缩文件并检查内容哈希。未压缩商品文件是可重建缓存；新SQLite索引与索引清单放在`outputs/environment/`，不会覆盖冻结的原索引清单。环境服务前台运行，模型服务另开终端。

## 资产与执行边界

本次不公开微调权重；公开基座、从头训练与已有权重的放置见[模型获取说明](models.md)。已持有模型时按[模型目录](../assets/models.json)手动放入本地。历史SFT300使用文件级哈希核验；新训练SFT300通过本流水线生成的身份收据绑定。云盘已验收端点继续有效，未提供的公开下载URL或基座精确revision不由脚本猜测。

原实验使用单张约96GiB显存的RTX PRO 6000 Blackwell，SFT峰值约74.4GiB。本轮已验证独立CPU环境与操作计划；Linux CUDA依赖安装、真实模型导出、训练与推理尚未在本轮执行。历史锁和兼容源码已提供，GPU可执行流程仍需要目标机器验收。

[运行说明](running.md) · [验收范围](build_status.md) · [首页](../README.md)
