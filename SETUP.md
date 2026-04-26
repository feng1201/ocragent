# OCR 项目迁移与环境配置说明

## 一、压缩包内容

压缩包 `OCR_archive.tar.gz`（约 5.4 GB）包含整个 `OCR/` 目录，含 `DeepSeek-OCR` 模型权重、数据集（`dataset/cnn` 约 368 MB）、baseline checkpoints（约 31 MB）、实验输出 `output/`、论文源码 `tnse_paper/`、脚本与文档。已排除 `__pycache__`。

## 二、解压

```bash
# 假设压缩包位于 ~/，解压到 ~/OCR
tar --use-compress-program="pigz -d" -xf OCR_archive.tar.gz
# 若新机器没有 pigz：
# tar -xzf OCR_archive.tar.gz
```

## 三、系统依赖

- Ubuntu 20.04+ / CUDA 11.8（DeepSeek-OCR 推荐） / 一张支持 bfloat16 的 NVIDIA GPU（建议 ≥ 40 GB 显存，跑 DeepSeek-OCR 推理）
- Python 3.12.9（DeepSeek-OCR 官方测试版本）

```bash
sudo apt-get update
sudo apt-get install -y build-essential git wget pigz
```

## 四、Python 环境

建议用 conda 或 uv 新建一个干净环境：

```bash
conda create -n ocr python=3.12.9 -y
conda activate ocr

# 核心：DeepSeek-OCR 官方要求
pip install torch==2.6.0 torchvision --index-url https://download.pytorch.org/whl/cu118
pip install transformers==4.46.3 tokenizers==0.20.3
pip install einops addict easydict
pip install flash-attn==2.7.3 --no-build-isolation

# 本项目其他脚本依赖
pip install numpy pillow tqdm pyyaml datasets tiktoken arxiv rouge_score openai
```

如果想用 vLLM 加速推理：

```bash
uv venv && source .venv/bin/activate
uv pip install -U vllm --pre --extra-index-url https://wheels.vllm.ai/nightly
```

## 五、API Key 配置

项目里多处使用 OpenAI 兼容 API（`run_experiments.py`、`run_ablation.py`、`calibrate_arxiv.py`、`baseline/llm_sc.py`、`dataset_builder/scripts/annotate_llm.py`）。它们从 YAML 配置读取 `api_key` 与 `base_url`。迁移后请检查并修改：

- `dataset_builder/configs/llm_annotation_config.yaml`
- 其他在代码里 `llm_cfg` 字段引用的 YAML

示例：
```yaml
llm:
  api_key: "sk-xxx"
  base_url: "https://api.openai.com/v1"   # 或你的代理地址
  model: "gpt-4o-mini"
```

## 六、快速验证

```bash
cd ~/OCR
# 1. 验证 DeepSeek-OCR 能加载
python - <<'PY'
from transformers import AutoModel, AutoTokenizer
import torch
m = AutoModel.from_pretrained("./DeepSeek-OCR", trust_remote_code=True, use_safetensors=True,
                              _attn_implementation='flash_attention_2')
m = m.eval().cuda().to(torch.bfloat16)
tok = AutoTokenizer.from_pretrained("./DeepSeek-OCR", trust_remote_code=True)
print("model loaded ok")
PY

# 2. 运行一个 baseline
bash run_ours.sh     # 或 run_llm_sc.sh / run_all_experiments.sh
```

## 七、目录结构提示

| 路径 | 说明 |
|---|---|
| `DeepSeek-OCR/` | HuggingFace 格式模型权重 + 代码 |
| `baseline/` | DeepSC / KG-SC / LLM-SC / ScharQ baseline 实现与 checkpoints |
| `dataset/cnn/` | CNN/DailyMail 数据 |
| `dataset_builder/` | 数据构建与 LLM 标注脚本 |
| `scripts/` | 主要实验脚本（如 `run_demo.py`） |
| `output/` | 实验日志与结果 |
| `tnse_paper/` | IEEE TNSE 论文 LaTeX 源码 |
| `tnse_template/` | 论文模板 |
| `run_*.sh`, `run_*.py` | 顶层运行入口 |

## 八、下一步（迁移到新机器）

1. 把 `OCR_archive.tar.gz` 上传到新服务器（`scp` / `rsync` / 对象存储均可）。
2. 按上面 2~5 节完成解压与环境配置。
3. 填写 API key，运行第六节验证。
