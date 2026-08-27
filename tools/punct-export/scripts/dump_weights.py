#!/usr/bin/env python3
"""FunASR ct-transformer punc checkpoint (model.pt) -> MLX safetensors.

usage: dump_weights.py <src_dir> <out_dir>
src_dir 含 model.pt / config.yaml / tokens.json;out_dir 输出
model.safetensors(fp32,torch 布局)+ config.json + tokens.json。

checkpoint 键名映射到 MLX 侧布局,加载端 sanitize() 只负责
fsmn_block 的转置——与 SenseVoice 同一约定。

实际 checkpoint(lucasjin/punc_ct-transformer_zh-cn-common-vocab272727-pytorch)
与 FunASR 模块命名的差异:
- decoder.{weight,bias}              -> punc_linear.{weight,bias}
- encoder.encoders0.0.*              -> encoder.encoders.0.*
  (SANMEncoder 第一层单独放在 encoders0,先执行)
- encoder.encoders.{i}.*             -> encoder.encoders.{i+1}.*
  (剩余 num_blocks-1 层顺移,保持执行顺序)
"""
import json
import re
import shutil
import sys
from pathlib import Path

import torch
import yaml
from safetensors.torch import save_file

EXPECTED_KEYS = {
    "embed.weight",
    "punc_linear.weight", "punc_linear.bias",
    "encoder.after_norm.weight", "encoder.after_norm.bias",
}
LAYER_SUFFIXES = [
    "self_attn.linear_q_k_v.weight", "self_attn.linear_q_k_v.bias",
    "self_attn.linear_out.weight", "self_attn.linear_out.bias",
    "self_attn.fsmn_block.weight",
    "feed_forward.w_1.weight", "feed_forward.w_1.bias",
    "feed_forward.w_2.weight", "feed_forward.w_2.bias",
    "norm1.weight", "norm1.bias", "norm2.weight", "norm2.bias",
]


def rename_key(key: str) -> str:
    if key.startswith("decoder."):
        return "punc_linear." + key[len("decoder."):]
    if key.startswith("encoder.encoders0.0."):
        return "encoder.encoders.0." + key[len("encoder.encoders0.0."):]
    m = re.match(r"encoder\.encoders\.(\d+)\.(.*)", key)
    if m:
        return f"encoder.encoders.{int(m.group(1)) + 1}.{m.group(2)}"
    return key


def main() -> None:
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    cfg = yaml.safe_load((src / "config.yaml").read_text())
    ec = cfg["encoder_conf"]
    punc_list = cfg["model_conf"]["punc_list"]
    num_blocks = ec["num_blocks"]

    sd = torch.load(src / "model.pt", map_location="cpu", weights_only=True)
    if "state_dict" in sd:  # 完整 checkpoint dict 则先解嵌套
        sd = sd["state_dict"]
    sd = {rename_key(k): v.float() for k, v in sd.items()}

    expected = set(EXPECTED_KEYS)
    for i in range(num_blocks):
        expected |= {f"encoder.encoders.{i}.{s}" for s in LAYER_SUFFIXES}
    missing = expected - set(sd)
    extra = set(sd) - expected
    assert not missing, f"missing keys: {sorted(missing)}"
    if extra:
        print(f"warning: dropping unexpected keys: {sorted(extra)}")
        sd = {k: v for k, v in sd.items() if k in expected}

    vocab = json.loads((src / "tokens.json").read_text())
    assert sd["embed.weight"].shape[0] == len(vocab), (
        f"embed rows {sd['embed.weight'].shape[0]} != vocab {len(vocab)}")

    out.mkdir(parents=True, exist_ok=True)
    save_file(sd, str(out / "model.safetensors"))

    config = {
        "model_type": "ct-transformer-punct",
        "vocab_size": len(vocab),
        "embed_dim": ec["input_size"],
        "attention_heads": ec["attention_heads"],
        "linear_units": ec["linear_units"],
        "num_blocks": num_blocks,
        "kernel_size": ec["kernel_size"],
        "sanm_shift": ec.get("sanm_shfit", ec.get("sanm_shift", 0)),  # yaml 里是 sanm_shfit(拼写错误,保留兼容)
        "punc_list": punc_list,
    }
    (out / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2))
    shutil.copy(src / "tokens.json", out / "tokens.json")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
