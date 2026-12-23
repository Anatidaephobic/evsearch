"""Tiny random-weight rerankers with the file layout of the two real ones, for weight-free tests."""

from __future__ import annotations

import json
from pathlib import Path

WORDS = (
    "judge whether the document meets requirements based on query and instruct provided note that answer "
    'can only be "yes" or "no". yes no given a web search retrieve relevant passages answer system user '
    "assistant cat dog fish bird sits runs swims flies on in mat park sea sky red blue <Instruct>: <Query>: "
    "<Document>:"
).split()
HIDDEN = 32


def _tokenizer(out: Path, specials: list[str], *, pad: str, extra: dict, cls_sep: bool = False) -> int:
    from tokenizers import Tokenizer, processors
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import WhitespaceSplit

    vocab = {tok: i for i, tok in enumerate(dict.fromkeys(specials + WORDS))}
    tok = Tokenizer(WordLevel(vocab, unk_token="<unk>"))
    tok.pre_tokenizer = WhitespaceSplit()
    tok.add_special_tokens(specials)
    if cls_sep:
        tok.post_processor = processors.TemplateProcessing(
            single="[CLS] $A [SEP]", pair="[CLS] $A [SEP] $B [SEP]",
            special_tokens=[("[CLS]", vocab["[CLS]"]), ("[SEP]", vocab["[SEP]"])],
        )
    tok.save(str(out / "tokenizer.json"))
    (out / "tokenizer_config.json").write_text(json.dumps({
        "backend": "tokenizers", "tokenizer_class": "TokenizersBackend", "pad_token": pad, "unk_token": "<unk>",
        "model_input_names": ["input_ids", "attention_mask"], **extra,
    }))
    return len(vocab)


def build_tiny_qwen_reranker(out: Path) -> Path:
    import torch
    from transformers import Qwen3Config, Qwen3ForCausalLM

    out.mkdir(parents=True, exist_ok=True)
    specials = ["<pad>", "<unk>", "<|im_start|>", "<|im_end|>", "<think>", "</think>"]
    size = _tokenizer(out, specials, pad="<pad>", extra={"eos_token": "<|im_end|>"})
    torch.manual_seed(0)
    Qwen3ForCausalLM(Qwen3Config(
        vocab_size=size, hidden_size=HIDDEN, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2,
        num_key_value_heads=1, head_dim=16, max_position_embeddings=4096, pad_token_id=0, initializer_range=0.3,
    )).save_pretrained(out)
    return out


def build_tiny_modernbert_reranker(out: Path) -> Path:
    import torch
    from safetensors.torch import save_file
    from torch import nn
    from transformers import ModernBertConfig, ModernBertModel

    out.mkdir(parents=True, exist_ok=True)
    size = _tokenizer(
        out, ["[PAD]", "<unk>", "[CLS]", "[SEP]"], pad="[PAD]",
        extra={"cls_token": "[CLS]", "sep_token": "[SEP]"}, cls_sep=True,
    )
    torch.manual_seed(0)
    ModernBertModel(ModernBertConfig(
        vocab_size=size, hidden_size=HIDDEN, intermediate_size=64, num_hidden_layers=3, num_attention_heads=2,
        max_position_embeddings=4096, pad_token_id=0, cls_token_id=2, sep_token_id=3, bos_token_id=None,
        eos_token_id=None, initializer_range=0.3, local_attention=16,
    )).save_pretrained(out)

    gelu = "torch.nn.modules.activation.GELU"
    identity = "torch.nn.modules.linear.Identity"
    modules = [
        ("", "sentence_transformers.base.modules.transformer.Transformer", None, None),
        ("1_Pooling", "sentence_transformers.sentence_transformer.modules.pooling.Pooling",
         {"pooling_mode": "cls"}, None),
        ("2_Dense", "sentence_transformers.base.modules.dense.Dense",
         {"in_features": HIDDEN, "out_features": HIDDEN, "bias": False, "activation_function": gelu},
         nn.Linear(HIDDEN, HIDDEN, bias=False)),
        ("3_LayerNorm", "sentence_transformers.sentence_transformer.modules.layer_norm.LayerNorm",
         {"dimension": HIDDEN}, nn.LayerNorm(HIDDEN)),
        ("4_Dense", "sentence_transformers.base.modules.dense.Dense",
         {"in_features": HIDDEN, "out_features": 1, "bias": True, "activation_function": identity},
         nn.Linear(HIDDEN, 1)),
    ]
    index = []
    for i, (folder, kind, config, layer) in enumerate(modules):
        index.append({"idx": i, "name": str(i), "path": folder, "type": kind})
        if config is not None:
            (out / folder).mkdir(exist_ok=True)
            (out / folder / "config.json").write_text(json.dumps(config))
        if layer is not None:
            prefix = "norm." if isinstance(layer, nn.LayerNorm) else "linear."
            save_file({prefix + k: v for k, v in layer.state_dict().items()}, out / folder / "model.safetensors")
    (out / "modules.json").write_text(json.dumps(index))
    return out
