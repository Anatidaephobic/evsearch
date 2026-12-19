"""Build a tiny random-weight EmbeddingGemma 2 checkpoint for PyTorch backend tests.

The checkpoint has the real file layout (config.json, safetensors, tokenizer,
processor_config.json) and the real special tokens, but a 60-word vocabulary
and toy tower sizes. Text hidden size stays 512 and the audio projection stays
1536 so the shipped language and audio probes load against it.
"""

from __future__ import annotations

import json
from pathlib import Path

_SPECIALS = [
    "<pad>", "<eos>", "<bos>", "<unk>", "<mask>",
    "<|image>", "<|image|>", "<image|>", "<|audio>", "<|audio|>", "<audio|>", "<|video|>",
]
_WORDS = (
    "the a an of to and in is it that cat dog photo picture song speech music video hello world "
    "search_query: search_document: title: none text: query: document: | : . , ? ! bom dia "
    "obrigado gato cão hola gracias perro un una el la"
).split()


def _tokenizer_files(out: Path) -> dict[str, int]:
    from tokenizers import Tokenizer, processors
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import WhitespaceSplit

    vocab = {tok: i for i, tok in enumerate(_SPECIALS + _WORDS)}
    tok = Tokenizer(WordLevel(vocab, unk_token="<unk>"))
    tok.pre_tokenizer = WhitespaceSplit()
    tok.add_special_tokens(_SPECIALS)
    tok.post_processor = processors.TemplateProcessing(
        single="<bos> $A", pair="<bos> $A $B", special_tokens=[("<bos>", vocab["<bos>"])],
    )
    tok.save(str(out / "tokenizer.json"))
    named = {
        "audio_token": "<|audio|>", "boa_token": "<|audio>", "boi_token": "<|image>",
        "eoa_token": "<audio|>", "eoi_token": "<image|>", "image_token": "<|image|>",
        "video_token": "<|video|>",
    }
    (out / "tokenizer_config.json").write_text(json.dumps({
        **named,
        "backend": "tokenizers",
        "bos_token": "<bos>",
        "eos_token": "<eos>",
        "pad_token": "<pad>",
        "unk_token": "<unk>",
        "mask_token": "<mask>",
        "extra_special_tokens": ["<|video|>"],
        "model_specific_special_tokens": named,
        "padding_side": "right",
        "processor_class": "EmbeddingGemma2Processor",
        "tokenizer_class": "TokenizersBackend",
    }, indent=2))
    return vocab


def build_tiny_checkpoint(out: Path, *, seed: int = 0) -> Path:
    import torch
    from transformers import EmbeddingGemma2Config, EmbeddingGemma2Model

    out.mkdir(parents=True, exist_ok=True)
    vocab = _tokenizer_files(out)
    config = EmbeddingGemma2Config(
        text_config={
            "vocab_size": len(vocab),
            "hidden_size": 512,
            "intermediate_size": 256,
            "num_hidden_layers": 4,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 32,
            "hidden_size_per_layer_input": 16,
            "embedding_dim": 768,
            "sliding_window": 8,
            "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
            "pad_token_id": vocab["<pad>"],
            "eos_token_id": vocab["<eos>"],
            "bos_token_id": vocab["<bos>"],
        },
        vision_config={
            "model_type": "gemma4_vision",
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "global_head_dim": 16,
            "patch_size": 16,
            "pooling_kernel_size": 3,
            "position_embedding_size": 1024,
            "default_output_length": 280,
            "rope_parameters": {"rope_theta": 100.0, "rope_type": "axial"},
            "standardize": False,
        },
        audio_config={
            "model_type": "gemma4_audio",
            "hidden_size": 64,
            "num_attention_heads": 2,
            "num_hidden_layers": 2,
            "subsampling_conv_channels": [128, 32],
            "output_proj_dims": 1536,
            "attention_chunk_size": 12,
            "attention_context_left": 13,
            "attention_context_right": 0,
            "conv_kernel_size": 5,
        },
        image_token_id=vocab["<|image|>"],
        video_token_id=vocab["<|video|>"],
        audio_token_id=vocab["<|audio|>"],
        boi_token_id=vocab["<|image>"],
        eoi_token_id=vocab["<image|>"],
        boa_token_id=vocab["<|audio>"],
        eoa_token_index=vocab["<audio|>"],
    )
    torch.manual_seed(seed)
    model = EmbeddingGemma2Model(config).eval()
    model.save_pretrained(out)

    (out / "processor_config.json").write_text(json.dumps({
        "audio_ms_per_token": 40,
        "audio_seq_length": 280,
        "image_seq_length": 280,
        "processor_class": "EmbeddingGemma2Processor",
        "feature_extractor": {
            "dither": 0.0, "feature_extractor_type": "Gemma4AudioFeatureExtractor", "feature_size": 128,
            "fft_length": 512, "fft_overdrive": False, "frame_length": 320, "hop_length": 160,
            "input_scale_factor": 1.0, "max_frequency": 8000.0, "mel_floor": 0.001, "min_frequency": 0.0,
            "padding_side": "right", "padding_value": 0.0, "per_bin_mean": None, "per_bin_stddev": None,
            "preemphasis": 0.0, "preemphasis_htk_flavor": True, "return_attention_mask": True,
            "sampling_rate": 16000,
        },
        "image_processor": {
            "do_convert_rgb": True, "do_normalize": False, "do_rescale": True, "do_resize": True,
            "image_mean": [0.0, 0.0, 0.0], "image_processor_type": "Gemma4ImageProcessor",
            "image_seq_length": 280, "image_std": [1.0, 1.0, 1.0], "max_soft_tokens": 280,
            "patch_size": 16, "pooling_kernel_size": 3, "resample": 3,
            "rescale_factor": 0.00392156862745098,
        },
        "video_processor": {
            "add_timestamps": False, "do_convert_rgb": True, "do_normalize": False, "do_rescale": True,
            "do_resize": True, "do_sample_frames": True, "fps": 1, "image_mean": [0.0, 0.0, 0.0],
            "image_std": [1.0, 1.0, 1.0], "max_frames": 32, "max_soft_tokens": 140,
            "overflow_strategy": "uniform", "patch_size": 16, "pooling_kernel_size": 3, "resample": 3,
            "rescale_factor": 0.00392156862745098, "return_metadata": False,
            "video_processor_type": "EmbeddingGemma2VideoProcessor",
        },
    }, indent=2))
    return out
