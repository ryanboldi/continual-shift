import torch
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]


def load_base_model(
    model_name: str = "Qwen/Qwen3-0.6B-Base",
    dtype=torch.bfloat16,
    device: str = "cuda",
):
    """Loads Qwen/Qwen3-0.6B-Base in bfloat16 on CUDA. Returns (model, tokenizer).

    Sets tokenizer.pad_token = tokenizer.eos_token if pad is missing.
    Uses AutoModelForCausalLM with torch_dtype=torch.bfloat16, device_map='cuda'.
    """
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # transformers 5.x renamed `torch_dtype` -> `dtype`; the old kwarg still works
    # but emits a deprecation warning. Use the new name for clean output.
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=dtype,
        device_map=device,
    )
    model.eval()
    return model, tokenizer


def attach_lora(model, rank: int = 16, alpha: int = 32, dropout: float = 0.0):
    """Apply peft.LoraConfig (TaskType.CAUSAL_LM) targeting q/k/v/o + gate/up/down,
    return the wrapped PeftModel. Prints model.print_trainable_parameters().
    """
    config = LoraConfig(
        r=rank,
        lora_alpha=alpha,
        lora_dropout=dropout,
        bias="none",
        target_modules=TARGET_MODULES,
        task_type=TaskType.CAUSAL_LM,
    )
    peft_model = get_peft_model(model, config)
    peft_model.print_trainable_parameters()
    return peft_model


def load_with_round1_adapter(
    adapter_dir: str = "checkpoints/round1",
    model_name: str = "Qwen/Qwen3-0.6B-Base",
    dtype=torch.bfloat16,
    device: str = "cuda",
):
    """Load base model, then PeftModel.from_pretrained(model, adapter_dir).
    Returns (peft_model, tokenizer). Sets model.eval().
    """
    base, tokenizer = load_base_model(model_name=model_name, dtype=dtype, device=device)
    peft_model = PeftModel.from_pretrained(base, adapter_dir)
    peft_model.eval()
    return peft_model, tokenizer
