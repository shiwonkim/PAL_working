import torch
from loguru import logger
from transformers import AutoConfig, AutoModel, AutoTokenizer, BitsAndBytesConfig


def auto_determine_dtype(debug: bool = False):
    """Automatic dtype setting. override this if you want to force a specific dtype."""
    compute_dtype = torch.bfloat16 if check_bfloat16_support() else torch.float32
    torch_dtype = torch.bfloat16 if check_bfloat16_support() else torch.float32
    if debug:
        logger.debug(f"compute_dtype:\t{compute_dtype}")
        logger.debug(f"torch_dtype:\t{torch_dtype}")
    return compute_dtype, torch_dtype


def check_bfloat16_support():
    """Check if cuda driver/device supports bfloat16 computation."""
    if torch.cuda.is_available():
        current_device = torch.cuda.current_device()
        compute_capability = torch.cuda.get_device_capability(current_device)
        if compute_capability[0] >= 7:  # Check if device supports bfloat16
            return True
        else:
            return False
    else:
        return None


def load_llm(llm_model_path, qlora=False, force_download=False, from_init=False):
    """Load huggingface language model."""
    compute_dtype, torch_dtype = auto_determine_dtype()

    # Gemma3 multimodal (e.g. MedGemma): AutoModel would load the full image-text model;
    # we only want the LANGUAGE tower as a text encoder (anchors live in its hidden space,
    # vision tower unused). Lazy import so non-gemma3 paths / older transformers are untouched.
    # Requires transformers >= 4.50 (the medgemma conda env); base env never hits this branch.
    if "medgemma" in llm_model_path.lower() or "gemma-3" in llm_model_path.lower():
        from transformers import AutoModelForImageTextToText

        device = "cuda" if torch.cuda.is_available() else "cpu"
        full = AutoModelForImageTextToText.from_pretrained(
            llm_model_path,
            torch_dtype=torch_dtype,
            cache_dir="HuggingFaceCache/",
            attn_implementation="eager",
            output_hidden_states=True,
        )
        lm = full.language_model  # Gemma3TextModel
        lm.config.output_hidden_states = True  # pipeline reads out["hidden_states"]
        return lm.to(device).eval()

    quantization_config = None
    if qlora:
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            llm_int8_threshold=6.0,
            llm_int8_has_fp16_weight=False,
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
        )

    if from_init:
        config = AutoConfig.from_pretrained(
            llm_model_path,
            device_map="auto",
            quantization_config=quantization_config,
            torch_dtype=torch_dtype,
            force_download=force_download,
            return_dict_in_generate=True,
            output_hidden_states=True,
            cache_dir="HuggingFaceCache/",
            trust_remote_code=True,
        )
        language_model = AutoModel.from_config(config)
        language_model = language_model.to(torch_dtype)
        language_model = language_model.to(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        language_model = language_model.eval()
    else:
        load_kwargs = dict(
            quantization_config=quantization_config,
            torch_dtype=torch_dtype,
            force_download=force_download,
            return_dict_in_generate=True,
            output_hidden_states=True,
            cache_dir="HuggingFaceCache/",
            trust_remote_code=True,
            attn_implementation="eager",
        )
        try:
            language_model = AutoModel.from_pretrained(
                llm_model_path, device_map="auto", **load_kwargs,
            ).eval()
        except ValueError:
            device = "cuda" if torch.cuda.is_available() else "cpu"
            language_model = AutoModel.from_pretrained(
                llm_model_path, **load_kwargs,
            ).to(device).eval()

    return language_model


def load_tokenizer(llm_model_path):
    """Set up tokenizer. if your tokenizer needs special settings edit here."""
    tokenizer = AutoTokenizer.from_pretrained(
        llm_model_path,
        cache_dir="HuggingFaceCache/",
    )

    if "huggyllama" in llm_model_path:
        tokenizer.pad_token = "[PAD]"
    else:
        # pass
        # tokenizer.add_special_tokens({"pad_token":"<pad>"})
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token

    tokenizer.padding_side = "left"
    return tokenizer
