import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
import tempfile

_SERVING_DIRS = []

PROBES = ("Hello world.\nAnswer: B", "Café — 2 + 2 = 4.",
          "<think>Check the options.\n</think>\nAnswer: C")


def _chat_ids(value):

    if isinstance(value, Mapping):
        value = value["input_ids"]
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, (list, tuple)) and len(value) == 1 and isinstance(value[0], (list, tuple)):
        value = value[0]
    if not isinstance(value, (list, tuple)) or any(type(v) is not int for v in value):
        raise ValueError(f"Unexpected chat token-ID container: {type(value).__name__}")
    return list(value)


def verify_tokenizer(tokenizer, reference):

    from tokenizers import Tokenizer
    reference = Path(reference)
    backend = Tokenizer.from_file(str(reference / "tokenizer.json"))
    for text in PROBES:
        plain = backend.encode(text, add_special_tokens=False).ids
        if backend.decode(plain, skip_special_tokens=False) != text:
            raise ValueError(f"Serialized tokenizer loses text: {reference}")
        for special in (False, True):
            expected = backend.encode(text, add_special_tokens=special).ids
            actual = tokenizer.encode(text, add_special_tokens=special)
            if actual != expected:
                raise ValueError(f"Tokenizer changes input IDs: {reference}; special={special}")
        if tokenizer.decode(plain, skip_special_tokens=False,
                            clean_up_tokenization_spaces=False) != text:
            raise ValueError(f"Tokenizer changes decoded text: {reference}")
    messages = [{"role": "user", "content": PROBES[0]}]
    rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    chat_result = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
    actual = _chat_ids(chat_result)
    expected = backend.encode(rendered, add_special_tokens=False).ids
    if actual != expected:
        mismatch = next((i for i, (a, b) in enumerate(zip(actual, expected)) if a != b),
                        min(len(actual), len(expected)))
        raise ValueError(f"Chat token IDs differ: {reference}; container={type(chat_result).__name__}; "
                         f"lengths={len(actual)}/{len(expected)}; first_mismatch={mismatch}; "
                         f"actual={actual[max(0, mismatch-3):mismatch+4]}; "
                         f"expected={expected[max(0, mismatch-3):mismatch+4]}")
    return {"tokenizer_sha256": hashlib.sha256((reference / "tokenizer.json").read_bytes()).hexdigest(),
            "chat_template_sha256": hashlib.sha256(
                json.dumps(tokenizer.chat_template, sort_keys=True).encode()).hexdigest(),
            "class": type(tokenizer).__name__, "chat_return_type": type(chat_result).__name__,
            "chat_ids_checked": len(actual), "verified": True}


def load_verified_tokenizer(path):

    from transformers import AutoTokenizer, PreTrainedTokenizerFast
    path = Path(path)
    data = json.loads((path / "tokenizer.json").read_text())
    byte_level = '"ByteLevel"' in json.dumps(data.get("decoder"))
    cls = PreTrainedTokenizerFast if byte_level else AutoTokenizer
    tokenizer = cls.from_pretrained(path, local_files_only=True)
    verify_tokenizer(tokenizer, path)
    return tokenizer


def export_verified_tokenizer(tokenizer, target, reference):

    from transformers import AutoTokenizer
    target = Path(target)
    tokenizer.save_pretrained(target)
    reloaded = AutoTokenizer.from_pretrained(target, local_files_only=True)
    report = verify_tokenizer(reloaded, reference)
    if reloaded.chat_template != tokenizer.chat_template:
        raise ValueError("Tokenizer export changed the chat template")
    if reloaded.special_tokens_map != tokenizer.special_tokens_map:
        raise ValueError("Tokenizer export changed special-token roles")
    report["export_sha256"] = hashlib.sha256((target / "tokenizer.json").read_bytes()).hexdigest()
    return report


def serving_tokenizer(model):

    path = Path(model)
    config = path / "config.json"
    if not config.is_file() or json.loads(config.read_text()).get("model_type") != "llama":
        return None
    tokenizer = load_verified_tokenizer(path)
    directory = tempfile.TemporaryDirectory(prefix="verified-serving-tokenizer-")
    export_verified_tokenizer(tokenizer, directory.name, path)
    _SERVING_DIRS.append(directory)
    return directory.name


def serving_fingerprint(model):

    path = Path(model)
    config = path / "config.json"
    if not config.is_file() or json.loads(config.read_text()).get("model_type") != "llama":
        return None
    names = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "chat_template.jinja")
    return {"protocol": "verified-serialized-tokenizer-v1", "files": {
        name: hashlib.sha256((path / name).read_bytes()).hexdigest()
        for name in names if (path / name).is_file()}}
