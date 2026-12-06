import re
import subprocess
import sys
from pathlib import Path

import pytest
from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pipelines.prune_inkling2_oo_2gb import (
    _CODING_TASKS,
    RemappedTokenizer,
    build_coding_vocab_keep_ids,
)

OO_DIR = Path("/data/prime_quant_models/inkling2_oo_2gb")
PRIMEBIN_PATH = OO_DIR / "inkling2_mini_oo_48e.primebin"
SRC_MODEL_DIR = "/data/prime_quant_models/Inkling-2-Mini"


def test_coding_vocab_roundtrip_and_size():
    data = build_coding_vocab_keep_ids(SRC_MODEL_DIR, 49152)
    assert len(data["keep_ids"]) == 49152
    assert len(set(data["keep_ids"])) == 49152
    assert max(data["keep_ids"]) < 200058

    base_tok = AutoTokenizer.from_pretrained(SRC_MODEL_DIR)
    rtok = RemappedTokenizer(base_tok, data["keep_ids"])
    sample = "uint32_t crc32_ieee(const uint8_t *p, size_t n) { return ~0u; }\n# QEMU 4GB VM\n"
    new_ids = rtok.encode(sample)
    decoded = rtok.decode(new_ids)
    assert decoded == sample

    for task in _CODING_TASKS:
        msgs = [{"role": "user", "content": task["prompt"]}]
        orig = base_tok.apply_chat_template(
            msgs, tokenize=True, add_generation_prompt=True, reasoning_effort="none", return_dict=True
        )["input_ids"]
        assert all(int(tid) in rtok.old_to_new for tid in orig), f"Unmapped chat token in {task['name']}"


@pytest.mark.skipif(not PRIMEBIN_PATH.exists(), reason="Run prune_inkling2_oo_2gb.py first to build .primebin")
def test_oo_primebin_size_and_c99_loader_execution(tmp_path):
    exe = tmp_path / "test_oo_loader"
    subprocess.run(
        [
            "gcc",
            "-O3",
            "-march=native",
            "-std=c99",
            "-Wall",
            "-Wextra",
            f"-I{REPO_ROOT / 'kernels'}",
            str(REPO_ROOT / "kernels" / "test_oo_loader.c"),
            "-lm",
            "-o",
            str(exe),
        ],
        check=True,
    )
    res = subprocess.run([str(exe), str(PRIMEBIN_PATH)], capture_output=True, text=True, check=True)
    assert "[OO-C99] Mounted" in res.stdout
    assert "P2_G32 Expert" in res.stdout
    m = re.search(r"total_ram=([0-9.]+) MB", res.stdout)
    assert m is not None, res.stdout
    total_ram_mb = float(m.group(1))
    assert total_ram_mb <= 1900.0, f"Exceeded 1900 MB QEMU RAM ceiling: {total_ram_mb:.2f} MB"
