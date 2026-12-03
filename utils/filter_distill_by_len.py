"""Drop teacher-distill samples whose formatted token length exceeds a cap.

Counts tokens exactly as the training-time AlpacaStyleInstructionHandler does
(deepseek4 template, encode_multiturn with no cutoff). The NOPAD runtime keeps
samples <= seq-length and truncates longer ones (cutting the CoT answer), so
dropping at prep time is preferable to truncating at runtime.

CPU only. Example:
    python utils/filter_distill_by_len.py \
        --path data/.../base_distill.parquet \
        --save_path data/.../base_distill_filtered.parquet \
        --tokenizer-name-or-path models_ds/DeepSeek-V4-Flash-Base-bf16 \
        --max-length 2048
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
MSL = ROOT / "MindSpeed-LLM"
sys.path.insert(0, str(MSL))
TEMPLATES_JSON = str(MSL / "configs/finetune/templates.json")

from mindspeed_llm.tasks.preprocess.templates import get_model_template


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--path", required=True, help="input parquet (from convert_data2alpaca.py)")
    parser.add_argument("--save_path", required=True, help="filtered output parquet")
    parser.add_argument("--tokenizer-name-or-path", required=True)
    parser.add_argument("--prompt-type", default="deepseek4")
    parser.add_argument("--max-length", type=int, default=2048,
                        help="keep samples with formatted token length <= this")
    return parser.parse_args()


def text_or_empty(value):
    return "" if pd.isna(value) else str(value)


def main():
    args = parse_args()
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_name_or_path)
    template = get_model_template(args.prompt_type, TEMPLATES_JSON, False)

    df = pd.read_parquet(args.path)
    lengths = []
    for _, row in df.iterrows():
        content = "\n".join(
            x for x in (text_or_empty(row.get("instruction")), text_or_empty(row.get("input"))) if x
        )
        messages = [
            {"role": "user", "content": content},
            {"role": "assistant", "content": text_or_empty(row.get("output"))},
        ]
        pairs = template.encode_multiturn(
            tokenizer, messages, text_or_empty(row.get("text")), "", 1_000_000
        )
        length = sum(len(source) + len(target) for source, target in pairs)
        if template.efficient_eos:
            length += 1
        lengths.append(length)

    df = df.assign(_len=lengths)
    kept = df[df["_len"] <= args.max_length].drop(columns="_len")
    dropped = len(df) - len(kept)
    kept.to_parquet(args.save_path)
    print(
        f"kept {len(kept)} / {len(df)} samples (dropped {dropped} > {args.max_length} tokens); "
        f"max kept length {int(df['_len'][df['_len'] <= args.max_length].max())}; "
        f"saved to {args.save_path}"
    )


main()
