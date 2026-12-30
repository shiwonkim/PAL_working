"""Rebuild the PathCap training *selection* CSVs consumed by ``QuiltCaptionDataset``.

PathCap (Sun et al., PathAsst) ships a single flat ``data.json`` -- 223,169
entries of ``{"img", "pmc_id", "figure_fn", "caption"}`` -- with **no train/val
split and no length filtering**. COCO and Flickr30k need nothing like this
(their splits come with the dataset: ``captions_{train,val}2014.json``,
``{train,val,test}.txt``), so this is a PathCap-only prep step, the pathology
counterpart of ``data/COCO/karpathy_test_ids.json``.

The output is the selection schema ``QuiltCaptionDataset`` loads verbatim --
one row per pair, ``image_path`` a BARE FILENAME (the directory comes from the
config's ``image_dir``)::

    image_path,caption,source
    19649485_gr8.jpg,"Microphotographies of histological cross-sections ...",pathcap

Two rules are applied, both recorded in the filename
(``pathcap_<split>_le<max_tokens>_seed<seed>.csv``):

1. **Length filter.** Captions longer than ``--max-tokens`` under the text
   backbone's tokenizer are dropped, so token-level training never truncates.
   Length is counted WITH special tokens (``[CLS]``/``[SEP]``) -- that is what
   the backbone actually consumes, and it is the rule that reproduces the
   tracked files (counting without them drops 1,265 captions, not 1,351).
   PathCap needs this because PubMed figure sub-captions run long (0.61% over
   128); for COCO the same filter is a no-op (1 caption in 414,113).
2. **Split.** ``--n-val`` pairs are held out with ``sklearn``'s
   ``train_test_split(..., random_state=<seed>)``, i.e. legacy
   ``RandomState(seed).permutation(n)`` with the first ``n_val`` indices as val.

Usage (the paper's pathology setting is the default)::

    python -m src.datasets.pathcap_selection --out-dir data/pathcap/selections
    python -m src.datasets.pathcap_selection --verify data/pathcap/selections

ENVIRONMENT: runs in the project env (``transformers``, ``pandas``,
``scikit-learn`` are all pinned in docker/requirements.txt). Only the tokenizer
is loaded, never the model, so this needs no GPU.

PROVENANCE / VERIFICATION STATUS: the original one-off builder was not kept, so
this module was reconstructed from ``data.json`` and the tracked selections.
VERIFIED on 2026-12-30 to rebuild both tracked files BYTE-FOR-BYTE with the
defaults below (``cmp`` clean; md5 f30920e71754… / dc29c2f57fc2…), reproducing
the paper's Appendix E.1 chain exactly:

    223,169 entries -> 1,351 captions over 128 tokens dropped -> 221,818
                    -> seed 42 -> train 220,318 / val 1,500

Also checked against ``data.json``: the selections are a strict subset of its
images, captions match verbatim (0 mismatches), and train/val are disjoint.
``pandas.DataFrame.sample(n=1500, random_state=42)`` picks the same val SET but
a different row ORDER, and ``numpy.random.default_rng(42)`` picks a different
set -- neither reproduces the files.
"""
import argparse
import json
from pathlib import Path

import pandas as pd
from loguru import logger
from sklearn.model_selection import train_test_split
from transformers import AutoTokenizer

# The pathology text backbone (configs/pal/uni_pubmedbert/token_k512_pathcap.yaml).
DEFAULT_TOKENIZER = "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext"
# Appendix E.1: <=128 tokens, 1,500 val pairs, seed 42.
DEFAULT_MAX_TOKENS = 128
DEFAULT_N_VAL = 1500
DEFAULT_SEED = 42


def selection_filename(split: str, max_tokens: int, seed: int) -> str:
    """``pathcap_train_le128_seed42.csv`` and friends."""
    return f"pathcap_{split}_le{max_tokens}_seed{seed}.csv"


def load_pathcap(data_json) -> pd.DataFrame:
    """``data.json`` -> the selection schema, in file order (no filtering)."""
    with open(data_json) as f:
        entries = json.load(f)
    df = pd.DataFrame(
        {
            "image_path": [e["img"] for e in entries],
            "caption": [e["caption"] for e in entries],
            "source": "pathcap",
        }
    )
    logger.info(f"PathCap: {len(df)} entries from {data_json}")
    return df


def filter_by_token_length(
    df: pd.DataFrame,
    tokenizer_name: str = DEFAULT_TOKENIZER,
    max_tokens: int = DEFAULT_MAX_TOKENS,
) -> pd.DataFrame:
    """Drop rows whose caption exceeds ``max_tokens`` WITH special tokens.

    Row order is preserved, which the byte-exact rebuild depends on: the split
    below permutes positions, not image ids.
    """
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    lengths = [
        len(ids)
        for ids in tokenizer(
            df["caption"].tolist(), add_special_tokens=True, truncation=False
        )["input_ids"]
    ]
    keep = pd.Series(lengths, index=df.index) <= max_tokens
    kept = df[keep].reset_index(drop=True)
    n_dropped = len(df) - len(kept)
    logger.info(
        f"length filter (<={max_tokens} tokens, {tokenizer_name}): "
        f"dropped {n_dropped} ({n_dropped / len(df):.2%}) -> {len(kept)} pairs"
    )
    return kept


def split_train_val(
    df: pd.DataFrame, n_val: int = DEFAULT_N_VAL, seed: int = DEFAULT_SEED
):
    """Hold out ``n_val`` pairs. Equivalent to taking the first ``n_val``
    indices of ``numpy.random.RandomState(seed).permutation(len(df))`` as val
    and the rest as train (verified identical), which is what sklearn does."""
    train, val = train_test_split(df, test_size=n_val, random_state=seed)
    logger.info(f"split (seed {seed}): train {len(train)} / val {len(val)}")
    return train, val


def build_selection(
    data_json="data/pathcap/data.json",
    tokenizer_name: str = DEFAULT_TOKENIZER,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    n_val: int = DEFAULT_N_VAL,
    seed: int = DEFAULT_SEED,
):
    """``data.json`` -> ``(train_df, val_df)``. Pure; writes nothing."""
    df = load_pathcap(data_json)
    kept = filter_by_token_length(df, tokenizer_name, max_tokens)
    return split_train_val(kept, n_val=n_val, seed=seed)


def write_selection(train, val, out_dir, max_tokens, seed):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for split, frame in (("train", train), ("val", val)):
        path = out / selection_filename(split, max_tokens, seed)
        frame.to_csv(path, index=False)
        print(f"wrote {len(frame)} pairs -> {path}")


def verify_selection(train, val, ref_dir, max_tokens, seed) -> bool:
    """Compare a freshly built selection against CSVs already on disk.

    The comparison is on the serialised bytes, not just the pair set, so a
    row-order difference (what ``DataFrame.sample`` would give) fails too.
    """
    ref = Path(ref_dir)
    ok = True
    for split, frame in (("train", train), ("val", val)):
        path = ref / selection_filename(split, max_tokens, seed)
        if not path.exists():
            print(f"MISSING  {path}")
            ok = False
            continue
        same = frame.to_csv(index=False) == path.read_text()
        print(f"{'MATCH   ' if same else 'DIFFER  '} {path} ({len(frame)} pairs)")
        ok = ok and same
    return ok


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--data-json", default="data/pathcap/data.json")
    p.add_argument(
        "--out-dir",
        default="data/pathcap/selections",
        help="where to write the selection CSVs (ignored with --verify)",
    )
    p.add_argument(
        "--verify",
        metavar="DIR",
        default=None,
        help="compare against the CSVs in DIR instead of writing; "
        "exits non-zero on any difference",
    )
    p.add_argument("--tokenizer", default=DEFAULT_TOKENIZER)
    p.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    p.add_argument("--n-val", type=int, default=DEFAULT_N_VAL)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = p.parse_args()

    train, val = build_selection(
        data_json=args.data_json,
        tokenizer_name=args.tokenizer,
        max_tokens=args.max_tokens,
        n_val=args.n_val,
        seed=args.seed,
    )
    if args.verify:
        raise SystemExit(
            0 if verify_selection(train, val, args.verify, args.max_tokens, args.seed)
            else 1
        )
    write_selection(train, val, args.out_dir, args.max_tokens, args.seed)


if __name__ == "__main__":
    main()
