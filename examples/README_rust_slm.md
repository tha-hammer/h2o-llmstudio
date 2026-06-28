# Rust SLM example

This example fine-tunes a small causal language model to continue Rust project
files. It does not train a model from scratch. Start with licensed Rust source
that you are allowed to use for training.

## 1. Prepare data

Run the prep script against one or more local Rust projects:

```bash
uv run python examples/prepare_rust_corpus.py \
  --input-dir /path/to/rust/projects \
  --output-dir examples/data_rust \
  --include-md
```

The script writes:

- `examples/data_rust/train.csv`
- `examples/data_rust/validation.csv`

The CSVs use the H2O LLM Studio causal-LM columns:

- `instruction`: file path plus Rust prefix
- `output`: the continuation to train on

## 2. Train

Use the Rust causal-LM config:

```bash
uv run python llm_studio/train.py -Y examples/example_rust_causal_lm.yaml
```

For multiple GPUs:

```bash
bash distributed_train.sh 2 -Y examples/example_rust_causal_lm.yaml
```

Training artifacts are written to `examples/output_rust_causal_lm`.

## 3. Try the model

After training:

```bash
uv run python llm_studio/prompt.py -e examples/output_rust_causal_lm
```

## Suggested first changes

- Keep `problem_type: text_causal_language_modeling` for Rust code completion.
- Keep `mask_prompt_labels: true` so loss is computed on the continuation, not
  the file prefix.
- Use `h2oai/h2o-danube3-500m-base` for a very small first run.
- Use a code-pretrained backbone such as `bigcode/starcoder2-3b` if you have
  enough VRAM and want stronger code behavior.
- Increase `tokenizer.max_length` only after confirming the run fits in memory.
