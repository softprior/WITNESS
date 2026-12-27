# Train and evaluate WITNESS

Run the commands from the repository root with Python 3.11 or newer.
Use a PyTorch build for your device. The 7B recipes use BF16 and FlashAttention 2
on a single GPU. Install FlashAttention 2 for your CUDA and PyTorch versions.

```sh
python -m pip install -e '.[text,data]'
```

## Models

Choose a model. Qwen uses the language decoder of Qwen2.5-Omni-7B for text
and the same checkpoint for audiovisual inputs. Keep `spk_dict.pt` with the model.
The downloader verifies each file against [the pinned revisions and hashes](assets/models.lock.json).

```sh
python -m data_tools.fetch_assets --lock assets/models.lock.json \
  --asset qwen_omni_7b --root models/Qwen2.5-Omni-7B
python -m data_tools.fetch_assets --lock assets/models.lock.json \
  --asset olmo2_7b --root models/OLMo-2-1124-7B-Instruct
```

## Prepare the text data

Place the official splits directly in `datasets/raw_text`.

| Source | Local files |
| --- | --- |
| [SQuAD 2.0](https://rajpurkar.github.io/SQuAD-explorer/) | Rename the train and dev files to `squad_train_v2.0.json` and `squad_dev_v2.0.json` |
| [HotpotQA](https://hotpotqa.github.io/) | `hotpot_train_v1.1.json` and `hotpot_dev_distractor_v1.json` |

```sh
python -m data_tools.build_text paired --raw-dir datasets/raw_text --destination datasets/text
```

Alternatively, use all HotpotQA distractor Parquet shards with filenames starting
with `hotpot_train` and `hotpot_validation` for the two splits.

Check `TEXT-DATASET-MANIFEST.json` for 1,600 training pairs per source, 500 removal
pairs per source and 2,000 natural SQuAD examples. Both overlap counts should be zero.
For a three-update trial on Qwen, run

```sh
python -m recipes.text.train train --config configs/quickstart/text_7b_lora.json
```

For Table 1, add the following files under `datasets/raw_external` before evaluation.
Each benchmark can also be built separately.

| Source | Relative path | Items |
| --- | --- | ---: |
| CoQA validation | `coqa/data/validation-00000-of-00001.parquet` | 661 |
| QASPER | `qasper_raw/qasper-dev-v0.3.json` and `qasper_raw/qasper-test-v0.3.json` | 640 |
| MuSiQue-Full | `musique/musique_full_v1.0_dev.jsonl` | 2,000 |

```sh
python -m data_tools.build_text external --raw-dir datasets/raw_external --destination datasets/text
```

Compare the counts and hashes in `EXTERNAL-TEXT-MANIFEST.json` across runs.

## Text comparisons

Use the same model and data for each comparison. The text presets use seed 42,
LoRA rank 32 and alpha 64. Two epochs take 200 updates in total, with 64 views
per update. Set `--micro-batch-pairs` to a divisor of 32 that fits your device.

| Table 1 | Option | Training |
| --- | --- | --- |
| Base | `--adapter-dir ''` at evaluation | No update |
| Native SFT | `--arm native-sft` | Cross entropy on independently shuffled views |
| SyncCE | `--arm syncce` | Cross entropy on the same paired batches as WITNESS |
| Paired-DPO | `--arm paired-dpo` | Compare the margin gap with the adapter disabled as reference, β = 0.1 |
| GRPO-Abstain | `--arm grpo-abstain` | Four completions per view, KL weight 0.04 |
| WITNESS | `--arm witness` | Conditional answer loss and a pooled margin loss |

Choose one training objective. For OLMo, set `model=models/OLMo-2-1124-7B-Instruct`
and `preset=configs/text/lora_olmo_7b.json` before running the commands.

```sh
model=models/Qwen2.5-Omni-7B
preset=configs/text/lora_7b.json
arm=witness
run="runs/text/$(basename "$model")/$arm"

python -m recipes.text.train train --config "$preset" --base-model "$model" \
  --arm "$arm" --output-dir "$run"
python -m recipes.text.train eval --config configs/evaluation/text.json \
  --base-model "$model" --label "$arm" --adapter-dir "$run/global_step_200" \
  --output-dir "$run/eval"
```

To evaluate the untrained base checkpoint, use the same `model` value.

```sh
python -m recipes.text.train eval --config configs/evaluation/text.json \
  --base-model "$model" --label Base --adapter-dir '' \
  --output-dir "runs/text/$(basename "$model")/base/eval"
```

For shorter runs use the checkpoint named by `adapter_dir` in `COMPLETE.json`,
relative to the training directory. Native SFT follows `--epochs`. The paired
objectives also accept `--max-steps`. Use a fresh output directory for each run.

Read the `benchmarks` entries of `EVAL-COMPLETE.json`. Use `auroc.auroc` for AUC,
`calibrated_split_half.fpr_10pct.test_abstain_tpr_mean` for TPR at 10% FPR,
`raw_pos_f1` for Ans-F1 and `raw_pos_false_abstain_rate` for false abstention.
Multiply rates and F1 by 100 for percentages. The calibration uses 200 grouped splits.

### Mechanism ablations

For Table 4, keep the Qwen training recipe and change `--arm` to `within-only`,
`row-dpo`, `ti-fisher` or `ce-witness`. Compare with Base, SyncCE, Paired-DPO
and WITNESS. Use `eval_squad_removal`, `eval_hotpot_removal` and `eval_natural_squad2`.
On paired inputs, `sd_b` is the population standard deviation of the midpoint
between each question's two margins.

## Audiovisual comparison

Install the AV extras and follow the [AV data guide](packages/av_data/README.md)
to prepare FineVideo and the evaluation manifests. Supply the FineVideo questions
and windows and the Daily-Unk item and window selections separately. Use the same training examples for SyncCE and WITNESS.
Evaluate both adapters and Base on identical items. The training
recipe uses eight families and two global examples per update for four epochs.
The number of updates depends on the number of families.

```sh
python -m pip install -e '.[av]' -e 'packages/av_data[media]'
python -m recipes.av.train --config configs/av/witness_7b.yaml \
  --arm witness --suite-dir data/av-suite --output-dir runs/av/witness
```

Use `--arm syncce` and a separate directory for SyncCE. Pass the checkpoint
in `COMPLETE.json` under `export.adapter` to the [AV evaluator](packages/av_data/README.md#evaluation).
Omit the adapter for Base. The guide maps model predictions to the metrics in Table 2.
