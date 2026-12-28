# WITNESS

**[Evidence Grounding Without the Global Caution Shortcut](https://arxiv.org/abs/2612.37616)**

WITNESS trains models to abstain when the evidence needed to answer is missing.

[![The Paris train leaves at 08:15. This choice stays first as Unknown rises from 10% to 40%. Open the still figure.](assets/figures/timetable.gif)](assets/figures/mechanism.svg)

Suppose the probability of **Unknown** rises from 10% to 40%. The model still picks **08:15**.

<details>
<summary>What changes if we hide the departure time?</summary>

![Only the departure time changes. The same model should answer 08:15 when shown the time and Unknown when it is hidden.](assets/figures/method.svg)

The arrival time alone cannot tell us when the train left. WITNESS rewards
**08:15** when the departure is shown and a higher abstention score when it is hidden.
At inference the model needs only one input.

</details>

<details>
<summary>How do the five choices give one abstention score?</summary>

At the first answer token, we compare the probability of **Unknown** with the
four times combined. Each choice has a one-token label. In the first column,
the log odds are ln(0.10 ÷ 0.90) ≈ -2.20. No extra classifier is needed.

![Global caution preserves a gap of 0.81 nats. One possible outcome widens it to 2.60.](assets/figures/gap.svg)

Suppose **Unknown** rises from 10% to 40% with the time shown and from 20% to 60%
with it hidden. Both odds grow sixfold, so both scores gain ln(6). Their gap stays
at 0.81. WITNESS rewards a larger gap within and across questions.

The example uses hypothetical probabilities and unrounded scores.
The 2.60 gap is one possible outcome.

</details>

## Results

<details>
<summary>How does WITNESS compare with SyncCE (cross-entropy on the same batches)?</summary>

WITNESS minus SyncCE in AUROC points. Mean ± sample SD across three paired seeds.

![Text and audiovisual results on one scale. Both text models score lower on SQuAD 2.0.](assets/figures/results.svg)

</details>

[Reproduction guide](REPRODUCING.md)

## Quickstart

Use Python 3.11 or later and PyTorch 2.7 or later. For CUDA, install the
[PyTorch build for your device](https://pytorch.org/get-started/locally/) first.

### PyTorch library

Install [`witness-torch`](https://pypi.org/project/witness-torch/) and import it as `witness`.

```sh
python -m pip install witness-torch
python -c "import witness; print(witness.TwoPassWitnessStep)"
```

### Training recipes

The recipes and data tools live in this repository. From the repository root, run

```sh
python -m pip install -e .
python -m recipes.quickstart --device cpu
```

This runs three synthetic PyTorch updates without downloading a model.
Use `--device cuda:0` for one GPU. To compare gradients and updates with a
retained computation graph, run `python -m recipes.verify_step --device cpu`.

[Run the text recipe on public data](REPRODUCING.md#prepare-the-text-data) to
build pairs, train an adapter and evaluate it on held-out questions.

## Add WITNESS to a training loop

```python
from witness import TwoPassWitnessStep

optimizer.zero_grad(set_to_none=True)
report = TwoPassWitnessStep().backward(microbatches, forward=forward, pool_loss=pool_loss)
torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
optimizer.step()
```

`forward` returns flat margins and a scalar answer loss normalized over the **whole step**.
`pool_loss` receives all margins in order. Pair them before calling `witness_pool_loss`.
The second pass replays one microbatch at a time.

Keep the model state fixed between passes. The pool callback must be deterministic.
Call the optimizer once after replay.

[Working adapter](recipes/quickstart.py) · [PyTorch core](src/witness/)

<details>
<summary>Training and evaluation</summary>

- [Text](recipes/text/) · [Audiovisual](recipes/av/) · [AV data](packages/av_data/)
- [Configurations](configs/) · [Data tools](data_tools/) · [Model revisions](assets/models.lock.json)
- [Tests](tests/) · [Reproduction guide](REPRODUCING.md)

</details>

**License**

Permissive terms based on Apache 2.0, with an exclusion for Anthropic and Claude.

[SoftPrior License 1.0](LICENSE) applies to this code. Separately distributed weights, datasets and media retain their upstream licenses.
