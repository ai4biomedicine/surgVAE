# surgVAE examples

Run all commands in this guide from the repository root with Python 3.11.

```bash
python -m pip install -r requirements-inference.txt
python inference.py
```

This runs a pretrained model on **12 synthetic samples** using CPU. The first run downloads fold 0 (about 870 MiB) from [Figshare](https://doi.org/10.6084/m9.figshare.26213066.v2) to `checkpoints/`. The script prints the first three rows and saves all six scores per sample to `outputs/predictions.csv`. Compare them with [the reference CSV](expected_fold0.csv).

![Sample 2 scores for six outcomes and its leading atrial fibrillation feature contributions](preview.png)

The teal dots mark sample 2. Gray dots show the other samples. The bars show how individual features contribute to sample 2’s atrial fibrillation score relative to a zero input.

## Explore the notebooks

| Walkthrough | Jupyter | Colab |
| --- | --- | --- |
| Compare all six outcomes in a heatmap and select a sample | [Prediction notebook](inference.ipynb) | [Open in Colab](https://colab.research.google.com/github/ai4biomedicine/surgVAE/blob/main/examples/inference.ipynb) |
| Explain one outcome with Integrated Gradients and rank features across samples | [Interpretation notebook](interpret.ipynb) | [Open in Colab](https://colab.research.google.com/github/ai4biomedicine/surgVAE/blob/main/examples/interpret.ipynb) |

Both notebooks include rendered results. To run them locally, install the notebook dependencies and launch JupyterLab.

```bash
python -m pip install -r requirements-notebook.txt
jupyter lab examples/
```

## Use your own inputs

```bash
python inference.py --input examples/inputs.csv --fold 0 --output outputs/scores.csv
python inference.py --input examples/inputs.csv --labels examples/outcomes.csv
```

- **Model** — Choose one fold from 0 to 4, or use `--checkpoint path/to/model_fold0.pickle` for a trusted local model. Use `--device cuda` for GPU inference.
- **Features** — Follow [inputs.csv](inputs.csv) and [schema.py](../schema.py). Supply 163 structured fields and 500 procedure-text (CBOW) features named `0` through `499`. The reader orders columns by name and applies `log(1 + x)` once. The 663 fields already exclude the extra column removed in the original scripts.
- **Labels** — [outcomes.csv](outcomes.csv) contains six binary columns in input row order. With `--labels`, the script reports AUROC and average precision per outcome. Single-class outcomes show `N/A`. Both files accept an optional leading `row_id` or unnamed index.
- **Scores** — Each head applies softmax to the first two logits and returns the positive-class score. The columns are `cardiac` (intraoperative cardiac events), `AF` (atrial fibrillation), `arrest` (cardiac arrest), `DVT_PE` (deep vein thrombosis or pulmonary embolism), `post_aki_status` (acute kidney injury) and `total_blood` (blood transfusion).

For Python workflows, `predict_csv` returns a pandas DataFrame.

```python
from inference import predict_csv

scores = predict_csv("examples/inputs.csv", fold=0)
print(scores[["AF", "post_aki_status"]].head())
```

## Tests and example data

```bash
python -m unittest discover -s tests -v
python -m examples.generate
```

Tests run offline. When fold 0 is cached, they also check all 72 predictions against the reference CSV. The [generator](generate.py) recreates the inputs and labels with a fixed seed. Its values, text features and labels are artificial. Metrics on these rows illustrate the evaluation code and have no clinical interpretation.
