# surgVAE

[Paper and appendix](https://doi.org/10.1093/jamia/ocae316) · [Pretrained models](https://doi.org/10.6084/m9.figshare.26213066.v2) · [Quick start](#inference-and-examples) · [Inference in Colab](https://colab.research.google.com/github/ai4biomedicine/surgVAE/blob/main/examples/inference.ipynb) · [Interpretation in Colab](https://colab.research.google.com/github/ai4biomedicine/surgVAE/blob/main/examples/interpret.ipynb)

This repository contains code for the paper ***A Novel Generative Multi-Task Representation Learning Approach for Predicting Postoperative Complications in Cardiac Surgery Patients***, published in the *Journal of the American Medical Informatics Association* (JAMIA, 2025).

It includes the [surgVAE implementation](model.py) and [baseline models](baselines/).

## Overview of the framework

**surgVAE** (surgical variational autoencoder) is a unified generative multi-task model for predicting postoperative complications in cardiac surgery patients. Given a patient's preoperative electronic health record, six outcome-specific auxiliary predictors simultaneously estimate the risks of atrial fibrillation (AF), cardiac arrest, deep vein thrombosis or pulmonary embolism (DVT/PE), acute kidney injury (AKI), blood transfusion, and intraoperative cardiac events.

The [study population](https://pmc.ncbi.nlm.nih.gov/articles/PMC11833467/) included 89,246 surgeries, of which 6,502 were cardiac procedures. Cardiac arrest occurred in 0.40% of cardiac cases, leaving few positive examples for training a model on that outcome alone. Two aspects of surgVAE address this scarcity.

- **Cross-task representation learning** combines self-supervised reconstruction with supervised prediction. A shared [attention-based encoder](model.py) maps 663 preoperative features to a latent distribution. The decoder reconstructs the input from a sample drawn from this distribution, while the six auxiliary predictors use its mean and log variance directly. All six prediction losses update the shared encoder, allowing information learned from common outcomes to inform predictions for rarer ones.
- **Cross-cohort representation learning** lets surgVAE learn from non-cardiac surgeries while retaining patterns specific to cardiac surgery. In the **group-invariant** subspace, [training](train.py) minimizes maximum mean discrepancy (MMD) between the latent distributions of different surgical groups. In the **group-specific** subspace, a contrastive loss brings cases from the same group closer together and separates cases from different groups. A total correlation penalty encourages independence between the two subspaces.

At inference, surgVAE produces all six scores in one pass using only preoperative features. We use Integrated Gradients to rank the contributions of individual features to each prediction.

![surgVAE training across surgical cohorts and inference on cardiac surgery cases](https://github.com/user-attachments/assets/7adf3f35-971b-44c9-8208-170f5dc92098)

## Inference and examples

Run surgVAE on [12 synthetic samples](examples/inputs.csv) using Python 3.11 and a CPU.

```bash
python -m pip install -r requirements-inference.txt
python inference.py
```

The first run downloads the [pretrained fold 0 model](https://doi.org/10.6084/m9.figshare.26213066.v2) (about 870 MiB) and saves predictions for all six outcomes to `outputs/predictions.csv`.

After inference, run `python -m unittest discover -s tests -v` to check all 72 scores against the [reference predictions](examples/expected_fold0.csv).

![Six scores for synthetic sample 2 and its ten largest structured feature contributions to the AF score](examples/preview.png)

- The [inference notebook](examples/inference.ipynb) compares sample 2 (teal) with the other synthetic samples (gray). Its atrial fibrillation score is **0.635**.
- The [Integrated Gradients notebook](examples/interpret.ipynb) explains that score relative to an all-zero input. For sample 2, age and systolic blood pressure make the largest contributions in opposite directions.

See the [examples guide](examples/README.md) for input formats, other folds, evaluation with labels, and the Python API.

## Train & test settings

All methods use stratified 5-fold cross-validation. We stratified the cardiac surgery cohort by cardiac arrest, the rarest outcome, while keeping the other five outcomes approximately balanced across folds. In each split, four folds provide the cardiac training cases and the remaining fold serves as the cardiac-only test set.

1. **surgVAE and Multi-task DNN** are trained on both cardiac and non-cardiac surgery data. Each model is trained and tested **once** per fold for all six outcomes.

2. **Vanilla VAE, Factor VAE, and Beta TC VAE** are each pre-trained **once** per fold on both cardiac and non-cardiac surgery data. For each pre-trained encoder, we train and test **six separate multilayer perceptron classifiers**, one per outcome, using only cardiac surgery data.

   These three models share the same encoder and decoder architectures as surgVAE.

3. **MAML and Prototypical Network** are each pre-trained **once** per fold on non-cardiac surgery data. We then fine-tune and test each model **six times** on cardiac surgery data, once per outcome.

4. **Other ML baselines (XGBoost, DNN, LR, RF, GBM) and Clinical VAE** are trained on both cardiac and non-cardiac surgery data. We train and test each model **six times** per fold, once per outcome.

## Data availability

As described in the [paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC11833467/), Washington University’s Human Research Protection Office did not permit sharing patient-level data. The original [training](train.py) and [evaluation](test.py) scripts require those records and the study’s fold assignments.

The [example generator](examples/generate.py) creates all 12 synthetic inputs and [labels](examples/outcomes.csv) from a fixed seed without reading patient records. Each input follows the [663-feature schema](schema.py) with 163 structured fields and 500 placeholders for procedure-text features.

## Citations <a name="citations"></a>

If you use surgVAE in your research, please cite our paper.

```bibtex
@article{shen2025novel,
  title={A novel generative multi-task representation learning approach for predicting postoperative complications in cardiac surgery patients},
  author={Shen, Junbo and Xue, Bing and Kannampallil, Thomas and Lu, Chenyang and Abraham, Joanna},
  journal={Journal of the American Medical Informatics Association},
  volume={32},
  number={3},
  pages={459--469},
  year={2025},
  doi={10.1093/jamia/ocae316},
  publisher={Oxford University Press}
}
```
