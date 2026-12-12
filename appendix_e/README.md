# Appendix E: exploratory CNN and feature-fusion experiments

Code and retained results for Appendix E only. These are the short ResNet9-style
experiments, separate from the main method and the VICReg ensemble in Appendix C.

## What is included

- `train_resnet_ssl.py`: the CNN, three-view augmentation, LeJEPA-style and VICReg
  objectives, corresponding-location patch loss, training, and ONNX export.
- `common.py`: only the image loading, normalization, split, ONNX inference and
  export helpers needed by these experiments.
- `compare_resnet_fusion.py`: frozen ViT and CNN features, direct concatenation,
  and standardization/PCA fitted on the probe-fitting images only. It imports the
  challenge's `Ridge` from the evaluator path supplied by the caller.
- `results/appendix_e.json`: recorded counts and paired changes from the saved
  evaluation reports, restricted to the comparisons in Appendix E.
- `results/*-training.json`: the three retained VICReg training logs and settings,
  with machine-specific input/output paths removed. The LeJEPA-style training log
  was not retained; its checkpoint, export and evaluation records were retained.
- `provenance.json`: data/model hashes, source-script hashes and log availability.
- `check_results.py`: compare a fresh evaluation report with the recorded results.

The training and fusion implementations were extracted from the original scripts.
Imports now use `common.py`; the export helper retains only its image path; the
fusion report omits the whole supplied encoder comparison not reported in Appendix E.
The CNN training calculations, split, PCA and ridge calculations are unchanged.

## Inputs and setup

Run commands below from the repository root. Use Python 3.11:

```sh
python -m venv .venv-appendix-e
source .venv-appendix-e/bin/activate
python -m pip install -r appendix_e/requirements.txt
```

You need the official 7,500-image `train.parquet` and the originally supplied
`model-adapted-atto.onnx`. Their SHA-256 hashes are recorded in `provenance.json`.
The supplied encoder's first 384 coordinates are used as the frozen ViT features.
Neither the dataset nor model weights are included in this code addition. The
supplied encoder is a required external artifact for reproducing the fusion
comparison; it cannot be reconstructed by these CNN training scripts. Do not
substitute the main paper's final encoder or the repository's example model.

Set these paths to your local copies:

```sh
DATA=/path/to/train.parquet
SUPPLIED_ENCODER=/path/to/model-adapted-atto.onnx
EVALUATOR="$PWD/evaluate.py"
mkdir -p appendix_e_runs
```

The frozen split (NumPy seed 2952) has 474 probe-fitting, 138 development and
138 reserve labeled images. CNN training uses the 6,750 unlabeled images and
474 probe-fitting images without their labels, for 7,224 images total. The
reserve images are not evaluated here. Exclusion from training is established
for the new CNNs, not for the separately supplied ViT.

## Train the four CNNs

The original runs used the Mac's MPS device. Use `--device cpu` or `--device cuda`
where appropriate. Repeated training or a different backend need not produce
bit-identical weights or the recorded counts. Each output directory must be new.

```sh
python appendix_e/train_resnet_ssl.py lejepa --data "$DATA" --evaluator "$EVALUATOR" --out appendix_e_runs/resnet9-lejepa-30e --epochs 30 --batch 96 --width 32 --directions 256 --resolution 64 --seed 0 --device mps
python appendix_e/train_resnet_ssl.py vicreg --data "$DATA" --evaluator "$EVALUATOR" --out appendix_e_runs/resnet9-vicreg-30e --epochs 30 --batch 96 --width 32 --resolution 64 --seed 0 --device mps
python appendix_e/train_resnet_ssl.py vicreg --data "$DATA" --evaluator "$EVALUATOR" --out appendix_e_runs/resnet9-vicreg-96-global-30e --epochs 30 --batch 96 --width 32 --resolution 96 --seed 0 --device mps
python appendix_e/train_resnet_ssl.py vicreg --data "$DATA" --evaluator "$EVALUATOR" --out appendix_e_runs/resnet9-vicreg-96-patch-30e --epochs 30 --batch 96 --width 32 --resolution 96 --patch-weight 0.25 --seed 0 --device mps
```

Each run writes its final checkpoint, 512 active features zero-padded to 1,024 in
`model.onnx`, the local feature cache and a training log. The 128-dimensional
training projection head is discarded at inference. AdamW uses learning rate
0.0018 and weight decay 0.05. Development checks occur at epochs 1, 3, 10, 20 and 30;
the exported model is the final checkpoint. LeJEPA-style here denotes this
script's invariance-plus-projected-Gaussian loss, not Appendix D's implementation.

## Evaluate the frozen features

```sh
python appendix_e/compare_resnet_fusion.py --data "$DATA" --evaluator "$EVALUATOR" --incumbent "$SUPPLIED_ENCODER" --out appendix_e_runs/fusion.json appendix_e_runs/resnet9-lejepa-30e appendix_e_runs/resnet9-vicreg-30e appendix_e_runs/resnet9-vicreg-96-global-30e appendix_e_runs/resnet9-vicreg-96-patch-30e
python appendix_e/check_results.py appendix_e_runs/fusion.json
```

The comparison reads each run's ONNX export and verifies its split against its
feature cache. Raw fusion has 384 + 512 = 896 coordinates; PCA fusion has
384 + 320 = 704. PCA does not use development images. Ridge selects its
regularization on the probe-fitting set through the evaluator's implementation,
then predicts the separate development images. This is not the paper's
750-image leave-one-out evaluation.

With the original artifacts, recorded correct counts out of 138 are:

| CNN | Input | CNN | ViT + CNN | ViT + PCA(CNN) |
| --- | --- | ---: | ---: | ---: |
| LeJEPA-style | 64 x 64 | 69 | 101 | 107 |
| VICReg | 64 x 64 | 67 | 101 | 100 |
| VICReg | 96 x 96 | 71 | 99 | 101 |
| VICReg with patch loss | 96 x 96 | 68 | 102 | 105 |

The frozen ViT alone scored 107. The best fusion corrected six ViT mistakes and
introduced six others. `check_results.py` checks the saved counts, not an
expectation that a fresh training run must reproduce them exactly.

## Interpretation

One seed, a repeatedly consulted development set, a separately supplied ViT with
unverified training exclusions, and no hidden-test evaluation support only the
limited exploratory conclusion in Appendix E. No tested fusion improved the
aggregate local count. This is not evidence that CNN features cannot complement
ViT features, or that one objective is generally superior.
