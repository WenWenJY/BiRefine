# BiRefine reproducibility package

This directory contains the code and selected best checkpoints needed to reproduce the models, ablations, comparisons, inference pipeline, and evaluation reported in the BiRefine manuscript and supplementary material.

## Included methods

- Bidirectional BiRefine with full mask-to-centerline and centerline-to-mask interaction.
- Original Nguyen model.
- Nguyen-light centerline-only and mask-only variants.
- Noninteractive two-stream model.
- M-to-C-only and C-to-M-only directional ablations.
- Morphological skeletonization and medial-axis baselines.
- clDice and DeepSkeleton centerline baselines.
- Mask R-CNN and SegElegans instance-segmentation baselines.

Omnipose model code is intentionally excluded. The Omnipose worm dataset remains supported as one of the three public datasets used for model fine-tuning and evaluation.

## Directory layout

- `model/`: Nguyen, lightweight, two-stream, and BiRefine architectures.
- `dataprocess/`: dataset splitting, patch generation, mask conversion, centerline generation, distance maps, and ROI preparation.
- `postprocess/`: centerline connection and geometric post-processing utilities.
- `other_methods/centerline/`: morphological, clDice, and DeepSkeleton baselines.
- `other_methods/instance_segmentation/`: Mask R-CNN and SegElegans training and inference.
- `other_methods/instance_centerline/`: centerline-guided instance construction and paired instance evaluation.
- `other_methods/common/`: shared file I/O and evaluation metrics.
- `experiments/`: training, inference, fine-tuning, and unified evaluation entry points.
- `checkpoints/`: selected best model parameters used by the manuscript experiments.

## Environment

Create a Python environment, install a CUDA-compatible PyTorch build, and then install the remaining packages:

```powershell
python -m pip install -r requirements.txt
```

Detectron2 installation depends on the PyTorch and CUDA versions. Follow the Detectron2 installation instructions for the selected environment. SegElegans uses the implementation under `other_methods/instance_segmentation/SegElegan_official/`.

Run commands from the root of this directory so that local imports resolve correctly.

## Dataset layout

The standard training and evaluation scripts expect each split to contain:

```text
dataset_root/
  train/
    images/
    masks/
    centerlines/
  valid/
    images/
    masks/
    centerlines/
  test/
    images/
    masks/
    centerlines/
```

Instance masks are integer-label PNG files in which 0 is background and each worm has a unique positive label. Centerline labels use the same image names. Use the scripts in `dataprocess/` to prepare patches, masks, and centerlines.

## Checkpoints

The package contains one selected best checkpoint per learned manuscript model:

| Manuscript model | Checkpoint                                                                                                                       |
|---|----------------------------------------------------------------------------------------------------------------------------------|
| BiRefine | `checkpoints/birefine/E19_BiRefine_best_model.pth` `checkpoints/birefine/E19_BiRefine_best_model2.pth`                           |
| Nguyen | `checkpoints/ablation/Nguyen_original_best_model.pth`                                                                            |
| Nguyen-light centerline-only | `checkpoints/ablation/Nguyen_light_centerline_only_best_model.pth`                                                               |
| Nguyen-light mask-only | `checkpoints/ablation/Nguyen_light_mask_only_best_model.pth`                                                                     |
| Noninteractive two-stream | `checkpoints/ablation/Two_stream_no_interaction_best_model.pth` `checkpoints/ablation/Two_stream_no_interaction_best_model2.pth` |
| M-to-C only | `checkpoints/ablation/M_to_C_only_best_model.pth` `checkpoints/ablation/M_to_C_only_best_model2.pth`                             |
| C-to-M only | `checkpoints/ablation/C_to_M_only_best_model.pth` `checkpoints/ablation/C_to_M_only_best_model2.pth`                             |
| clDice | `checkpoints/baselines/clDice_best_model.pth`                                                                                    |
| DeepSkeleton | `checkpoints/baselines/DeepSkeleton_best_model.pth`                                                                              |
| Mask R-CNN | `checkpoints/baselines/Mask_RCNN_model_final.pth`                                                                                |
| SegElegans | `checkpoints/baselines/SegElegans_best_model.pth`                                                                                |

Morphological skeletonization and medial-axis extraction have no learned parameters. E19 checkpoints fine-tuned on the Omnipose worm, Mating, and CSB-1 datasets are under `checkpoints/public_finetuned/`.
Dataset and Checkpoints can be obtained from: https://pan.baidu.com/s/16QgwqpFfW6gnCk9gCyXQnQ?pwd=d338 提取码: d338

## Train BiRefine

```powershell
python experiments/run_e19_shape_topology_from_scratch.py `
  --train-root D:/data/primary/train `
  --val-root D:/data/primary/valid `
  --run-name E19_BiRefine_150ep `
  --epochs 150 --batch-size 16 --device cuda
```

The underlying trainer is `experiments/train_e5_birefine_boundary_endpoint_aux.py`. E19 uses `--interaction-mode full`.

## Train architectural ablations

Nguyen and the lightweight/two-stream models use `experiments/train_current_model.py`:

```powershell
python experiments/train_current_model.py --model-name unet_att --exp-name Nguyen --train-root D:/data/primary/train --val-root D:/data/primary/valid
python experiments/train_current_model.py --model-name unet_att_light --exp-name Nguyen_light_centerline --train-root D:/data/primary/train --val-root D:/data/primary/valid
python experiments/train_current_model.py --model-name unet_att_light_seg --exp-name Nguyen_light_mask --train-root D:/data/primary/train --val-root D:/data/primary/valid
python experiments/train_current_model.py --model-name unet_att_twostreamseg_light --exp-name Two_stream --train-root D:/data/primary/train --val-root D:/data/primary/valid
```

Directional ablations use the E19 trainer:

```powershell
python experiments/train_e5_birefine_boundary_endpoint_aux.py --interaction-mode s2c_only --train-root D:/data/primary/train --val-root D:/data/primary/valid --out-dir experiments/runs/M_to_C_only
python experiments/train_e5_birefine_boundary_endpoint_aux.py --interaction-mode c2s_only --train-root D:/data/primary/train --val-root D:/data/primary/valid --out-dir experiments/runs/C_to_M_only
python experiments/train_e5_birefine_boundary_endpoint_aux.py --interaction-mode none --train-root D:/data/primary/train --val-root D:/data/primary/valid --out-dir experiments/runs/Two_stream_no_interaction
```

## Train comparison methods

```powershell
python -m other_methods.centerline.cldice_unet --train-root D:/data/primary/train --val-root D:/data/primary/valid --out-dir experiments/runs/clDice
python -m other_methods.centerline.deepskeleton_side_unet --train-root D:/data/primary/train --val-root D:/data/primary/valid --out-dir experiments/runs/DeepSkeleton
python -m other_methods.instance_segmentation.maskrcnn_detectron2 --train-root D:/data/primary/train --val-root D:/data/primary/valid --out-dir experiments/runs/MaskRCNN
python -m other_methods.instance_segmentation.segelegans_train --train-root D:/data/primary/train --val-root D:/data/primary/valid --out-dir experiments/runs/SegElegans
```

Morphological skeleton and medial-axis inference are provided by `other_methods/centerline/morph_skeleton.py`.

## BiRefine inference and CGIC

First export semantic mask and centerline predictions:

```powershell
python experiments/infer_current_model.py `
  --model-name unet_att_twostreamseg_birefine `
  --interaction-mode full `
  --weight-path checkpoints/birefine/E19_BiRefine_best_model.pth `
  --data-root D:/data/primary/test `
  --out-dir experiments/runs/E19_test_pred `
  --device cuda --save-prob
```

Then construct paired instance masks and instance centerlines:

```powershell
python -m other_methods.instance_centerline.centerline_guided_instances `
  --seg-dir experiments/runs/E19_test_pred/seg `
  --centerline-dir experiments/runs/E19_test_pred/centerlines `
  --seg-prob-dir experiments/runs/E19_test_pred/seg_prob `
  --centerline-prob-dir experiments/runs/E19_test_pred/centerlines_prob `
  --out-mask-dir experiments/runs/E19_instances/masks `
  --out-centerline-dir experiments/runs/E19_instances/centerlines `
  --shape-refine
```

For full-resolution images, use `experiments/infer_e19_large_image.py`.

## Evaluation

Semantic foreground and centerline evaluation:

```powershell
python experiments/evaluate_semantic_outputs.py `
  --pred-seg-dir experiments/runs/E19_test_pred/seg `
  --gt-mask-dir D:/data/primary/test/masks `
  --pred-centerline-dir experiments/runs/E19_test_pred/centerlines `
  --gt-centerline-dir D:/data/primary/test/centerlines `
  --out-dir experiments/runs/E19_eval
```

Paired instance-mask and instance-centerline evaluation:

```powershell
python -m other_methods.instance_centerline.evaluate_instance_centerline_pair `
  --pred-mask-dir experiments/runs/E19_instances/masks `
  --gt-mask-dir D:/data/primary/test/masks `
  --pred-centerline-dir experiments/runs/E19_instances/centerlines `
  --gt-centerline-dir D:/data/primary/test/centerlines `
  --out-dir experiments/runs/E19_instance_eval
```

The metric implementation includes foreground Dice and IoU, centerline Dice and tolerance F1, HD95, ASSD, relative length and effective-width errors, disconnection and over-connection errors, BestMeanIoU, PQ, and instance-centerline F1.

## Public-dataset fine-tuning and unified evaluation

The three manuscript datasets are Omnipose worm, Mating, and CSB-1. Update the dataset paths in `experiments/finetune_public_e19_cldice.py`, `experiments/finetune_public_baselines.py`, and `experiments/build_public_three_dataset_comparison.py` for the local machine.

```powershell
python experiments/finetune_public_e19_cldice.py
python experiments/finetune_public_baselines.py
python experiments/evaluate_public_models.py
python experiments/build_public_three_dataset_comparison.py
python experiments/consolidate_three_public_datasets_delta1.py
```

These scripts fine-tune the learned methods separately and then apply the same evaluation definitions across all three datasets. Omnipose model training and inference are not included; only the Omnipose worm dataset is used.
