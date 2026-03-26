# ============================================================
#  RESULTS — Henon-Map Encryption + VGG16 Classification
#  Generated: 2026-03-26
# ============================================================

## Training Configuration
- Device: MPS (Apple Silicon)
- Model: VGG16 (pretrained, frozen backbone)
- Optimizer: Adam (lr=1e-4, StepLR gamma=0.5 every 3 epochs)
- Batch Size: 16
- Epochs: 5
- Encryption: ON (Henon map + simulated HE)
- Dataset: chest_xray (5216 train, 16 val, 624 test)

## Training Results

| Epoch | Train Loss | Train Acc | Val Loss | Val Acc |
|-------|-----------|-----------|----------|---------|
| 1     | 0.5267    | 75.04%    | 0.6737   | 50.00%  |
| 2     | 0.4068    | 80.50%    | 0.6399   | 81.25%  |
| 3     | 0.3566    | 83.70%    | 0.6827   | 81.25%  |
| 4     | 0.3083    | 86.89%    | 0.7662   | 62.50%  |
| 5     | 0.2836    | 87.77%    | 0.7017   | 81.25%  |

Best Validation Accuracy: 81.25% (Epoch 2)

## Test Set Evaluation (624 images)

Overall Accuracy: 69.23%

| Class     | Precision | Recall | F1-Score | Support |
|-----------|-----------|--------|----------|---------|
| NORMAL    | 0.65      | 0.38   | 0.48     | 234     |
| PNEUMONIA | 0.70      | 0.88   | 0.78     | 390     |
| Macro Avg | 0.68      | 0.63   | 0.63     | 624     |
| Wtd Avg   | 0.68      | 0.69   | 0.67     | 624     |

## Encryption Quality Metrics (Original vs Henon-Encrypted)

| Image                              |     MSE | PSNR (dB) |
|------------------------------------|---------|-----------|
| person124_bacteria_592.jpeg        | 8659.53 |      8.76 |
| NORMAL2-IM-0300-0001.jpeg          | 8604.27 |      8.78 |
| person152_bacteria_724.jpeg        | 9110.37 |      8.54 |
| person101_bacteria_486.jpeg        | 7736.99 |      9.25 |
| person113_bacteria_540.jpeg        | 8461.48 |      8.86 |
| **Average**                        | 8514.53 |      8.84 |

## Henon Map Parameters Used
- a  = 1.4
- b  = 0.3
- x0 = 0.1
- y0 = 0.1

## Output Files
- models/best_model.pth        — Best model weights
- models/final_model.pth       — Final epoch weights
- outputs/training_curves.png  — Loss & accuracy plots
- outputs/confusion_matrix.png — Test set confusion matrix
- outputs/encryption_stages.png — Encryption visualization
