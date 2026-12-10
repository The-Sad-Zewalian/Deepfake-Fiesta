# Deepfake Fiesta: Which Pretrained CNN Spots Fake Faces Best?

A comparative study of **28 ImageNet-pretrained CNNs** on telling real face photos from
generated ones. Every model was trained and tested under the same conditions.

![Sample images](photos/9images.png)

## Setup

- **Data:** a dataset of 140,000 real and fake face images (100k train / 20k validation / 20k test).
  Training one model on all of it took about 5 hours, so every model was trained on a
  **10% sample**: 10,000 training, 2,000 validation and 2,000 test images.
- **Input:** 256×256 RGB, with augmentation (shifts, rotations up to 40°, horizontal flips).
- **Model:** the pretrained backbone is frozen, with the same classification head on top for every model:
  Flatten → Dense 758 → Dropout 0.5 → Dense 512 → Dropout 0.3 → Dense 256 → Softmax (2 classes).
- **Training:** Adam (learning rate 0.0009), up to 10 epochs, early stopping (patience 3),
  keeping the checkpoint with the best validation loss.
- **Tools:** TensorFlow / Keras, scikit-learn, Google Colab.

## Results

Top models by test accuracy:

| Model            | Accuracy | Recall |
|------------------|---------:|-------:|
| DenseNet201      | **86.1%** | 90.2% |
| ResNet152        | 84.85%   | 94.4%  |
| EfficientNetV2B1 | 83.6%    | 94.4%  |
| ResNet50         | 83.2%    | 95.5%  |
| EfficientNetB3   | 82.7%    | 88.7%  |
| MobileNet        | 82.7%    | 88.5%  |

All 28 models:

![Results for all models](photos/results.png)

## Findings

- **DenseNet201** had the best accuracy (86.1%); **DenseNet169** had the best recall (96.8%).
- **Bigger isn't always better:** EfficientNetB5–B7 (77–78%) did worse than EfficientNetB3 (82.7%)
  and the lightweight MobileNet (82.7%).
- **Colour matters:** training DenseNet201 on the red channel alone dropped accuracy from 86.1% to 77.75%.
- **EfficientNetV2 models** had consistently high recall (92.6–95.4%).

## Models compared

- **EfficientNet:** B0–B7
- **EfficientNetV2:** B0–B3
- **ResNet:** 50, 101, 152, 50V2, 101V2, 152V2
- **DenseNet:** 121, 169, 201
- **Others:** InceptionResNetV2, InceptionV3, MobileNet, MobileNetV2, VGG16, VGG19, Xception

## Running it

Open `Project_CIE_555.ipynb` in Google Colab. The full write-up is in `DL_Project.pdf`.
