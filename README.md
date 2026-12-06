# Flower Classification with Transfer Learning: CS672 Project 3

**Negar Kamvij, Fall 2026**

[Notebook](Flowers_Project_3.ipynb) | [Open in Colab](https://colab.research.google.com/github/Negarkamvij/Project_3_Deep_Learning/blob/main/Flowers_Project_3.ipynb)

This project fine-tunes a pre-trained ResNet50 to classify 5 kinds of flowers (daisy, dandelion, rose, sunflower, tulip) from the Kaggle Flowers Recognition dataset (4,317 images). The same model is built and trained in both TensorFlow/Keras and PyTorch, then evaluated, compared, saved, and used to predict new images.

## Findings

| Model | Test accuracy | Macro F1 | Test errors |
| --- | --- | --- | --- |
| TensorFlow (Keras ImageNet weights) | 89.17% | 0.891 | 117 |
| PyTorch (IMAGENET1K_V2 weights) | 92.13% | 0.921 | 85 |
| PyTorch (IMAGENET1K_V1 weights, experiment) | 90.09% | 0.900 | 107 |

- Both models reach about 90% test accuracy with about 2,750 training images, using two phases: feature extraction (frozen ResNet50) and fine-tuning (last ResNet block unfrozen, very small learning rate).
- PyTorch was significantly better than TensorFlow (McNemar's test, p = 0.001).
- An experiment with older PyTorch weights shows that the difference comes mostly from the pre-trained weights, not from the framework: with similar weights the difference was not significant (p = 0.337).
- The most common mistakes are rose ↔ tulip and daisy → dandelion. Many images that both models get wrong have a very small flower, a doubtful label, or two classes that really look alike.
- No evidence was found of a "black-and-white means dandelion" shortcut, but only 3 test images could show it.
- Both models were saved, reloaded with identical predictions, and used to predict new image files.

## Reproduce

Open the notebook in Google Colab with a **T4 GPU** (Runtime → Change runtime type) and run all cells in order. The dataset is downloaded automatically with `kagglehub`. A full run takes about 20–30 minutes. The upload cell near the end waits for you to choose an image file (JPG or PNG).

Data and saved models are not stored in this repository. They are created again when the notebook runs. Random seeds are set, but GPU training is not fully deterministic, so numbers can change slightly between runs. All saved outputs come from one complete run.

## Interpretation

Each model was trained only once, and the test set has 1,080 images, so small differences between models cannot be detected reliably. Between two runs, one p-value changed from 0.054 to 0.020. Training with several seeds would give more reliable comparisons. The models can only choose between the 5 flowers: a photo of a lily was classified as a daisy (TensorFlow, 95%) and as a rose (PyTorch, 81%). High confidence does not always mean a correct answer.

A planned extension will test how the models behave on blurred, noisy and darker images, and whether their confidence can be trusted (calibration).
