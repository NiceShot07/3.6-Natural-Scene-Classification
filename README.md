# 3.6 — Natural Scene Classification

A Deep Learning project comparing a convolutional neural network trained from scratch with Transfer Learning for six-class scene classification.

**Author:** Barbu Cristian Mihail  
**Programme:** Artificial Intelligence and Applied Computing

## Project overview

The project uses the Intel Image Classification dataset to classify images into six categories:

- Buildings
- Forest
- Glacier
- Mountain
- Sea
- Street

Three experiments investigate the effect of data augmentation and pretrained features:

| Experiment | Approach |
|---|---|
| E01 | Baseline CNN trained from scratch |
| E02 | The same CNN with data augmentation |
| E03 | ImageNet-pretrained MobileNetV2 with a frozen backbone and a trainable classifier |

The project also includes t-SNE feature visualisation and a Streamlit application for classifying uploaded images.

## Dataset and preparation

The dataset is [Intel Image Classification by Puneet Bansal](https://www.kaggle.com/datasets/puneet6060/intel-image-classification), recommended in the project brief.

Data preparation includes:

- Full image decoding to identify unreadable files.
- SHA-256 checks based on decoded RGB pixels and image dimensions.
- Detection of exact duplicates and conflicting labels.
- Checks for identical content shared between subsets.
- A reproducible validation split drawn only from training data.

The audit identified 13 content groups with conflicting labels and three groups shared between the original training and test subsets. All cross-subset groups were covered by the conflicting-label exclusions.

A total of 26 images were excluded: 23 from training and three from test. Original dataset files were not modified.

The resulting subsets contain:

| Subset | Images |
|---|---:|
| Training | 11,208 |
| Validation | 2,803 |
| Test | 2,997 |

Exact duplicates are kept together when creating the training and validation split. Relative-path manifests record the images used by each experiment.

## Models and training

### E01 — Baseline CNN

The baseline contains:

- Two convolutional layers with 32 and 64 filters.
- ReLU activations and max-pooling.
- A Flatten feature layer.
- Dropout with a rate of 0.5.
- A six-class softmax output.

It contains **517,062 trainable parameters** and uses no data augmentation.

### E02 — CNN with augmentation

E02 preserves the baseline architecture, data split and training settings. It adds random horizontal flips, rotations and zooms during training.

Validation and test images are not augmented.

### E03 — MobileNetV2 Transfer Learning

E03 uses MobileNetV2 pretrained on ImageNet as a frozen feature extractor. Global average pooling, Dropout and a six-class classifier are added.

Only **7,686 classifier parameters** are trained, out of **2,265,670 total parameters**. The convolutional backbone is not fine-tuned.

### Shared settings

- Input size: 150 × 150 RGB pixels.
- Batch size: 32.
- Training budget: 10 epochs.
- Optimiser: Adam.
- Learning rate: 0.001.
- Loss: sparse categorical cross-entropy.
- Random seed: 42.
- Checkpoint selection: minimum validation loss.

The application model is selected using validation results before final test evaluation.

## Results

### Validation

| Experiment | Selected epoch | Validation loss | Validation accuracy |
|---|---:|---:|---:|
| E01 — Baseline CNN | 2 | 0.7012 | 74.74% |
| E02 — Augmented CNN | 9 | 0.5441 | 80.81% |
| E03 — MobileNetV2 | 6 | 0.2862 | 89.98% |

Augmentation improved validation accuracy by **6.06 percentage points**. MobileNetV2 improved it by a further **9.17 percentage points** over E02.

### Final test evaluation

All models were evaluated on the same cleaned test set of 2,997 images.

| Experiment | Test accuracy | Test loss | Macro-F1 |
|---|---:|---:|---:|
| E01 — Baseline CNN | 74.57% | 0.6994 | 0.7470 |
| E02 — Augmented CNN | 81.75% | 0.5363 | 0.8192 |
| E03 — MobileNetV2 | **89.36%** | **0.2844** | **0.8959** |

MobileNetV2 correctly classified **2,678 images**, producing **319 errors**.

The most frequent confusion was between glacier and mountain. Overall improvements do not imply that every per-class metric improved.

The notebook includes learning curves, confusion matrices, per-class metrics and selected misclassified images.

## Feature visualisation

The t-SNE analysis compares E02 and E03 using the same balanced sample of 600 validation images: 100 distinct images per class.

The pipeline applies:

1. Feature extraction in inference mode.
2. L2 normalisation.
3. PCA reduction to 50 components.
4. An independent two-dimensional t-SNE projection for each model.

Labels are used only to colour the points.

These plots support exploratory interpretation. Their axes, group sizes and distances between groups should not be compared numerically across the independent projections.

## Running the notebook in Google Colab

1. Open the project notebook in Google Colab.
2. Select a GPU runtime for training.
3. Run the required cells in order.
4. Authorise Google Drive access when requested.
5. Keep experiment artifacts in:

   ```text
   MyDrive/3.6-Natural-Scene-Classification/runs
   ```

The notebook contains both training stages and cells that load previously saved experiments. Restoration, t-SNE and application packaging cells reference specific experiment directories.

To reuse these stages in another Drive account, provide the corresponding saved artifacts and adjust the directory paths.

Changing explanatory text does not require retraining. Running all cells also executes the training stages.

## Streamlit application

The application uses the selected MobileNetV2 checkpoint to classify uploaded JPEG or PNG images.

It displays:

- The uploaded image.
- The highest-scoring category.
- Scores for all six categories.

The model is cached in memory. Uploaded images are processed without explicit disk storage by the application.

### Run locally

From the repository root:

```bash
python -m pip install -r app/requirements.txt
python -m streamlit run app/app.py
```

The application directory must contain:

```text
app/
├── app.py
├── model.keras
├── model_metadata.json
└── requirements.txt
```

Inference does not require retraining or a local GPU.

## Limitations

- The classifier always chooses one of the six known categories.
- It cannot reliably reject unrelated images, such as animals or documents.
- A high softmax score does not guarantee a correct prediction.
- Reported performance concerns the cleaned Intel test set, not arbitrary external images.
- Exact-content hashing does not generally detect near-duplicates.
- Results are based on one run per configuration.
- The Transfer Learning comparison changes both architecture and pretraining.
- Fixed seeds support reproducibility but do not guarantee identical results across software versions or hardware.

External demonstration images illustrate application behaviour and are not an additional accuracy benchmark.

## References

1. Costin Bădică. *30 Practical Deep Learning Projects*, Sections 1 and 3.6.
2. Puneet Bansal. [Intel Image Classification](https://www.kaggle.com/datasets/puneet6060/intel-image-classification).
3. Shanmuka Sadhu. [Intel Image Classification using CNNs and different Optimizers](https://medium.com/@shanmuka.sadhu/intel-image-classification-using-cnns-and-different-optimizers-8ba8b1ca514e).
4. Sandler et al. [MobileNetV2: Inverted Residuals and Linear Bottlenecks](https://arxiv.org/abs/1801.04381), 2018.
5. van der Maaten and Hinton. [Visualizing Data using t-SNE](https://www.jmlr.org/papers/v9/vandermaaten08a.html), 2008.
6. TensorFlow. [Transfer Learning and fine-tuning](https://www.tensorflow.org/guide/keras/transfer_learning).
