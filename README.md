# 3.6 — Natural Scene Classification

A Deep Learning project comparing a convolutional neural network trained from scratch with Transfer Learning for six-class scene classification.

**Author:** Barbu Cristian Mihail  
**Programme:** Artificial Intelligence and Applied Computing

## Project materials

- [Project notebook](Natural_Scene_Classification.ipynb)
- [Open the notebook in Google Colab](https://colab.research.google.com/github/NiceShot07/3.6-Natural-Scene-Classification/blob/main/Natural_Scene_Classification.ipynb)
- [Technical report — PDF](3.6_Natural_Scene_Classification_Technical_Report.pdf)
- [Technical report — Word](3.6_Natural_Scene_Classification_Technical_Report.docx)
- [Presentation — PowerPoint](3.6_Natural_Scene_Classification_Presentation.pptx)
- [Streamlit application](https://36-natural-scene-classification-yq33ues55ub9agw3yoz4wa.streamlit.app/)

## Project overview

The project uses the Intel Image Classification dataset to classify images into six categories:

- Buildings
- Forest
- Glacier
- Mountain
- Sea
- Street

Three experiments investigate data augmentation and pretrained features:

| Experiment | Approach |
|---|---|
| E01 | Baseline CNN trained from scratch |
| E02 | The same CNN with data augmentation |
| E03 | ImageNet-pretrained MobileNetV2 with a frozen backbone and a trainable classifier |

The project also includes t-SNE feature visualisation and a Streamlit application for classifying uploaded images.

## Starting point and author contributions

The baseline CNN is adapted from Shanmuka Sadhu's tutorial, [Intel Image Classification using CNNs and different Optimizers](https://medium.com/@shanmuka.sadhu/intel-image-classification-using-cnns-and-different-optimizers-8ba8b1ca514e), recommended in the project brief.

The project implementation extends this starting point with:

- An image integrity audit using full decoding and content-based SHA-256 hashes.
- Detection of exact duplicates, conflicting labels and train/test overlaps.
- Exclusion logs and validation splitting that keeps exact duplicates together.
- Shared data manifests and configuration checks across experiments.
- A comparison between the baseline CNN, augmentation and frozen-feature Transfer Learning.
- Checkpoint selection using validation loss and persistent experiment artifacts.
- Final test evaluation, per-class metrics, confusion matrices and error analysis.
- t-SNE visualisation of CNN and MobileNetV2 representations.
- A Streamlit application with model integrity checks and consistent preprocessing.

MobileNetV2 and t-SNE are established methods used in the project. Their original publications and supporting documentation are cited in the references.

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

- Input images of 150 × 150 RGB pixels.
- Internal pixel rescaling by 1/255.
- Two convolutional layers with 32 and 64 filters.
- ReLU activations and max-pooling.
- A Flatten feature layer.
- Dropout with a rate of 0.5.
- A six-class softmax output.

It contains **517,062 trainable parameters** and uses no data augmentation.

### E02 — CNN with augmentation

E02 preserves the baseline architecture, data split and training settings. It adds random horizontal flips, rotations and zooms during training.

The model starts from a new random initialisation rather than continuing E01. Validation and test images are not augmented.

### E03 — MobileNetV2 Transfer Learning

E03 uses MobileNetV2 pretrained on ImageNet as a frozen feature extractor. It applies the same augmentation as E02, followed by internal pixel scaling to [-1, 1].

Global average pooling, Dropout and a six-class classifier are added. The backbone operates in inference mode.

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

Calculated from unrounded values, augmentation improved validation accuracy by **6.06 percentage points**. MobileNetV2 improved it by a further **9.17 percentage points** over E02.

### Final test evaluation

All models were evaluated on the same cleaned test set of 2,997 images.

| Experiment | Test accuracy | Test loss | Macro-F1 |
|---|---:|---:|---:|
| E01 — Baseline CNN | 74.57% | 0.6994 | 0.7470 |
| E02 — Augmented CNN | 81.75% | 0.5363 | 0.8192 |
| E03 — MobileNetV2 | **89.36%** | **0.2844** | **0.8959** |

MobileNetV2 correctly classified **2,678 images**, producing **319 errors**.

The most frequent confusion was between glacier and mountain:

- 112 glacier images were predicted as mountain.
- 50 mountain images were predicted as glacier.

Overall improvements do not imply that every per-class metric improved.

The notebook includes learning curves, confusion matrices, per-class metrics and selected misclassified images.

## Feature visualisation

The t-SNE analysis compares E02 and E03 using the same balanced sample of 600 validation images: 100 distinct images per class.

The pipeline applies:

1. Feature extraction in inference mode.
2. L2 normalisation.
3. PCA reduction to 50 components.
4. An independent two-dimensional t-SNE projection for each model.

Labels are used only to colour the points.

These plots support exploratory interpretation. Their axes, group sizes and distances between groups should not be compared numerically across the independent projections. t-SNE optimisation loss is not a classification-performance metric.

## Running the notebook in Google Colab

### Environment and data preparation

1. Open the notebook using the Google Colab link above.
2. Select a hosted GPU runtime for training.
3. Run the environment setup cell.
4. Download the dataset through the notebook's KaggleHub cell.
5. Run the image audit and data preparation cells to create the shared manifests.
6. Authorise Google Drive access when requested.

Persistent experiment artifacts are stored under:

```text
MyDrive/3.6-Natural-Scene-Classification/runs
```

### Loading saved experiments

The notebook combines training stages with cells that restore previously saved experiments. Some restoration, t-SNE and application packaging cells reference specific Drive directories.

To reproduce analyses from saved experiments:

1. Make the corresponding experiment folders available in your Google Drive.
2. Preserve their internal file structure.
3. Set the experiment-directory variables to the folders you intend to analyse.
4. Initialise the environment and dataset variables required by the selected cells.
5. Run the restoration and analysis cells in dependency order.

Depending on the stage, required artifacts include:

- `best.keras`
- `config.json`
- `history.json`
- `validation_summary.json`
- The associated data audit and CSV manifests.

The original experiment archive is maintained separately in Google Drive and is not included in this repository. Access to those saved artifacts is required to restore the original runs.

The packaged `app/model.keras` supports application inference, but it does not replace the checkpoints and artifacts for all three experiments.

### Training new experiments

To train new models, execute the training stages after preparing the environment and data. Before subsequent analysis, ensure that the directory variables refer to the intended experiment folders, because restoration cells can explicitly select older saved runs.

Use the same manifests, class order, preprocessing and hyperparameters when comparing configurations.

Running all cells also executes training. Reading saved results or changing explanatory text does not require retraining.

New executions can produce different training durations and numerical results. Fixed seeds support reproducibility but do not guarantee identical outputs across hardware and software versions.

## Streamlit application

[Open the published application](https://36-natural-scene-classification-yq33ues55ub9agw3yoz4wa.streamlit.app/)

The application uses the selected MobileNetV2 checkpoint to classify uploaded JPEG or PNG images.

It displays:

- The uploaded image.
- The highest-scoring category.
- Scores for all six categories.

The model is cached in memory. The application checks its hash against the metadata and verifies the output class count.

Images use RGB decoding and bilinear resizing consistent with evaluation. Normalisation is already included in the saved model.

Uploaded images are sent to the application server for processing. The application code does not explicitly save them to disk.

### Run locally

Download or clone this repository and open a terminal in its root directory.

Using a Python environment compatible with the pinned dependencies, run:

```bash
python -m pip install -r app/requirements.txt
python -m streamlit run app/app.py
```

The recorded deployment used Python 3.13.

The application directory must contain:

```text
app/
├── app.py
├── model.keras
├── model_metadata.json
└── requirements.txt
```

Inference does not require retraining, the original training archives or a local GPU.

## Limitations

- The classifier always chooses one of the six known categories.
- It cannot reliably reject unrelated images, such as animals or documents.
- A high softmax score does not guarantee a correct prediction.
- Reported performance concerns the cleaned Intel test set, not arbitrary external images.
- Exact-content hashing does not generally detect near-duplicates.
- The reported comparison uses one selected run per configuration and does not provide a multi-seed statistical evaluation.
- The Transfer Learning comparison changes both architecture and pretraining.
- Fixed seeds support reproducibility but do not guarantee identical results across software versions or hardware.
- Restoring the original experiments requires the corresponding saved Drive artifacts.

External demonstration images illustrate application behaviour and are not an additional accuracy benchmark.

## References

1. Costin Bădică. *30 Practical Deep Learning Projects*, Sections 1 and 3.6.
2. Puneet Bansal. [Intel Image Classification](https://www.kaggle.com/datasets/puneet6060/intel-image-classification).
3. Shanmuka Sadhu. [Intel Image Classification using CNNs and different Optimizers](https://medium.com/@shanmuka.sadhu/intel-image-classification-using-cnns-and-different-optimizers-8ba8b1ca514e).
4. Sandler et al. [MobileNetV2: Inverted Residuals and Linear Bottlenecks](https://arxiv.org/abs/1801.04381), 2018.
5. van der Maaten and Hinton. [Visualizing Data using t-SNE](https://www.jmlr.org/papers/v9/vandermaaten08a.html), 2008.
6. TensorFlow. [Transfer Learning and fine-tuning](https://www.tensorflow.org/guide/keras/transfer_learning).
