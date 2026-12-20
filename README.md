# AI Engineer Notebooks

Two course projects from the Simplilearn/IBM Postgraduate Certificate in AI Engineering, originally written as Google Colab notebooks. This repository keeps the original notebooks unchanged and adds command-line Python scripts that do the same work outside Colab.

| Project | Original notebook | Script |
| --- | --- | --- |
| Deep learning: boat type classification | [deep-learning/whouston_dl_project.ipynb](deep-learning/whouston_dl_project.ipynb) | [deep-learning/train_boat_classifier.py](deep-learning/train_boat_classifier.py) |
| NLP: topic modeling of phone reviews | [natural-language-processing/whouston-NLP-project.ipynb](natural-language-processing/whouston-NLP-project.ipynb) | [natural-language-processing/topic_model_reviews.py](natural-language-processing/topic_model_reviews.py) |

## Deep learning: boat type classification

The notebook classifies 1,162 boat photos into 9 classes: buoy, cruise_ship, ferry_boat, freight_boat, gondola, inflatable_boat, kayak, paper_boat, and sailboat. It trains two TensorFlow/Keras models:

1. **A convolutional network built from scratch.** Two Conv2D/MaxPooling blocks, global average pooling, dropout, and two dense layers, with random flip, rotation, and zoom augmentation. Images are 180x180, the data is split 80/20 with seed 43, and it trains for 20 epochs.
2. **Transfer learning with MobileNetV2.** A frozen MobileNetV2 base pretrained on ImageNet, with a small dense head. Images are 224x224, the data is split 70/30 with seed 1, and it trains for up to 50 epochs with early stopping on validation loss.

### Sample photos

| paper_boat | sailboat | cruise_ship | buoy | kayak |
| --- | --- | --- | --- | --- |
| ![paper boat](deep-learning/sample_photos/paper_boat_sample.png) | ![sailboat](deep-learning/sample_photos/sailboat_sample.png) | ![cruise ship](deep-learning/sample_photos/cruise_ship_sample.png) | ![buoy](deep-learning/sample_photos/buoy_sample.png) | ![kayak](deep-learning/sample_photos/kayak_sample.png) |

The folder [deep-learning/sample_photos](deep-learning/sample_photos) has 5 photos, one each of a paper boat, sailboat, cruise ship, buoy, and kayak. They were cropped from the grid of training photos that the notebook displayed.

> **NOTE: This is definitely not enough photos.**

The full dataset has 1,162 photos. It is stored in Google Drive, in the folder `MyDrive/AI Engineer Simplilearn Course/Deep Learning/boat_type_classification_dataset`, because it is too large to store in GitHub. The notebook does not include a share link for that folder, so none is listed here. To train, download the dataset and pass its folder with `--data-dir`. The folder should contain one subfolder per class.

### Run it

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r deep-learning/requirements.txt

python deep-learning/train_boat_classifier.py \
  --data-dir /path/to/boat_type_classification_dataset \
  --model both \
  --output-dir outputs/deep-learning
```

Options include `--model scratch`, `--model mobilenet`, `--scratch-epochs`, `--mobilenet-epochs`, and `--predict-image PATH` (repeatable), which classifies single images with the from-scratch model. Plots, training history, classification reports, and saved models go to the output folder. Run with `--help` for the full list.

### Results recorded in the notebook

| Model | Result in the notebook |
| --- | --- |
| From-scratch CNN | Validation accuracy rose from 0.30 to 0.353 over 20 epochs. Training accuracy ended at 0.392. Its confusion matrix gives 82 correct out of 232 validation images (0.353). It predicted sailboat for 136 of the 232 images and gondola for 78, and never predicted buoy, cruise_ship, ferry_boat, freight_boat, inflatable_boat, or paper_boat. |
| From-scratch CNN, single images | `sailboat-test-case.jpg` was predicted as sailboat. `cruise-ship-test-case-2.jpg` was also predicted as sailboat. |
| MobileNetV2 transfer learning | Validation accuracy was 0.868, 0.871, 0.865, and 0.848 over 4 epochs. Early stopping then restored the weights from epoch 1. |
| MobileNetV2, later classification report | Accuracy 0.21 over 348 validation predictions, with macro average F1 0.11. |

**The two MobileNetV2 numbers disagree.** Training reported about 87% validation accuracy, but the classification report later in the same notebook shows 21%. The likely cause is in how the report collects the true labels:

```python
mobile_net_predictions = model.predict(mobile_net_normalized_val_ds_nm)
mobile_net_predicted_classes = np.argmax(mobile_net_predictions, axis=1)
mobile_net_true_classes = np.concatenate([y for x, y in mobile_net_normalized_val_ds_nm], axis=0)
```

`model.predict` goes through the validation dataset once, and the next line goes through it again to collect the labels. The MobileNetV2 validation dataset was built with the default `shuffle=True` and was not cached, because the normalized dataset is mapped from `mobile_net_val_ds` rather than from the cached `mobile_net_val_ds_nm`. In a test with TensorFlow 2.22 and Keras 3.16, the label order of this kind of dataset changed on every pass, even with `seed=1`. Predictions from one pass were therefore compared with labels from a different, reshuffled pass.

Other details fit that explanation:

- If the 348 predictions and true labels were unrelated, the expected accuracy from the class counts in the report would be about 0.208. The reported accuracy is 0.213 (74 of 348).
- The from-scratch model does not have this problem. Its normalized validation dataset comes from the cached dataset, whose order stays the same between passes, and its confusion matrix accuracy (0.353) matches its final validation accuracy (0.353).
- An empty cell between the MobileNetV2 training and the plots holds saved output from a separate 5-epoch run. That run used 30 steps per epoch, which matches the 930-image training split of the from-scratch model, and its validation accuracy ended at 0.224. The code that produced it is no longer in the notebook. The plots that follow still show the 4-epoch MobileNetV2 history.

The test ran on copies of the sample photos, not on the full dataset, so this is the most likely explanation rather than a rerun of the original. The script keeps the notebook's evaluation code as written.

The notebook's last note says: "We're really biased towards labeling things as sailboats!"

### Other notes on the deep learning notebook

- The class weights for MobileNetV2 were computed from the list of class names instead of the training labels. Each class name appears once, so every weight is 1.0 and the weighting had no effect.
- MobileNetV2 inputs are rescaled to the 0 to 1 range, as in the notebook. Keras MobileNetV2 preprocessing normally maps pixels to -1 to 1.
- The from-scratch model is evaluated on 232 validation images and MobileNetV2 on 348, because the two used different validation splits.

## NLP: topic modeling of phone reviews

The notebook cleans 14,675 reviews of the Lenovo K8 Note phone and groups them into topics with gensim's LDA model. Cleaning lowercases the text, tokenizes it, tags parts of speech, keeps only nouns, lemmatizes them, and removes stop words and punctuation. The notebook trained a 12-topic model, then a 6-topic model, and scored both with c_v coherence.

The data is included in this repository as [natural-language-processing/k8s-csv.csv](natural-language-processing/k8s-csv.csv) and [natural-language-processing/k8s-csv.csv.zip](natural-language-processing/k8s-csv.csv.zip). It has two columns, `sentiment` and `review`. The project uses only the review text.

### Run it

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r natural-language-processing/requirements.txt

python natural-language-processing/topic_model_reviews.py
```

The script reads `k8s-csv.csv` from its own folder by default. Use `--data natural-language-processing/k8s-csv.csv.zip` to read the zip instead. It downloads the NLTK data it needs unless `--skip-download` is given. Topic tables and coherence scores are written to `outputs/natural-language-processing`. The notebook set no random seed, so `--seed` is optional and results change from run to run without it.

### Results recorded in the notebook

| Model | Coherence (c_v) |
| --- | --- |
| 12 topics | 0.527 |
| 6 topics | 0.576 |

The notebook's table of the 6 topics, with its manual topic names:

| Topic | Notebook label | Top terms |
| --- | --- | --- |
| 0 | Product Value and Features | camera, quality, note, k8, speaker, sound, .., ... |
| 1 | Battery and Heating Issues | phone, battery, camera, performance, price, ...., ... |
| 2 | Product Delivery and Service | phone, .., issue, lenovo, problem, day, batter... |
| 3 | Phone Model and Updates | mobile, screen, charger, glass, cast, earphone, ... |
| 4 | Camera and Phone Quality | problem, heating, hai, h, network, ......, ho, ... |
| 5 | Phone Purchase and Returns | product, money, waste, delivery, value, amazon, ... |

The manual labels are attached by topic number. Because LDA topic numbering and content change between runs, the labels may not match the topics in a new run. Some labels also do not clearly match the terms beside them in the notebook's own table.

A run of the script on this computer, with Python 3.13, gensim 4.4.0, and NLTK 3.10.4 and no seed, gave coherence 0.534 for 12 topics and 0.610 for 6 topics. These differ from the notebook because LDA is randomized and the library versions differ.

## Limitations

- The deep learning script has only been run on copies of the 5 sample photos, to check that it runs from start to finish. It has not been trained on the full dataset, because the full dataset is not in this repository.
- Results can vary with TensorFlow, Keras, gensim, and NLTK versions and with random initialization.
- The scripts keep the notebooks' modeling choices, including the MobileNetV2 evaluation issue described above.
