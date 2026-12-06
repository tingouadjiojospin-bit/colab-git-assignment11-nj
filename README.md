# Assignment 11: Image Classification with Random Forest

**Student:** NGOUADJIO Jospin

**Google Colab:** https://colab.research.google.com/drive/178SmFNP-eoPl7w1_ovQjsvVnsHyYTKSQ

## Goal

Classify images into 5 categories with a Random Forest, find the best parameters with GridSearchCV, and compare the result with an SVM.

## Dataset

The dataset is `images.zip`, included in this repo. It is a subset of the public **Caltech-101** dataset: 309 JPG images of different sizes in 5 classes:

| Class | Images |
|---|---|
| dalmatian | 67 |
| dollar_bill | 51 |
| pizza | 52 |
| soccer_ball | 54 |
| sunflower | 85 |

The notebook downloads and unzips it automatically.

## Steps in the notebook

1. **Preprocessing:**
   - load the image files and convert them to RGB;
   - resize them to 64x64;
   - normalize the pixels to [0, 1];
   - flatten them (12,288 features);
   - split the data into 80% train and 20% test, with stratification.
2. **Random Forest:**
   - run GridSearchCV with 3-fold cross-validation on `n_estimators`, `max_depth`, `min_samples_split` and `min_samples_leaf`;
   - train the best model.
3. **Evaluation:** accuracy, precision, recall, F1-score, classification report and confusion matrix.
4. **Feature importance:** a bar plot of the top 20 pixels, a heat map of the importance of each pixel, and the importance by color channel.
5. **Prediction on new images:** a `predict_image(path)` function that uses the same preprocessing. It is tested on test images and on a new image downloaded from the internet.
6. **Bonus:** an SVM (RBF kernel) tuned with GridSearchCV, then compared with the Random Forest.

## How to run

Open the notebook in Google Colab and select **Runtime > Run all**. A CPU runtime is enough, and the full run takes a few minutes.

## Libraries

- numpy
- matplotlib
- seaborn
- Pillow
- scikit-learn
