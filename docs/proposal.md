# CSC422 Fall 2026 - Project Proposal

**Team:** 22
**Names:** Srujan Ponnapalli, Zach Nurkiewicz, Yash Parakh

## 1 Chosen Project

**Title:** 6.5 Skin Cancer Image Detection

**Category:** Predictive Modeling

**Dataset:** [HAM10000](https://arxiv.org/abs/1803.10417): public collection of 10,015 dermatoscopic images of skin lesions, labeled by 7 classes

**Difficulty:** 3 stars

## 2 Project Abstract

Skin cancer is one of the most common forms of cancer, and identifying dangerous skin lesions in an early stage can significantly improve treatment outcomes. However, these lesions can look similar in photographs, and distinguishing between the different types of them can be difficult based only on visual characteristics. We want to find out how well a pretrained image recognition model can distinguish the seven diagnostic categories in HAM10000. The dataset contains 10,015 labeled dermatoscopic images, taken with a specialized skin imaging device, representing different classes of skin lesions. We will study how accurately the model classifies images of lesions it has not seen during training and which diagnoses it most often confuses.

Our model will be ResNet50, a convolutional neural network pretrained on ImageNet, which we will use through PyTorch and torchvision. Transfer learning lets us reuse the image features it has already learned and train a new classification layer for the seven diagnoses. We will check the data for quality issues, examine class distributions, and resize the images. Simple transformations like flips and rotations will provide some variation during testing. Some lesions have several images, so all images of a lesion must stay together when we divide the data into training, validation and test sets.

We will evaluate the model using accuracy, precision, recall, F1 scores for each class, and a confusion matrix. Macro-F1 will be our main measure because it gives each class equal weight despite the uneven class sizes. We will also compare the model with a baseline that always predicts the most common diagnosis. The project will produce a repeatable experiment and an explanation of its mistakes and limitations. These results will describe performance on the dataset, without establishing whether the model is suitable for clinical diagnosis.

## 3 Proposed Methodology

Explain the methodologies and tools you plan to use for this project. This section can include data preprocessing steps, chosen algorithms or visualization methods, and any other relevant techniques.

### Data

The project doesn't list a dataset for this topic, so we chose HAM10000. The dataset has 10,015 images across 7 diagnosis classes. Each image is paired with a row in an accompanying CSV file, which gives us the diagnosis label, the image id, and the lesion id.

### Preprocessing

The dataset authors already incorporated some preprocessing. Lesions are cropped and centered in their images. Images are standardized to 600x450 RGB. The data is also already labeled by diagnosis, which is nice so we don't have to sift through the data and classify it ourselves.

There is still some preprocessing we need to do on our end though. For starters, we need to split the data on lesion_id, since there are multiple images of the same lesion in the dataset. We also need to resize the images to 224x224, since that is the input size the pretrained network expects, and it makes training faster too. Along with resizing, we normalize the pixel values to the channel means and standard deviations the pretrained weights were trained on.

More specifically for the lesion id split, about 45% of the images in the dataset have a near duplicate somewhere else in the set because there are multiple images per lesion. If we chose to split randomly by image, we would likely end up putting the same lesion in both the training and test set, which would let the model get credit for recognizing a lesion it already memorized instead of generalizing to a new one. To sample, we will use stratified sampling grouped by lesion id, with 70% of the images for training, 15% for validation, and 15% for testing. Stratifying ensures that the class proportions are the same for each of the 3 splits.

We also will apply random horizontal and vertical flips and rotations to the training data, since lesion images don't have a natural orientation.

### Algorithms

We will use a ResNet-50, a convolutional neural network pretrained on ImageNet, and fine tune it on the kaggle dataset.

In our training process, we will first replace the classification layer with a new one for our 7 classes and train it from scratch. During this first step, we freeze the rest of the network so we ensure only the classification layer is being trained. After that, we will unfreeze the rest of the network and continue to train with a lower learning rate. This process allows us to make important changes up front in the classification head and also make small tweaks to the other layers so we can optimize our model as much as possible.

The main reason we chose to use a pretrained model rather than making our own CNN is because of how much data we are working with. With a fresh CNN, we would have to first teach it how to recognize specific visual distinctions like edges, textures, and color patches. ResNet-50 already learned how to recognize these distinctions from a large image set, so this allows us to go right to training on our existing dataset. Using our own CNN would also likely result in overfitting, since it would have to learn every one of its parameters from our 10,015 images alone, and some of our classes only have around a hundred examples.

### Data Analysis

The main analysis and visualization will come from the ending confusion matrix. At the end of a test, we will be able to get a confusion matrix showing the true diagnosis against what the model predicted. We can plot this as a heatmap. We can also plot the validation loss as our model works through the epochs of training, which would be useful for determining when to stop our model to prevent overfitting. Lastly, we also will likely plot the learning rate of our best training run, so we can visualize our training in the final report.

### Tools

We will be working in Python. We will use PyTorch and torchvision, so we can access ResNet-50 and its pretrained weights. We will also use pandas to handle the labeled CSV from the dataset. Matplotlib and seaborn will allow us to plot data. Our code will use Jupyter notebooks on Kaggle so we can access a GPU.

## 4 Expected Outcomes

We expect our model to be able to classify the 7 classes with an accuracy that is better than just guessing. We also will report the accuracy of our model with an included Wald or Wilson interval score. We will also report the final confusion matrix from our test pass on our model.

## 5 Timeline

Provide a rough timeline of the project, breaking down tasks into weeks or specific dates.

| Week of class | Dates | Deliverable |
|---|---|---|
| 4 | Sep 8-12 | **Project proposal due 9/8**<br>Set up repo, get dataset into Kaggle |
| 5 | Sep 15-19 | **Proposal presentation 9/15**<br>Build out the data pipeline |
| 6 | Sep 22-26 | Training Stage 1: First training run |
| 7 | Sep 29-Oct 3 | Training Stage 2: Fine-tune training |
| 8 | Oct 6-10 | **Midterm presentation 10/6** |
| 9 | Oct 13-17 | **Midterm report 10/15** |
| 10 | Oct 20-24 | Tune parameters. Experiment with groupings |
| 11 | Oct 27-31 | Inference analysis on what we have |
| 12 | Nov 3-7 | Final training runs. Ideally no more training after this. |
| 13 | Nov 10-14 | Work on assembling final presentation, generate figures for presentation |
| 14 | Nov 17-21 | **Final presentation 11/17 or 11/19** |
| 15 | Nov 24-28 | Work on final report |
| 16 | Dec 1 | **Final report due 12/1** |

## 6 Possible Challenges

Discuss any potential challenges or obstacles you foresee in the project and how you plan to overcome them.

1. Class imbalance could hide poor performance on rare diagnoses. We will sample minority classes more often and evaluate macro-F1 and recall for each class, though repeated images cannot replace additional lesions.
2. Images of the same lesion could leak across data splits. We will group by lesion_id and check for overlap, although separate lesions do not guarantee separate patients.
3. To limit overfitting, we will start with pretrained layers and slight augmentation. We will stop after several rounds without improvement and keep the best checkpoint.
4. Learning the workflow and limited GPU access may slow our training process. If that is the case, we will train on a smaller subset, use smaller batches, and save checkpoints. Fine-tuning will remain optional.
