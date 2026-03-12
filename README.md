Image Classification: Comparing Deep Learning and Classical ML Approaches

TLDR

This project compares a convolutional neural network (CNN), random forest, and support vector machine on a multi-class butterfly image dataset. The CNN achieved about 99% accuracy, dramatically outperforming classical ML models, illustrating how deep learning architectures capture spatial patterns in images that traditional models struggle to represent.

Overview

Image recognition problems often require choosing between classical machine learning methods and specialized deep learning architectures. This project compares several approaches on a labeled butterfly image dataset to explore how different modeling assumptions affect performance.

The central question is simple: when working with image data, how much advantage do convolutional neural networks have over more traditional machine learning approaches?

To answer that, I trained and evaluated three models:

Convolutional Neural Network (CNN)
Random Forest
Support Vector Machine (SVM)

Each model was trained on the same dataset and evaluated on a held-out test set.

Dataset

The dataset consists of approximately 6,500 labeled butterfly images from a Kaggle image classification dataset. The images represent dozens of butterfly species.

The data was split into:

80% training data
20% test data

Each image was resized to a consistent format before being used in the models.

Because this is a multi-class classification problem with many categories, it provides a useful benchmark for comparing different modeling approaches.

Modeling approach

The goal of the analysis was not just to build a high-performing model, but to explore how different algorithms handle the structure of image data.

In particular, the project examines an important difference between traditional machine learning methods and convolutional neural networks: how they represent spatial information.

Convolutional Neural Network

The CNN was implemented using the R interface to the Keras API.

Convolutional neural networks are designed specifically for image recognition tasks. Instead of treating each pixel as an independent feature, CNNs analyze small spatial regions of an image and learn hierarchical feature representations.

Early layers detect simple patterns such as edges and color gradients. Later layers combine those signals to identify more complex structures such as shapes and textures.

The architecture used in this project included:

image rescaling layer to normalize pixel values
two convolutional layers with ReLU activation
max pooling layers to reduce spatial dimensionality
a dense layer for feature combination
a softmax output layer for multi-class classification

The model was trained for 20 epochs using the Adam optimizer and categorical cross-entropy loss.

The resulting model achieved approximately 99% accuracy on the test dataset. 

image recognition

Random Forest

Random forest is an ensemble method that aggregates predictions from many decision trees trained on bootstrapped samples of the data.

While random forests perform well on many tabular datasets, they are not well suited for raw image data. In order to apply the model, the image pixels must be flattened into a long vector of features.

This transformation removes the spatial relationships between pixels that are crucial for recognizing shapes and textures.

The random forest model achieved about 26% accuracy on the classification task. 

image recognition

To test whether dimensionality reduction might improve performance, I also applied principal component analysis (PCA) to compress the image data before training the model. This did not materially improve the results.

Support Vector Machine

Support vector machines attempt to separate classes by finding the decision boundary that maximizes the margin between categories.

Like random forests, SVMs treat the input data as a flat vector of features, which limits their ability to capture spatial patterns in images.

In this dataset, the SVM model achieved about 21% accuracy, confirming that classical methods struggle when applied directly to raw pixel data. 

image recognition

Results

Model performance differed dramatically depending on the modeling approach.

CNN
Approximately 99% accuracy

Random Forest
Approximately 26% accuracy

Support Vector Machine
Approximately 21% accuracy

The CNN clearly outperformed the classical machine learning models.

Key insights

The results highlight an important principle in applied machine learning: model performance depends heavily on how well the model architecture matches the structure of the data.

Convolutional neural networks perform well on image data because they explicitly model spatial relationships between pixels.

In contrast, traditional algorithms such as random forests and SVMs treat each pixel independently, which causes them to lose critical structural information when images are flattened into feature vectors.

This difference becomes especially pronounced when working with many classes and visually complex patterns.

Tools used

R
Keras (R interface to TensorFlow)
randomForest
e1071
tidyverse
