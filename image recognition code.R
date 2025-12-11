#must be in this order
chooseCRANmirror()
install.packages("reticulate")



library(reticulate)
virtualenv_create("r-keras3", python = "C:/Users/rauchd/AppData/Local/Programs/Python/Python311/python.exe")
use_virtualenv("r-keras3", required = TRUE)
py_config()
library(keras3)
install_keras(envname = "r-keras3")


library(ggplot2)
library(randomForest)
library(caret)
library(readxl)
library(lubridate)
library(tidyverse)
library(data.table)
library(dplyr)
library(readr)
library(stringr)
library(stringi)
library(openxlsx)
library(rpart.plot)
library(rpart)
library(tseries)
library(fs)
library(purrr)

setwd("C:/data exercises/image recognition")

#data from here https://www.kaggle.com/datasets/phucthaiv02/butterfly-image-classification/data
labels <- read.csv('labels.csv')

str(labels)

# Base directory where you want the reorganized dataset
base_dir <- "butterflies/train"

# Full path to images
labels$filepath <- file.path("C:/data exercises/image recognition/butterflies", labels$filename)

set.seed(123)  # for reproducibility

# 80-20 split
train_index <- sample(seq_len(nrow(labels)), size = 0.8 * nrow(labels))
train_data <- labels[train_index, ]
test_data  <- labels[-train_index, ]



#make file structure for train
# Loop through each row of train_data
for (i in seq_len(nrow(train_data))) {
  filepath <- train_data$filepath[i]   # full path to the image
  label <- train_data$label[i]         # species name
  
  # Create a subfolder for the species if it doesn't exist
  class_dir <- file.path(base_dir, label)
  dir_create(class_dir)
  
  # Copy the image into the species subfolder
  file_copy(filepath, file.path(class_dir, basename(filepath)), overwrite = TRUE)
}
  


#make file structure for test
base_dir <- "butterflies/test"
for (i in seq_len(nrow(test_data))) {
  filepath <- train_data$filepath[i]   # full path to the image
  label <- train_data$label[i]         # species name
  
  # Create a subfolder for the species if it doesn't exist
  class_dir <- file.path(base_dir, label)
  dir_create(class_dir)
  
  # Copy the image into the species subfolder
  file_copy(filepath, file.path(class_dir, basename(filepath)), overwrite = TRUE)
}
#### for test above



########let's try keras cnn
# A CNN mimics how our visual system works:
# It looks at small patches of an image (like scanning with a magnifying glass).
# It learns to detect simple features first (edges, colors, textures).
# Then it stacks those features to recognize more complex shapes (wings, antennae).
# Finally, it combines everything to classify the whole image (e.g., “Monarch” vs “Adonis”).





train_ds  <- image_dataset_from_directory(
  "butterflies/train",
  image_size  = c(150, 150),#Resizes every image to 150×150 pixels before feeding it into the model. This ensures consistent input shape.
  batch_size = 32#, #Instead of loading all 6,499 butterfly images into memory at once, it loads them in mini‑batches (here, 32 at a time).
  #class_mode = "categorical" #Since you have multiple butterfly species, labels are one‑hot encoded (e.g., [0,0,1,0,...] for “Monarch”).
)

test_ds  <- image_dataset_from_directory(
"butterflies/test",
  image_size  = c(150, 150),
  batch_size = 32
)


model <- keras_model_sequential() |> #: Creates a sequential model (layers stacked in order).
  layer_rescaling(scale = 1/255, input_shape = c(150, 150, 3)) |> #automatically normalize its pixel values so they’re between 0 and 1. Normalization prevents large pixel values from overwhelming the network.
  layer_conv_2d(filters = 32, kernel_size = c(3,3), activation = "relu"
             #  , input_shape = c(150, 150, 3)
)|> #First convolutional layer: learns 32 filters (small feature detectors) scanning 3×3 patches of the image.
  layer_max_pooling_2d(pool_size = c(2,2)) |> #Downsamples the image by taking the maximum value in each 2×2 block, reducing spatial size and computation.
  layer_conv_2d(filters = 64, kernel_size = c(3,3), activation = "relu") |> #Adds more filters (64) to learn more complex features.
  layer_max_pooling_2d(pool_size = c(2,2)) |>
  layer_flatten() |> #Converts the 2D feature maps into a 1D vector so it can be fed into dense layers.
  layer_dense(units = 128, activation = "relu") |> #Fully connected layer with 128 neurons — learns combinations of features.
  layer_dense(units = length(train_ds$class_names), activation = "softmax") #Output layer. Number of units = number of butterfly species (unique labels).

model |> compile(
  optimizer = "adam", #Adaptive learning rate optimizer, very common for deep learning.
  loss = "sparse_categorical_crossentropy", #Standard loss for multi-class classification.
  metrics = "accuracy" #Tracks classification accuracy during training.
)

history <- model |> fit( #Starts training the model.
  train_ds, #Streams batches of training images + labels.
  epochs = 20, #The model sees the entire training set 20 times.
  validation_data = test_ds #Evaluates performance on unseen test images after each epoch.
)
#Stores training logs (loss, accuracy curves).

#_accuracy: 0.9915 - val_loss: 0.0302






######another image recognition process native to r
if (!requireNamespace("BiocManager", quietly = TRUE))
    install.packages("BiocManager")

BiocManager::install("EBImage")
library(EBImage)

filepaths <- list.files("C:/data exercises/image recognition/butterflies",
                        pattern = "\\.jpg$", full.names = TRUE)
length(filepaths)   # should be ~6500


# Suppose you have N images
process_image <- function(fp) {
  img <- readImage(fp)
  img <- resize(img, 64, 64)
  img <- channel(img, "gray")
  as.vector(img)
}

X <- do.call(rbind, lapply(filepaths, process_image))
dim(X) 

# Match labels to filepaths
# Extract just the filename part from filepaths
filenames <- basename(filepaths)

# Merge filepaths with labels
labels_matched <- labels[match(filenames, labels$filename), ]

# Now your y vector is:
y <- as.factor(labels_matched$label)

length(unique(y))   # should be > 1
table(y)

library(caret)

set.seed(123)
trainIndex <- createDataPartition(y, p = 0.8, list = FALSE)

X_train <- X[trainIndex, ]
y_train <- y[trainIndex]

X_test <- X[-trainIndex, ]
y_test <- y[-trainIndex]

library(randomForest)

rf_model <- randomForest(x = X_train, y = as.factor(y_train), ntree = 200)

pred <- predict(rf_model, X_test)

cm <- confusionMatrix(pred, as.factor(y_test))
cm$overall["Accuracy"]
#Accuracy 0.2574568

# Why accuracy is low
# Flattening pixels: Random Forest sees each pixel as an independent feature, but images have spatial patterns (edges, textures) that get lost.

# Too many classes: If you have dozens of butterfly species, random guessing could already give ~2–3% accuracy. 25% is actually better than chance, but nowhere near usable.

# No feature extraction: You’re not giving the model higher‑level features (edges, shapes, colors).

# Dimensionality: 4,096 features × 6,500 samples is huge, and Random Forest struggles with such high‑dimensional continuous data.





##### try rf with Dimensionality reduction (PCA) to get better
#Compress images into ~50–200 principal components before classification:
#This often boosts accuracy significantly because PCA captures structure instead of raw pixels.
pca <- prcomp(X_train, center = TRUE, scale. = TRUE)
X_train_pca <- pca$x[, 1:100] #tried 100 and 300, 300 had .19 accuracy
X_test_pca <- predict(pca, X_test)[, 1:100]

rf_model_pca <- randomForest(x = X_train_pca, y = y_train, ntree = 200)
pred_pca <- predict(rf_model_pca, X_test_pca)
confusionMatrix(pred_pca, y_test)$overall["Accuracy"]
#23% even worse




#####try SVM, scaling helps
library(e1071)

X_train_scaled <- scale(X_train)
X_test_scaled <- scale(X_test, center = attr(X_train_scaled, "scaled:center"),
                                 scale = attr(X_train_scaled, "scaled:scale"))


svm_model <- svm(X_train_scaled, y_train, kernel = "linear")
pred_svm <- predict(svm_model, X_test_scaled)
confusionMatrix(pred_svm, y_test)$overall["Accuracy"]
#.21

