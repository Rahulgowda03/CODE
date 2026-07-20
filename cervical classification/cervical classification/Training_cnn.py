

from sklearn.datasets import load_files       
from keras.utils import to_categorical
import numpy as np
from glob import glob
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing import image
from tqdm import tqdm   
from tensorflow.keras.layers import Conv2D, MaxPooling2D, GlobalAveragePooling2D
from tensorflow.keras.layers import Dropout, Flatten, Dense, Activation
from tensorflow.keras.models import Sequential
from tensorflow.keras import optimizers
from tensorflow.keras import callbacks
from PIL import ImageFile
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, f1_score, recall_score, roc_curve
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import pandas as pd


tar = 3
path = './dataset/'

# Function to load train, test, and validation datasets
def load_data(path):
    data = load_files(path)
    files = np.array(data['filenames'])
    targets = to_categorical(np.array(data['target']), tar)
    return files, targets

# Load datasets
train_files, train_targets = load_data(path)
train_files, test_files, train_targets, test_targets = train_test_split(
    train_files, train_targets, test_size=0.2, random_state=42)

# Preprocessing function
def path_to_tensor(img_path, width=224, height=224):
    img = image.load_img(img_path, target_size=(width, height))
    x = image.img_to_array(img)
    return np.expand_dims(x, axis=0)

def paths_to_tensor(img_paths, width=224, height=224):
    list_of_tensors = [path_to_tensor(img_path, width, height) for img_path in tqdm(img_paths)]
    return np.vstack(list_of_tensors)

# Pre-process the data
train_tensors = paths_to_tensor(train_files).astype('float32') / 255
test_tensors = paths_to_tensor(test_files).astype('float32') / 255

# Model parameters
img_width, img_height = 224, 224
batch_size = 128
epochs = 10
nb_filters1 = 32
nb_filters2 = 64
conv1_size = 3
conv2_size = 3
pool_size = 3
lr = 0.0004

# CNN Model
model = Sequential()
model.add(Conv2D(nb_filters1, (conv1_size, conv1_size), padding='same', input_shape=(img_width, img_height, 3)))
model.add(Activation("relu"))
model.add(MaxPooling2D(pool_size=(pool_size, pool_size)))

model.add(Conv2D(nb_filters2, (conv2_size, conv2_size), padding='same'))
model.add(Activation("relu"))
model.add(MaxPooling2D(pool_size=(pool_size, pool_size)))

model.add(Flatten())
model.add(Dense(256))
model.add(Activation("relu"))
model.add(Dropout(0.5))
model.add(Dense(tar, activation='softmax'))

model.compile(loss='categorical_crossentropy',
              optimizer=optimizers.RMSprop(learning_rate=lr),
              metrics=['accuracy'])

# Train model
hist = model.fit(train_tensors, train_targets, validation_split=0.1, epochs=epochs, batch_size=batch_size)

# Function to graph the history
def show_history_graph(history):
    plt.figure(figsize=(12, 5))
    
    # Accuracy
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'])
    plt.plot(history.history['val_accuracy'])
    plt.title('Model Accuracy')
    plt.ylabel('Accuracy')
    plt.xlabel('Epoch')
    plt.legend(['Train', 'Validation'], loc='upper left')
    
    # Loss
    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'])
    plt.plot(history.history['val_loss'])
    plt.title('Model Loss')
    plt.ylabel('Loss')
    plt.xlabel('Epoch')
    plt.legend(['Train', 'Validation'], loc='upper left')

    plt.show()

show_history_graph(hist)

# Evaluate model
test_loss, test_acc = model.evaluate(test_tensors, test_targets)
y_pred = model.predict(test_tensors)
y_pred_classes = np.argmax(y_pred, axis=1)
y_true_classes = np.argmax(test_targets, axis=1)


#Predict 
train_pred = model.predict(train_tensors)
train_pred_classes = np.argmax(train_pred, axis=1)
train_true_classes = np.argmax(train_targets, axis=1)

#classification report
train_classification_report = classification_report(train_true_classes, train_pred_classes, output_dict=True)
df_classification_report = pd.DataFrame(train_classification_report).transpose()
df_classification_report.to_csv("classification_report.csv", index=True)
print("Classification report saved as 'classification_report.csv'")

# Compute confusion matrix
train_conf_matrix = confusion_matrix(train_true_classes, train_pred_classes)

# Plot confusion matrix
plt.figure(figsize=(6,6))
sns.heatmap(train_conf_matrix, annot=True, fmt="d", cmap="Blues", xticklabels=range(tar), yticklabels=range(tar))
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix')
plt.savefig("confusion_matrix.png")  
print("Confusion matrix saved as 'confusion_matrix.png'")
plt.show()


# Save model
model.save('trained_model_DNN1.h5')
print('Model saved')






