import os
from pathlib import Path
import time
import json

import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import Dropout
import yaml
from sklearn.preprocessing import MultiLabelBinarizer
import matplotlib.pyplot as plt

INPUT_SHAPE = (240, 240, 3)
BATCH_SIZE = 32
IMG_SIZE = 240
CHANNELS = 3
BATCH_SIZE = 32
AUTOTUNE = tf.data.AUTOTUNE
SHUFFLE_BUFFER_SIZE = 1024
TIME_STAMP = time.strftime("%d_%H_%M_%m_%Y")

# Supresses some informational messages & warnings.
os.environ["TF_CPP_MIN_LOG_LEVEL"]="3"



############ PREPARE DATA ############

# file paths
train_images_path = Path('archive/train/images')
valid_images_path = Path('archive/valid/images')
#test_images_path = Path('archive/test/images')

train_labels_path = Path('archive/train/labels')
valid_labels_path = Path('archive/valid/labels')
#test_labels_path = Path('archive/test/labels')

# yaml file to interpret labels
data_yaml = Path('archive/data.yaml')
with open(data_yaml, 'r') as file:
    data = yaml.safe_load(file)
    category_list = data['names']
    #print(category_list)

train_images = [str(image) for image in train_images_path.iterdir()]
valid_images = [str(image) for image in valid_images_path.iterdir()]

def get_categories(filepath):
    categories = []
    with open(filepath, 'r') as f:
        for line in f:
            space = line.index(' ')
            category = int(line[:space])
            plane = category_list[category]
            categories.append(plane)
    return categories

train_labels = [get_categories(label) for label in train_labels_path.iterdir()]
valid_labels = [get_categories(label) for label in valid_labels_path.iterdir()]

# figure out all unique labels
mlb = MultiLabelBinarizer()
mlb.fit(train_labels)

# create binary labels (multi-hot encoding)
bin_train_labels = mlb.transform(train_labels)
bin_valid_labels = mlb.transform(valid_labels)
# for i in range(3):
#     print(train_images[i], train_labels[i], bin_train_labels[i])

# decode image into dense tensor
def parse_function(filename, label):
    image_string = tf.io.read_file(filename)
    image_decoded = tf.image.decode_jpeg(image_string, channels=CHANNELS)
    image_resized = tf.image.resize(image_decoded, [IMG_SIZE, IMG_SIZE])
    image_normalized = image_resized / 255.0
    return image_normalized, label

# generate datasets with binarized label
def create_dataset(filenames, labels, is_training=True):
    # pair elements at same index
    dataset = tf.data.Dataset.from_tensor_slices((filenames, labels))
    dataset = dataset.map(parse_function, num_parallel_calls=AUTOTUNE)
    if is_training == True:
        dataset = dataset.cache()
        dataset = dataset.shuffle(buffer_size=SHUFFLE_BUFFER_SIZE)
    
    dataset = dataset.batch(BATCH_SIZE)
    dataset = dataset.prefetch(buffer_size=AUTOTUNE)

    return dataset

train_ds = create_dataset(train_images, bin_train_labels)
valid_ds = create_dataset(valid_images, bin_valid_labels)


############ MAKE MODEL ############

class Model():
    """Represent the CNN as an object."""
    def __init__(self, input_shape: (int, int, int)):
        """input_shape is expected to be channels last."""
        self.model = tf.keras.Sequential()
        # Small correction: Now use InputLayer instead of input_shape kwarg
        self.model.add(tf.keras.layers.InputLayer(shape = input_shape))
        self.model.add(tf.keras.layers.ZeroPadding2D(2))
        self.model.add(tf.keras.layers.Conv2D(
            filters = 36, # output channels
            kernel_size = 12,
            strides = 4
        ))
        self.model.add(tf.keras.layers.ZeroPadding2D(2))
        self.model.add(tf.keras.layers.Conv2D(
            filters = 104,
            kernel_size = 3,
            strides = 1
        ))
        self.model.add(tf.keras.layers.MaxPool2D(
            pool_size = 2,
            strides = 2
        ))
        self.model.add(tf.keras.layers.ZeroPadding2D(2))
        self.model.add(tf.keras.layers.Conv2D(
            filters = 156,
            kernel_size = 2,
            strides = 1
        ))
        self.model.add(tf.keras.layers.MaxPool2D(
            pool_size = 3,
            strides = 2
        ))
        self.model.add(tf.keras.layers.ZeroPadding2D(2))
        self.model.add(tf.keras.layers.Conv2D(
            filters = 156,
            kernel_size = 3,
            strides = 1,
            activation = "relu"
        ))
        self.model.add(tf.keras.layers.Conv2D(
            filters = 156,
            kernel_size = 3,
            strides = 1,
            activation = "relu"
        ))

        self.model.add(tf.keras.layers.GlobalAveragePooling2D())

        self.model.add(tf.keras.layers.Dense(256, activation="relu"))
        self.model.add(tf.keras.layers.Dropout(0.5))

        self.model.add(tf.keras.layers.Dense(83, activation="sigmoid"))

        self.optimizer = tf.keras.optimizers.Adam(learning_rate = 0.0001)
        self.loss = tf.keras.losses.BinaryFocalCrossentropy()
        self.model.compile(
            optimizer = self.optimizer,
            loss = self.loss,
            metrics = [
                # better way of measuring "accuracy" = ranking, sigmoid outputs are not true probabilties
                tf.keras.metrics.AUC(
                    multi_label = True,
                    num_labels=83,
                    name="auc",
                    curve="ROC"
                )
            ]
        )

def train(model, train, epochs, verbose, validation):
    early_stop = EarlyStopping(
        monitor="val_auc",
        mode="max",
        patience=5,
        restore_best_weights=True
    )

    history = model.model.fit(
        train,
        epochs = epochs,
        verbose = verbose,
        validation_data = validation,
        callbacks = [early_stop]
    )
    return history

def main():
    """
    augmented = train_ds.map(lambda x, y: (tf.image.flip_left_right(x), y))
    train_dataset = train_ds.concatenate(augmented)
    
    train_dataset = train_dataset.cache().prefetch(buffer_size = tf.data.AUTOTUNE)
    valid_dataset = valid_ds.cache().prefetch(buffer_size = tf.data.AUTOTUNE)
    """
    tf.keras.utils.set_random_seed(47)
    
    model = Model(INPUT_SHAPE)
    # model.model.summary()

    history = train(
        model,
        train=train_ds,
        epochs=20,
        verbose=1,
        validation=valid_ds
    )
    file_path = f"{TIME_STAMP}.json"
    
    model.model.save(f"saved_models/{TIME_STAMP}.keras")
    history = history.history
    
    data = {
        "description": "Important features: less dense layers, global average pooling 2d, and dropout",
        "history": history
    }
    with open(file_path, "w") as f:
        json.dump(data, f, indent=4)
        print(f"File '{file_path}' created and written to successfully.")
    
    # graphs
    plt.plot(history['loss'], label='train_loss')
    plt.plot(history['val_loss'], label='val_loss')
    plt.plot(history['auc'], label='train_auc')
    plt.plot(history['val_auc'], label='val_auc')
    plt.xlabel('Epoch')
    plt.title('Training and Validation AUC/Loss: Important features: less dense layers, global average pooling 2d, and dropout')
    plt.legend()
    plt.show()


if __name__ == "__main__":
    main()

   