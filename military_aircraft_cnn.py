import os
from pathlib import Path
import time
import json

import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping
import yaml
from sklearn.preprocessing import MultiLabelBinarizer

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

############ LOSS FUNCTION ############

# custom sigmoid focal cross-entropy loss function
@tf.keras.utils.register_keras_serializable() 
def sigmoid_focal_crossentropy(y_true, y_pred, gamma=2.0, alpha=0.9): # focusing parameter, class weighting
    y_true = tf.cast(y_true, tf.float32)
    # no infinities
    y_pred = tf.clip_by_value(y_pred, 1e-7, 1-1e-7)

    # binary cross-entropy --> computes separate loss for each label
    ce_loss = - (y_true * tf.math.log(y_pred) + (1 - y_true) * tf.math.log(1 - y_pred))

    # predicated probability of true value
    p_t = y_true * y_pred + (1 - y_true) * (1 - y_pred)
    # modulate loss by difficulty/uncertainty --> will focus on more difficult/uncertain
    focal_factor = tf.pow(1 - p_t, gamma)

    # upweight (increase loss factor) positives and downweight abundant negatives
    alpha_factor = y_true * alpha + (1 - y_true) * (1 - alpha)

    loss = alpha_factor * focal_factor * ce_loss
    # average weighted losses
    return tf.reduce_mean(loss)


############ MAKE MODEL ############

class Model():
    """Represent the CNN as an object."""
    def __init__(self, input_shape: (int, int, int)):
        """input_shape is expected to be channels last."""
        self.model = tf.keras.Sequential()
        # Small correction: Now use InputLayer instead of input_shape kwarg
        self.model.add(tf.keras.layers.InputLayer(shape = input_shape))
        self.model.add(tf.keras.layers.Conv2D(
            filters = 36, # output channels
            kernel_size = 12,
            strides = 4
        ))
        self.model.add(tf.keras.layers.Conv2D(
            filters = 104,
            kernel_size = 3,
            strides = 1
        ))
        self.model.add(tf.keras.layers.MaxPool2D(
            pool_size = 2,
            strides = 2
        ))
        self.model.add(tf.keras.layers.Conv2D(
            filters = 156,
            kernel_size = 2,
            strides = 1
        ))
        self.model.add(tf.keras.layers.MaxPool2D(
            pool_size = 3,
            strides = 2
        ))
        """
        self.model.add(tf.keras.layers.ZeroPadding2D(
            ((1, 1), (1, 1)),
            input_shape = input_shape, 
        ))
        """
        self.model.add(tf.keras.layers.Conv2D(
            filters = 156,
            kernel_size = 3,
            strides = 1,
            activation = "relu"
        ))
        self.model.add(tf.keras.layers.Flatten())
        self.model.add(tf.keras.layers.Dense(4096))
        self.model.add(tf.keras.layers.Dense(1024))
        self.model.add(tf.keras.layers.Dense(256))
        self.model.add(tf.keras.layers.Dense(83))

        self.optimizer = tf.keras.optimizers.Adam(learning_rate = 0.0001)
        self.loss = sigmoid_focal_crossentropy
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
    model = Model(INPUT_SHAPE)
    #model.model.summary()
    history = train(
        model,
        train=train_ds,
        epochs=20,
        verbose=1,
        validation=valid_ds
    )
    file_path = f"{TIME_STAMP}.json"
    
    model.model.save(f"saved_models/{TIME_STAMP}.keras")
    
    data = {
        "description": "Important features: custom sigmoid focal cross entropy loss function",
        "history": history.history
    }
    with open(file_path, "w") as f:
        json.dump(data, f, indent=4)
        print(f"File '{file_path}' created and written to successfully.")

if __name__ == "__main__":
    main()

    