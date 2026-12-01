# importing modules
import os, time
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import tensorflow as tf

# settings
APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.environ.get("CENSORAI_DATA", os.path.join(APP, "data"))   # train/val/test folders
OLD_MODEL = os.environ.get("CENSORAI_BASE_MODEL", os.path.join(APP, "safe_unsafe_model.keras"))   # v1 model to fine-tune
NEW_MODEL = os.path.join(APP, "safe_unsafe_model_v2.keras")
IMG_SIZE = (160, 160)
BATCH = 32
STEPS_PER_EPOCH = 500
VAL_STEPS = 80
EPOCHS = 6
UNFREEZE_LAST = 40
LR = 3e-5
TIME_LIMIT_MIN = 110

# labels: safe = 0, sexy = 0.5, unsafe = 1
LABEL = {"neutral": 0.0, "drawing": 0.0, "sexy": 0.5, "porn": 1.0, "hentai": 1.0}
# how many images from each folder in a batch
MIX = {"neutral": 0.32, "drawing": 0.18, "sexy": 0.16, "porn": 0.20, "hentai": 0.14}


# loading one image and resize
def load(path, label):
    img = tf.io.decode_jpeg(tf.io.read_file(path), channels=3)
    img = tf.image.resize(img, IMG_SIZE, method="bilinear")
    return img, label


# list of images of one folder
def class_stream(split, name, shuffle):
    files = tf.data.Dataset.list_files(f"{DATA_DIR}/{split}/{name}/*", shuffle=shuffle, seed=7)
    ds = files.map(lambda p: (p, tf.constant(LABEL[name])))
    return ds.repeat()


# creating the dataset (input pipeline)
def make_ds(split, shuffle=True):
    names = list(MIX)
    streams = [class_stream(split, n, shuffle) for n in names]
    ds = tf.data.Dataset.sample_from_datasets(streams, weights=[MIX[n] for n in names], seed=7)
    ds = ds.map(load, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.ignore_errors()
    return ds.batch(BATCH).prefetch(tf.data.AUTOTUNE)


# train and validation data
train_ds = make_ds("train")
val_ds = make_ds("val").take(VAL_STEPS).cache()

# model loading (old model)
model = tf.keras.models.load_model(OLD_MODEL)
# unfreeze last layers of mobilenetv2
base = next(l for l in model.layers if "mobilenetv2" in l.name)
base.trainable = True
for layer in base.layers[:-UNFREEZE_LAST]:
    layer.trainable = False
for layer in base.layers:
    if isinstance(layer, tf.keras.layers.BatchNormalization):
        layer.trainable = False

# compile the model
model.compile(optimizer=tf.keras.optimizers.Adam(LR),
              loss=tf.keras.losses.BinaryCrossentropy(),
              metrics=[tf.keras.metrics.BinaryAccuracy(name="acc")])

START = time.time()


# stop if training takes too long
class TimeLimit(tf.keras.callbacks.Callback):
    def on_epoch_end(self, epoch, logs=None):
        mins = (time.time() - START) / 60
        print(f"  [epoch {epoch + 1} done, {mins:.0f} min elapsed]", flush=True)
        if mins > TIME_LIMIT_MIN:
            print("Time limit reached - stopping.", flush=True)
            self.model.stop_training = True


# show progress while training
class Progress(tf.keras.callbacks.Callback):
    def on_epoch_begin(self, epoch, logs=None):
        self.epoch, self.t0 = epoch + 1, time.time()
        print(f"\n=== Epoch {self.epoch}/{EPOCHS} ===", flush=True)

    def on_train_batch_end(self, batch, logs=None):
        step = batch + 1
        if step % 25 == 0 or step == STEPS_PER_EPOCH:
            per = (time.time() - self.t0) / step
            left = per * (STEPS_PER_EPOCH - step) / 60
            bar = "#" * (20 * step // STEPS_PER_EPOCH)
            print(f"  epoch {self.epoch} [{bar:<20}] {step}/{STEPS_PER_EPOCH}  "
                  f"loss {logs['loss']:.4f}  acc {logs['acc']:.3f}  ~{left:.1f} min left", flush=True)

    def on_epoch_end(self, epoch, logs=None):
        print(f"  epoch {self.epoch} RESULT: train loss {logs['loss']:.4f} | "
              f"VAL LOSS {logs['val_loss']:.4f} (old model: 0.4625, lower = better)", flush=True)


# check old model first
print("Validation loss of the OLD model with the new labels:")
model.evaluate(val_ds, verbose=2)
# train the model and save the best one
model.fit(train_ds, steps_per_epoch=STEPS_PER_EPOCH, validation_data=val_ds, epochs=EPOCHS,
          verbose=0, callbacks=[
              Progress(),
              tf.keras.callbacks.ModelCheckpoint(NEW_MODEL, monitor="val_loss", save_best_only=True),
              tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=2),
              TimeLimit()])
print(f"Saved best model -> {NEW_MODEL}  ({(time.time() - START) / 60:.0f} min)", flush=True)
