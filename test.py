import tensorflow as tf
import tensorflow.keras   as keras
from tensorflow.keras.utils import to_categorical
import math
import numpy as np
import keras.backend as K
from keras.callbacks import LambdaCallback
from copy import deepcopy
from sparse_conv_2d import SparseBlockConv2d
from keras_applications.sparseresnet50 import ResNet50
from run_folders import new_folders, load_source

## None: dense training from scratch
## "logs-xsjfislx31-dense-0": continue training the model saved in folder.
## Either way outputs a new pair of folders logs-<MACHINE>-dense-<ID>
## and logs-<MACHINE>-sparse-<ID>
LOAD_FROM = None # "logs-xsjfislx31-dense-0"
#from keras_applications.resnet50 import ResNet50

def check(model2, step : bool = False ):
    for l in model2.layers:
        if type(l) == SparseBlockConv2d:
            w = l.get_weights()[1]
            if not l.sparse_training or  (w.shape[0]==1 and w.shape[1]==1):
                continue
            print("Layer %s weight shape %s " % (l.name, str(w.shape)))
            la = l.get_weights()[0]
            M = np.max(la)
            m = np.min(la)
            print("Gamma   Max %f and Min %f Range %f " % (M,m, M-m ))
            w = l.get_weights()[1]
            M = np.max(w)
            m = np.min(w)
            print("Weights Max %f and Min %f Range %f" % (M,m,M-m))

            ## this will print statistics per row and overall
            l.comp_volumes_per_row(verbose=False)

            if step:
                import pdb;
                pdb.set_trace()
    

def resize_with_crop(image, label):
    i = image
    i = tf.cast(i, tf.float32)
    i = tf.image.resize_with_crop_or_pad(i, 224, 224)
    i = tf.keras.applications.resnet50.preprocess_input(i)
    return (i, label)

            
IMAGENET = True
CIFAR = False

def boom(model2, opt, train_ds,val_ds, x : int = 1 ):
        

    model2.compile(optimizer=opt,
                   loss=tf.keras.losses.SparseCategoricalCrossentropy(), 
                   metrics=['accuracy'])
    
    print("Evaluate")
    result = model2.evaluate(val_ds, verbose = 2)

    # every dense training saves to its own new pair of folders: no trained model is overwritten. 
    # test_user.py works on the sparse one and leaves the dense one alone
    logs, logs_sparse = new_folders(machine, ("dense", "sparse"))
    print("saving to", logs, "and", logs_sparse)
    checkpoint_filepath = logs+'/checkpoint'
    model_checkpoint_callback = tf.keras.callbacks.ModelCheckpoint(
        filepath=checkpoint_filepath,
        save_weights_only=True,
        monitor='val_accuracy',
        mode='max',
        save_best_only=True)


    print("Train", os.environ["EPOCH"])
    epoch = int(os.environ["EPOCH"]) if "EPOCH" in os.environ else 30
    epoch *=x 
    model2.fit(
        train_ds,
        epochs=epoch,
        validation_data = val_ds,
        verbose = 2,
        callbacks = [model_checkpoint_callback],#[print_weights]
    )
    # You can also evaluate or predict on a dataset.

    print("saving the model")
    model2.save_weights(logs+"/my_weights.model")
    model2.save_weights(logs_sparse+"/my_weights.model")   # starting point of test_user.py
    #import pdb; pdb.set_trace()
    #check(model2)

    print("Evaluate")
    result = model2.evaluate(val_ds)
    print(result)
    Z = dict(zip(model2.metrics_names, result if type(result) is list else [result]))
    print(Z)


if __name__ == "__main__":

    import os
    machine = os.environ['MACHINE']
    OPT     = os.environ['IMAGENET_OPT']

    
    BLOCK   = os.environ['BLOCK'] if 'BLOCK' in os.environ else "8x8"
    if BLOCK == "8x8":
        from keras_applications.sparseresnet50 import ResNet50
    elif BLOCK == "4x4":
        from keras_applications.sparseresnet50_4x4 import ResNet50
    elif BLOCK == "4x8":
        from keras_applications.sparseresnet50_4x8 import ResNet50
    elif BLOCK == "8x4":
        from keras_applications.sparseresnet50_8x4 import ResNet50
    else:
        from keras_applications.sparseresnet50 import ResNet50
    print("MACHINE", machine)
    
    load_dir, weights = None, None                  # from scratch
    if LOAD_FROM is not None:
        load_dir, weights = load_source(LOAD_FROM)

    if CIFAR:
        from keras.datasets import cifar10

        #import pdb; pdb.set_trace()
        # load dataset
        (x_train, y_train),(x_test, y_test) = cifar10.load_data()
        # keep integer labels: the loss is SparseCategoricalCrossentropy,
        # which expects class indices, not one-hot vectors
        #y_train = to_categorical(y_train)
        #y_test = to_categorical(y_test)
        # convert from integers to floats
        x_train = x_train.astype('float32')
        x_test = x_test.astype('float32')
        # normalize to range 0-1
        x_train = x_train / 255.0
        x_test = x_test / 255.0
        print(x_test.shape)
        print(y_test.shape)
        # from_tensor_slices yields single samples (32,32,3); the model
        # expects batches (None,32,32,3), so the datasets must be batched.
        #
        # shuffle(10000): model.fit() does NOT shuffle a tf.data.Dataset (its
        #   shuffle= argument is ignored for datasets). The ImageNet path gets
        #   shuffling for free from image_dataset_from_directory (shuffle=True
        #   by default), so we add it here to keep the same behaviour.
        #   tf.data keeps a buffer of 10000 samples and draws randomly from it,
        #   10000 of the 50000 images is an approximate shuffle
        #   the valset is not shuffled since order does not change evaluation.
        BATCH = int(os.environ.get("BATCH", 128))
        train_ds = tf.data.Dataset.from_tensor_slices((x_train, y_train)) \
                     .shuffle(10000).batch(BATCH).prefetch(tf.data.AUTOTUNE)
        val_ds   = tf.data.Dataset.from_tensor_slices((x_test, y_test)) \
                     .batch(BATCH).prefetch(tf.data.AUTOTUNE)



    if   IMAGENET :

        data_dir = os.environ['IMAGENET']
        BATCH = int(os.environ.get("BATCH", 128))   # 128 may not fit a 12 GB GPU at 224x224
        print("reading training set")
        train_ds = tf.keras.preprocessing.image_dataset_from_directory(
            data_dir+"/train/", 
            #subset="training",
            seed = 123,
            label_mode = 'int',
            image_size=(224, 224),
            batch_size=BATCH
        )
        # Preprocess the images; prefetch: prepare the next batches during the GPU step
        train_ds = train_ds.map(resize_with_crop).prefetch(tf.data.AUTOTUNE)
        #train_ds = train_ds[0:50000]

        print("reading validation set")
        val_ds = tf.keras.preprocessing.image_dataset_from_directory(
            data_dir+"/val",
            #subset="validation",
            label_mode = 'int',
            image_size=(224, 224),
            batch_size=BATCH
        )
        val_ds = val_ds.map(resize_with_crop).prefetch(tf.data.AUTOTUNE)
        
        
        
    #batch_size = len(x_train)//500
    
    # summarize loaded dataset
    #print('Train: X=%s, y=%s' % (x_train.shape, y_train.shape))
    #print('Test: X=%s, y=%s' % (x_test.shape, y_test.shape))
    #Train: X=(50000, 32, 32, 3), y=(50000, 1)
    #Test: X=(10000, 32, 32, 3), y=(10000, 1)
    # one hot encode target values
    

    #    import pdb; pdb.set_trace()
    
    if CIFAR:
        print("CIFAR")
        inputs = keras.layers.Input(shape=(32,32,3))
        model2 = ResNet50(
            True,
            None,inputs,(32,32,3),
            classes = 10,
            backend=K,
            layers = keras.layers,
            models = keras.models,
            utils   = keras.utils
        )
    if IMAGENET:
        print("IMAGENET MODEL")
        inputs = keras.layers.Input(shape=(224,224,3))
        model2 = ResNet50(
            True,
            'imagenet' if weights is None else None, #None,
            inputs,(224,224,3),
            classes = 1000,
            sparse_training = False if weights is None else True,
            backend=K,
            layers = keras.layers,
            models = keras.models,
            utils   = keras.utils
        )
        
    if weights is not None:
        print("reading the weights", os.path.join(load_dir, weights))
        model2.load_weights(os.path.join(load_dir, weights))
        #check(model2)
        #import pdb; pdb.set_trace()


    print_weights = LambdaCallback(
        on_epoch_end=lambda batch,
        logs: print([ l.get_weights() for l in model2.layers]))

    print("Compile")

    if OPT == 'ADAM':
        print("ADAM")
        opt = keras.optimizers.Adam(learning_rate=0.001)
        boom(model2, opt, train_ds,val_ds)

    elif OPT == 'SGD':
        print("SGD")
        opt = keras.optimizers.SGD(learning_rate=0.001)
        boom(model2, opt, train_ds,val_ds)
    elif OPT == "MIX":
        print("MIX")
        opt2 = keras.optimizers.SGD(learning_rate=0.001)
        opt1 = keras.optimizers.Adam(learning_rate=0.001)
        print("ADAM")
        boom(model2, opt1, train_ds,val_ds)
        print("SGD")
        boom(model2, opt2, train_ds,val_ds,x=5)

    if False and weights is not None:
        check(model2)
        

