import os
import tensorflow as tf
import tensorflow.keras   as keras
from tensorflow.keras.utils import to_categorical
import math
import numpy as np
import keras.backend as K
from keras.callbacks import LambdaCallback
from copy import deepcopy
from sparse_conv_2d import SparseBlockConv2d, MakeItBlockSparse, \
    check, set_block_sparsity,set_block_sparsity_priority,MakeItBackToDense, GradientGradient
from run_folders import load_source, latest

## The sparse folder to work on that will be overwritten
## None: the newest logs-<MACHINE>-sparse-<ID>.
LOAD_FROM = None

PRUNE_SCHEDULE = os.environ.get('PRUNE_SCHEDULE', 'gradual')
if PRUNE_SCHEDULE not in ('gradual', 'priority'):
    raise ValueError("PRUNE_SCHEDULE=%s, expected gradual or priority" % PRUNE_SCHEDULE)

## Fine-tuning recipe, ImageNet only (CIFAR always uses keras):
##   keras: the runs so far. SGD lr 0.001 without momentum, images squashed to
##          224x224, no augmentation.
##   torch: a usual PyTorch fine-tuning. SGD momentum 0.9, cosine decay of LR to 0,
##          weight decay, random crop + flip, center-crop validation.
RECIPE = os.environ.get('RECIPE', 'keras')
if RECIPE not in ('keras', 'torch'):
    raise ValueError("RECIPE=%s, expected keras or torch" % RECIPE)

#from keras_applications.sparseresnet50 import ResNet50
#from keras_applications.resnet50 import ResNet50


    
mirrored_strategy = tf.distribute.MirroredStrategy()

class SparseModel(keras.callbacks.Callback):
    """Stop training when the loss is at its min, i.e. the loss stops decreasing.

    Arguments:
        patience: Number of epochs to wait after min has been hit. After this
        number of no improvement, training stops.
    """

    def __init__(self, X_test):
        self.qtest = X_test
    def on_epoch_begin(self, epoch, logs=None):
        HESSIAN = False
        ZEROS   = False
        machine = os.environ['MACHINE']
        #if 'HESSIAN'  in os.environ :
        #    HESSIAN = True
        if 'ZEROS'  in os.environ :
            ZEROS = True
        
        if HESSIAN:#deactivated
            from hessian import  HessianMetrics, GradientTwo, GradientTwoFast
            from fit import  FITMetrics, Gradient
            
            # all layers in one pass; GradientTwo: one layer at a time, less memory. 
            # GradientTwoFast currently breaks : eager mode+tf jacobian 
            G = GradientTwoFast(self.model,self.qtest,False,
                            #sub_batch = int(os.environ.get("HESSIAN_SUB_BATCH", 8))
                            #True if machine == "xsjfislx31" else False
            )
            R = G.trace_hack_paolo(save_trace=True)
        if ZEROS:
            row_sparse = 1 
            if 'COL_SPARSE' in os.environ:
                row_sparse = 1 
            elif 'ROW_SPARSE' in os.environ:
                row_sparse = 0 
            elif 'BLOCK_SPARSE' in os.environ:
                row_sparse = 2
            
            if PRUNE_SCHEDULE == 'gradual':
                #import pdb; pdb.set_trace()

                set_block_sparsity(self.model, None, False ,False,row_sparse)
            else: # 'priority'
                set_block_sparsity_priority(self.model, 0.5,row_sparse)
#                set_block_sparsity(self.model, None, False ,False,row_sparse)            
    
            
IMAGENET = True
CIFAR = False
DENSE=False

def boom(model2, opt, train_ds,val_ds, x : int = 1, data_dir = "/imagenet", shape = (224,224) ):

    print("Evaluate")
    result = model2.evaluate(val_ds, verbose = 1) #2 if 'ZEROS' in os.environ else 1)

    print("saving to", logs)

    checkpoint_filepath = logs+'/checkpoint'
    model_checkpoint_callback = tf.keras.callbacks.ModelCheckpoint(
        filepath=checkpoint_filepath,
        save_weights_only=True,
        monitor='val_accuracy',
        mode='max',
        save_best_only=True)
    #import pdb; pdb.set_trace()
    C = [ model_checkpoint_callback]
    if 'HESSIAN'  in os.environ or 'ZEROS' in os.environ:
        qtest = hessian_ds.take(200)#is deactivated for now in on_epoch_begin

        C.append(SparseModel(qtest))
    if IMAGENET and RECIPE == 'torch':
        # learning rate reached at the end of each epoch (cosine schedule)
        C.append(LambdaCallback(on_epoch_end = lambda epoch, logs: print(
            "lr", K.get_value(model2.optimizer.learning_rate), flush = True)))

    print("Train", os.environ["EPOCH"])
    epoch = int(os.environ["EPOCH"]) if "EPOCH" in os.environ else 30
    epoch *=x

    
    model2.fit(
        train_ds,
        epochs=epoch,
        validation_data = val_ds,
        verbose = 2 if 'ZEROS' in os.environ else 1,
        callbacks = C,
    )


    if 'HESSIAN'  in os.environ:
        hessian_computed = False
        for layer in model2.layers:
            if  type(layer) in [SparseBlockConv2d ] and layer.get_hessian() != 1.0:
                hessian_computed = True
                #import pdb; pdb.set_trace()
                break
        hessian_computed = False
        #import pdb; pdb.set_trace()
        print(hessian_computed)
        
        if not hessian_computed:
            from hessian import  HessianMetrics, GradientTwo, GradientTwoFast
            from fit import  FITMetrics, Gradient

            # post-training Hessian: per-layer trace stored with
            # set_hessian(), then used by set_block_sparsity() next python test_user.py
            qtest = hessian_ds.take(HESSIAN_BATCHES)
            if False:
                # Fisher/Information
                F = FITMetrics(model2, qtest)
                R = F.trace_hack_paolo(save_gradient=True)
            
        
            else: # True :

                # GradientTwoFast all layers in one pass; GradientTwo: one layer at a time, less memory
                G = GradientTwoFast(model2,qtest,False,
                                #sub_batch = int(os.environ.get("HESSIAN_SUB_BATCH", 8))
                                #True if machine == "xsjfislx31" else False#DECIDES IF EVERY LAYER OR ONLY ONE
                )
                R = G.trace_hack_paolo(save_trace=True)
            if False :
                # gradient information about this solution point 
                G2 = Gradient(model2,qtest)
                R2 = G2.trace_hack_paolo()


            print(R)
            #import pdb; pdb.set_trace()
            
                
    print("saving the model")
    model2.save_weights(logs+"/my_weights.model")
    



    
if __name__ == "__main__":

    import os
    machine = os.environ['MACHINE']
    OPT     = os.environ['IMAGENET_OPT']
    
    row_sparse = 1 
    if 'COL_SPARSE' in os.environ:
        row_sparse = 1 
    elif 'ROW_SPARSE' in os.environ:
        row_sparse = 0 
    elif 'BLOCK_SPARSE' in os.environ:
        row_sparse = 2 
    
    DENSE = False
    try:
        DENSE = os.environ['DENSE']
        DENSE = True
    except:
        DENSE = False
    try:
        MODEL  = os.environ['MODEL']
        shapes = eval(os.environ['SHAPES'])
    except:
        MODEL  = 'resnet50'
        shapes = (32,32) if CIFAR else (224,224)

    data_dir   = os.environ['IMAGENET'] if 'IMAGENET' in os.environ else "/imagenet"
    hessian_ds = None
    # number of 32-image batches for the hessian estimate (original: 500)
    HESSIAN_BATCHES = int(os.environ['HESSIAN_BATCHES']) if 'HESSIAN_BATCHES' in os.environ else 50


        
    if MODEL == 'resnet50':
        from keras_applications.resnet50 import ResNet50 as Model
    elif MODEL == 'inceptionv3':
        from keras_applications.inception_v3 import InceptionV3 as Model
    else:
        exit(-1)

    x,y = shapes
    print(shapes)
    #import pdb; pdb.set_trace()
    def resize_with_crop(image, label):
        i = image
        i = tf.cast(i, tf.float32)
        i = tf.image.resize_with_crop_or_pad(i, x, y)
        i = tf.keras.applications.resnet50.preprocess_input(i)
        return (i, label)

    print("MACHINE", machine)
    
    # Load from and save back to the same sparse folder; the dense one is never touched
    names = ("my_weights.model", "my_weights_dense.model") if DENSE else ("my_weights.model",)
    if LOAD_FROM is not None:
        load_dir, weights = load_source(LOAD_FROM, names)
    else:
        _, load_dir, weights = latest(machine, "sparse", names)
        if load_dir is None:
            raise FileNotFoundError("no logs-%s-sparse-<ID> folder: run test.py first" % machine)
    if "-dense-" in os.path.basename(os.path.normpath(load_dir)):
        raise ValueError("%s is a dense folder, test_user.py would overwrite it" % load_dir)
    logs = load_dir

    if CIFAR:
        from keras.datasets import cifar10

        # load dataset
        (x_train, y_train), (x_test, y_test) = cifar10.load_data()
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
        #  shuffle(10000): model.fit() does NOT shuffle a tf.data.Dataset (its
        #   shuffle= argument is ignored for datasets). The ImageNet path gets
        #   shuffling for free from image_dataset_from_directory (shuffle=True
        #   by default), so we add it here to keep the same behaviour.
        BATCH = int(os.environ.get("BATCH", 128))
        train_ds = tf.data.Dataset.from_tensor_slices((x_train, y_train)) \
                     .shuffle(10000).batch(BATCH).prefetch(tf.data.AUTOTUNE)
        val_ds   = tf.data.Dataset.from_tensor_slices((x_test, y_test)) \
                     .batch(BATCH).prefetch(tf.data.AUTOTUNE)
        # hessian_ds: the sample set for the Hessian estimate (GradientTwo in
        #   hessian.py). It is separate from train_ds because:
        #   - GradientTwo divides the loss and the second derivative by the
        #     batch size, so the batch size changes the per-layer values that
        #     set_block_sparsity() ranks; 32 keeps the original value.
        #   - take(HESSIAN_BATCHES=500) * 128 would exceed the 50000 CIFAR images and
        #     take() would silently return only 391.
        #   The seed makes the sample sequence reproducible between runs, but
        #   it still reshuffles on each pass (once per layer).
        hessian_ds = tf.data.Dataset.from_tensor_slices((x_train, y_train)) \
                       .shuffle(10000, seed = 1024-1).batch(32)


    if   IMAGENET and RECIPE == 'torch':
        # The PyTorch ImageNet pipeline (torchvision transforms https://github.com/pytorch/examples/blob/main/imagenet/main.py):
        #   train: short side resized to 256 (aspect ratio kept), 
        # random 224x224 crop, random horizontal flip.
        #   val : short side resized to 256, center 224x224 crop.
        # image_dataset_from_directory (keras recipe, below) squashes the whole image to 224x224.
        data_dir = os.environ['IMAGENET']
        BATCH = int(os.environ.get("BATCH", 192))
        TRAIN_BATCH = 192
        RESIZE = 256   # torchvision Resize(256) before the 224 crop (this does 5% accuracy diff?)

        def imagenet_files(d):
            """(paths, labels) of the images in d/<class>/. Labels are the index of the
            class folder in sorted order (000..999), as image_dataset_from_directory."""
            classes = sorted(c for c in os.listdir(d) if os.path.isdir(os.path.join(d, c)))
            paths, labels = [], []
            for label, c in enumerate(classes):
                for f in sorted(os.listdir(os.path.join(d, c))):
                    if f.lower().endswith(('.bmp', '.gif', '.jpeg', '.jpg', '.png')):
                        paths.append(os.path.join(d, c, f))
                        labels.append(label)
            print("Found %d files belonging to %d classes." % (len(paths), len(classes)))
            return paths, labels

        def load_resized(path):
            """RGB image, float32 0..255, short side resized to RESIZE (aspect ratio kept)"""
            image = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
            hw = tf.cast(tf.shape(image)[:2], tf.float32)
            size = tf.cast(tf.round(hw * RESIZE / tf.reduce_min(hw)), tf.int32)
            return tf.image.resize(image, size)   # bilinear, as image_dataset_from_directory

        def train_map(path, label):
            image = tf.image.random_crop(load_resized(path), (x, y, 3))#(this does 5% accuracy diff?)
            image = tf.image.random_flip_left_right(image)
            return tf.keras.applications.resnet50.preprocess_input(image), label

        def eval_map(path, label):
            image = tf.image.resize_with_crop_or_pad(load_resized(path), x, y)   # center crop
            return tf.keras.applications.resnet50.preprocess_input(image), label

        # the shuffles act on the file paths, before decoding, so cheaper
        print("reading training set", data_dir+"/train/")
        tp, tl = imagenet_files(data_dir+"/train/")
        train_ds = tf.data.Dataset.from_tensor_slices((tp, tl)) \
                     .shuffle(len(tp), seed = 123, reshuffle_each_iteration = True) \
                     .map(train_map, num_parallel_calls = tf.data.AUTOTUNE) \
                     .batch(TRAIN_BATCH).prefetch(tf.data.AUTOTUNE)
        
        print("reading validation set", data_dir+"/val")
        vp, vl = imagenet_files(data_dir+"/val")
        val_ds = tf.data.Dataset.from_tensor_slices((vp, vl)) \
                   .map(eval_map, num_parallel_calls = tf.data.AUTOTUNE) \
                   .batch(BATCH).prefetch(tf.data.AUTOTUNE)

        # hessian_ds: the train files (no second listing) without augmentation, as val_ds.
        #   Batch 32 and seed as in the keras recipe.
        hessian_ds = tf.data.Dataset.from_tensor_slices((tp, tl)) \
                       .shuffle(len(tp), seed = 1024-1) \
                       .map(eval_map, num_parallel_calls = tf.data.AUTOTUNE) \
                       .batch(32)
        
        STEPS_PER_EPOCH = math.ceil(len(tp) / TRAIN_BATCH)   # for the learning rate schedule

    elif IMAGENET :

        data_dir = os.environ['IMAGENET']
        BATCH = int(os.environ.get("BATCH", 192))
        print("reading training set",data_dir+"/train/")
        train_ds = tf.keras.preprocessing.image_dataset_from_directory(
            data_dir+"/train/", 
            #subset="training",
            seed = 123,
            label_mode = 'int',
            image_size=(x, y),
            #batch_size=128
            batch_size= 192
        )

        options = tf.data.Options()
        options.experimental_distribute.auto_shard_policy = tf.data.experimental.AutoShardPolicy.FILE
        train_ds = train_ds.with_options(options)
        
        # Preprocess the images
        train_ds = train_ds.map(resize_with_crop).prefetch(tf.data.AUTOTUNE)
        #train_ds = train_ds[0:50000]

        print("reading validation set", data_dir+"/val")
        val_ds = tf.keras.preprocessing.image_dataset_from_directory(
            data_dir+"/val",
            #subset="validation",
            label_mode = 'int',
            image_size=(x, y),
            batch_size=BATCH
        )

        val_ds = val_ds.with_options(options)
        val_ds = val_ds.map(resize_with_crop).prefetch(tf.data.AUTOTUNE)

        # hessian_ds: the ImageNet sample set for the Hessian estimate, but for CIFAR.
        print("reading hessian set", data_dir+"/train/")
        hessian_ds = tf.keras.preprocessing.image_dataset_from_directory(
            data_dir+"/train/",
            seed = 1024-1,
            label_mode = 'int',
            image_size=(x, y),
            batch_size=32
        ).map(resize_with_crop)


    if CIFAR:
        print("CIFAR MODEL")
        inputs = keras.layers.Input(shape=(x,y,3))

        with mirrored_strategy.scope():
            original_model = Model(
                True,
                None, # no imagenet weights for 32x32 / 10 classes
                inputs,(x,y,3),
                classes = 10,
                backend=K,
                layers = keras.layers,
                models = keras.models,
                utils   = keras.utils
            )

            opt = keras.optimizers.SGD(learning_rate=0.001)
            loss = tf.keras.losses.SparseCategoricalCrossentropy()

            model2 = MakeItBlockSparse(original_model)
            model2.compile(optimizer=opt,
                          loss=loss,
                          metrics=['accuracy'])

    if IMAGENET:
        print("IMAGENET MODEL")
        inputs = keras.layers.Input(shape=(x,y,3))


        with mirrored_strategy.scope():
            #if True:
            original_model = Model(
                True,
                'imagenet' if weights is None else None, #None,
                inputs,(x,y,3),
                classes = 1000,
                backend=K,
                layers = keras.layers,
                models = keras.models,
                utils   = keras.utils
            )

            # boom() ignores its opt argument: this optimizer is the one used for training
            if RECIPE == 'torch':
                # Momentum 0.9. The learning rate decays from LR to 0 (cosine) over the
                # EPOCH epochs of this call, so the whole fine-tuning must run in ONE call.
                # Keras weight decay is decoupled (w -= lr*wd*w): 1e-3 is about
                # PyTorch's coupled weight_decay=1e-4 with momentum 0.9.
                LR = float(os.environ.get('LR', 0.01))
                epochs = int(os.environ["EPOCH"]) if "EPOCH" in os.environ else 30
                schedule = keras.optimizers.schedules.CosineDecay(
                    LR, max(1, epochs * STEPS_PER_EPOCH))
                opt = keras.optimizers.SGD(learning_rate=schedule, momentum=0.9,
                                           weight_decay=1e-3)
            else:
                opt = keras.optimizers.SGD(learning_rate=0.001)
            loss = tf.keras.losses.SparseCategoricalCrossentropy()


            
            #import pdb; pdb.set_trace()
            model2 = MakeItBlockSparse(original_model)
            #model2 = original_model
            model2.compile(optimizer=opt,
                          loss=loss, 
                          metrics=['accuracy'])
        
            #model2 = original_model
        
        #model2.summary()
        #
        
    if weights is not None:
        print("reading the weights", os.path.join(load_dir, weights))
        model2.load_weights(os.path.join(load_dir, weights))
    else:
        print("no saved model found, starting from scratch")
        #check(model2)
        #model2.summary()
        #import pdb; pdb.set_trace()



    hessian_computed = False
    if 'HESSIAN'  in os.environ:
        for layer in model2.layers:
            if  type(layer) in [SparseBlockConv2d ] and layer.get_hessian() != 1.0:
                hessian_computed = True
                #import pdb; pdb.set_trace()
                break
            
    #hessian_computed = False
    
    
    #import pdb; pdb.set_trace()
    
    if False and (not 'HESSIAN'  in os.environ or  hessian_computed) and 'ZEROS' in os.environ:
        #set_block_sparsity(model2, None, False ,False,row_sparse)
        set_block_sparsity_priority(model2, 0.5,row_sparse)

        #model2.summary()
        #import pdb; pdb.set_trace()



    print_weights = LambdaCallback(
        on_epoch_end=lambda batch,
        logs: print([ l.get_weights() for l in model2.layers]))

    print("Compile")
    #Does not matter, the optimizer is in model2.compile
    if OPT == 'ADAM':
        print("ADAM")
        opt = keras.optimizers.Adam(learning_rate=0.001)
        boom(model2, opt, train_ds,val_ds,1,data_dir,shapes)

    elif OPT == 'SGD':
        print("SGD")
        opt = keras.optimizers.SGD(learning_rate=0.001)
        boom(model2, opt, train_ds,val_ds,1,data_dir,shapes)
    elif OPT == "MIX":
        print("MIX")
        opt2 = keras.optimizers.SGD(learning_rate=0.001)
        opt1 = keras.optimizers.Adam(learning_rate=0.001)
        print("ADAM")
        boom(model2, opt1, train_ds,val_ds,1,data_dir,shapes)
        print("SGD")
        boom(model2, opt2, train_ds,val_ds,5,data_dir,shapes)

    if False and weights is not None:
        check(model2)
        
    if DENSE :
        model3 = MakeItBackToDense(model2)
        model3.save_weights(logs+"/my_weights_dense.model")
                
