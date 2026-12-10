"""Test accuracy (inference mode, TF32 off as in compare_estimators2.py) of saved weight files,
on the first 2000 CIFAR test images (same subset as the earlier 0.400) and on all 10000.
Also: which variables differ between my_weights.model and checkpoint of the same folder.
Args: paths relative to $DOCKERX (default /dockerx), e.g. logs-xsjfislx31/my_weights.model

Example : python eval_acc.py logs-testing-sparse-0/my_weights.model logs-testingFast-sparse-0/my_weights.model logs-testingL1-sparse-0/my_weights.model
"""
import os, sys
DOCKERX = os.environ.get('DOCKERX', '/dockerx')
sys.path.insert(0, DOCKERX); sys.path.insert(0, os.path.join(DOCKERX, 'keras_applications'))
import numpy as np, tensorflow as tf
tf.config.experimental.enable_tensor_float_32_execution(False)
import tensorflow.keras as keras, keras.backend as K
from keras_applications.resnet50 import ResNet50 as Model
from sparse_conv_2d import MakeItBlockSparse
from keras.datasets import cifar10

inputs = keras.layers.Input(shape=(32, 32, 3))
model = MakeItBlockSparse(Model(True, None, inputs, (32, 32, 3), classes=10, backend=K,
                                layers=keras.layers, models=keras.models, utils=keras.utils))
(_, _), (xte, yte) = cifar10.load_data()
xte = xte.astype('float32') / 255.0; yte = yte[:, 0]

snap = {}
for f in sys.argv[1:]:
    model.load_weights(os.path.join(DOCKERX, f)).expect_partial()
    p = model.predict(xte, batch_size=500, verbose=0)
    pred = p.argmax(1)
    nll = -np.log(np.maximum(p[np.arange(len(yte)), yte], 1e-12))
    print("RESULT %-34s acc[:2000] %.4f | acc[10000] %.4f | loss[10000] %.4f" % (
        f, (pred[:2000] == yte[:2000]).mean(), (pred == yte).mean(), nll.mean()), flush=True)
    # keyed by position: MakeItBlockSparse builds the new conv layers outside their
    # name scope, so many variables share a name like 'hessian:0'
    snap[f] = [v.numpy() for v in model.variables]
names = [v.name.split('/')[-1].split(':')[0] for v in model.variables]

# what differs between files of the same folder
from collections import Counter
fs = list(snap)
for a, b in zip(fs[0::2], fs[1::2]):
    diff = [i for i in range(len(names)) if not np.array_equal(snap[a][i], snap[b][i])]
    print("RESULT %s vs %s: %d variables differ: %s" % (a, b, len(diff), dict(Counter(names[i] for i in diff))))
