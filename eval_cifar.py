"""Accuracy and per-layer block pruning of saved weights, CIFAR10 test set.
  BLOCK=8x16 python eval_cifar.py logs-X-sparse-0/my_weights.model [logs-X-sparse-0/checkpoint ...]
"""
import os, sys
DOCKERX = os.environ.get('DOCKERX', '/dockerx')
sys.path.insert(0, DOCKERX); sys.path.insert(0, os.path.join(DOCKERX, 'keras_applications'))
from collections import Counter
import numpy as np, tensorflow as tf
tf.config.experimental.enable_tensor_float_32_execution(False)
import tensorflow.keras as keras, keras.backend as K
from keras.datasets import cifar10
from keras_applications.resnet50 import ResNet50
from sparse_conv_2d import MakeItBlockSparse, SparseBlockConv2d, BLOCK_DIM

SUBSET = 2000

(_, _), (xte, yte) = cifar10.load_data()
xte = xte.astype('float32') / 255.0
yte = yte[:, 0]

inputs = keras.layers.Input(shape=(32, 32, 3))
model = MakeItBlockSparse(ResNet50(True, None, inputs, (32, 32, 3), classes=10, backend=K,
                                   layers=keras.layers, models=keras.models, utils=keras.utils), BLOCK_DIM)


def pruning_table(f):
    print("RESULT %s pruning per layer (%dx%d blocks): zeroed blocks / blocks, CIN->COUT" % ((f,) + BLOCK_DIM))
    pruned = total = 0
    for l in model.layers:
        if type(l) != SparseBlockConv2d:
            continue
        g = l.gamma.numpy()
        k = l.kernel.shape
        zero = float((g == 0).mean())
        pruned += zero * np.prod(k); total += np.prod(k)
        print("RESULT   %-16s %4d->%-4d blocks %5d  zeroed %6.2f %%" % (l.name, k[2], k[3], g.size, 100 * zero))
    print("RESULT %s all SparseBlockConv2d weights: %.2f %% zeroed (%d of %d)" % (f, 100 * pruned / total, pruned, total))


snap = {}
for f in sys.argv[1:]:
    model.load_weights(os.path.join(DOCKERX, f)).expect_partial()
    p = model.predict(xte, batch_size=500, verbose=0)
    pred = p.argmax(1)
    nll = -np.log(np.maximum(p[np.arange(len(yte)), yte], 1e-12))
    top5 = (np.argsort(p, 1)[:, -5:] == yte[:, None]).any(1).mean()
    print("RESULT %-34s acc[:%d] %.4f | acc[%d] %.4f | top5 %.4f | loss %.4f" % (
        f, SUBSET, (pred[:SUBSET] == yte[:SUBSET]).mean(), len(yte), (pred == yte).mean(), top5, nll.mean()), flush=True)
    pruning_table(f)
    # by position: variable names are not unique after MakeItBlockSparse
    snap[f] = [v.numpy() for v in model.variables]

# variables that differ between file 1 and 2, 3 and 4, ...
names = [v.name.split('/')[-1].split(':')[0] for v in model.variables]
fs = list(snap)
for a, b in zip(fs[0::2], fs[1::2]):
    diff = [i for i in range(len(names)) if not np.array_equal(snap[a][i], snap[b][i])]
    print("RESULT %s vs %s: %d variables differ: %s" % (a, b, len(diff), dict(Counter(names[i] for i in diff))))
