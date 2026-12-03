import numpy as np
import tensorflow as tf
from tensorflow.python.util import nest
from tensorflow.python.keras import backend
from tensorflow.python.ops import gradients

from sparse_conv_2d import SparseBlockConv2d

class HessianMetrics:
    """
    Class for computing Hessian metrics:
        - The top 1 (k) eigenvalues of the Hessian
        - The top 1 (k) eigenvectors of the Hessian
        - The trace of the Hessian
    """

    def __init__(self, model,  ds):
        """
        model: Keras model
        loss_fn: loss function
        x: input data
        y: target data

        NOTE: For now, just operates on a single batch of data
        """
        self.model = model
        self.ds = ds
        self.x = [ i[0] for i in ds]
        self.y = [ i[1] for i in ds]
        self.batch_size = self.x[0].shape[0]
        #self.batched_x = tf.data.Dataset.from_tensor_slices(self.x).batch(batch_size)
        #self.batched_y = tf.data.Dataset.from_tensor_slices(self.y).batch(batch_size)
        self.layer_indices = self.get_layers_with_trainable_params(model)
        np.random.seed(83158011)

    def get_layers_with_trainable_params(self, model):
        """
        Get the indices of the model layers that have trainable parameters
        """
        layer_indices = []
        for i, layer in enumerate(model.layers):
            if len(layer.trainable_variables) > 0 and type(layer) in [SparseBlockConv2d or tf.keras.layers.Conv2D]:
                layer_indices.append(i)
        return layer_indices

    def hessian_vector_product_hack_paolo(self, v, super_layer_idx=None):
        """
        Compute the Hessian vector product of Hv, where
        H is the Hessian of the loss function with respect to the model parameters
        v is a vector of the same size as the model parameters

        Based on: https://github.com/tensorflow/tensorflow/blob/47f0e99c1918f68daa84bd4cac1b6011b2942dac/tensorflow/python/eager/benchmarks/resnet50/hvp_test.py#L62
        """
        # Compute the gradients of the loss function with respect to the model parameters
        params = [
            v
            for v in self.model.layers[super_layer_idx].trainable_variables
        ]
        num_data = 0
        #import pdb;
        temp_hv = [tf.zeros_like(p) for p in params]
        for ds in self.ds:
            with tf.GradientTape() as outer_tape:
                with tf.GradientTape() as inner_tape:

                    loss = self.model.loss( ds[1],self.model(ds[0],training=True))
                    
                grads = inner_tape.gradient(loss, params)

            hv = outer_tape.gradient(grads, params, output_gradients=v)
            
            #  pdb.set_trace()
            temp_hv = [
                THv1 + Hv1 * float(self.batch_size) for THv1, Hv1 in zip(temp_hv, hv)
            ]
            num_data += self.batch_size
        temp_hv = [THv1 / float(num_data) for THv1 in temp_hv]
        eigenvalue = tf.reduce_sum(
            [tf.reduce_sum(THv1 * v1) for THv1, v1 in zip(temp_hv, v)]
        )
        # Compute the Hessian vector product
        return temp_hv, eigenvalue

    def trace_hack_paolo(self, max_iter=100, tolerance=1e-3):
        """
        Compute the trace of the Hessian using Hutchinson's method
        max_iter: maximimum number of iterations used to compute trace
        tolerance: tolerance for convergence
        """
        trace = 0.0
        trace_vhv = []
        layer_trace_vhv = []
        trace_weights = []
        for sl_i in self.layer_indices:
            super_layer = self.model.layers[sl_i]
            
            params = [
                v
                for v in self.model.layers[sl_i].trainable_variables
            ]
            curr = [ ]
            for i in range(max_iter):
                #while True:
                v = [np.random.uniform(size=p.shape) for p in params]
                # Generate Rademacher random variables
                for vi in v:
                    vi[vi < 0.5] = -1
                    vi[vi >= 0.5] = 1
                v = [tf.convert_to_tensor(vi, dtype=tf.dtypes.float32) for vi in v]
                # Compute the Hessian vector product
                hv,ei = self.hessian_vector_product_hack_paolo(v, super_layer_idx=sl_i)
                # Compute the trace
                curr_trace_vhv = [tf.reduce_sum(vi * hvi) for (vi, hvi) in zip(v, hv)]
                print(super_layer.name, curr_trace_vhv)
                curr.append(curr_trace_vhv[0])
                
            layer_trace_vhv.append(np.mean(curr))
            print(super_layer.name, layer_trace_vhv[-1],curr)
            super_layer.set_hessian(np.mean(curr))
        return np.mean(trace_vhv), layer_trace_vhv




class GradientTwo:
    def __init__(self, model,  ds, step : bool = True, sparse_rate : int = 0.5):
        """
        model: Keras model
        loss_fn: loss function
        x: input data
        y: target data

        NOTE: For now, just operates on a single batch of data
        """
        self.model = model
        self.ds = ds
        self.sparse_rate = sparse_rate
        self.step = step
        self.loss = model.loss #tf.keras.losses.SparseCategoricalCrossentropy(reduction=tf.keras.losses.Reduction.SUM)
        ## labels drawn in _fisher_diagonal, seeded so that a pass is reproducible
        self.rng = tf.random.Generator.from_seed(1024-1)

    ## OLD, replaced by _fisher_diagonal. It computed H x vector of 1s 
    ## (the row sums of the Hessian: tape.gradient of a non-scalar target sums over it),
    ## NOT the diagonal, with BatchNorm in training mode (not positive semi-definite,
    ## and it updated the BN moving statistics).
    ## Same computation as before for ONE batch and ONE layer's kernel,
    ## compiled into a TF graph with tf.function instead of run eagerly
    ## op by op (eager kept the GPU at ~10%, ~18x slower).
    ## reduce_retracing=True: TF recompiles (re-"traces") the graph only
    ## when the kernel shape changes, not for every layer.
    # @tf.function(reduce_retracing=True)
    # def _second_derivative(self, x, y, kernel):#because of Grappler(tf.trace) not bit-exact to old code, but tiny noise
    #     bs = tf.cast(tf.shape(x)[0], tf.float32)
    #     with tf.GradientTape() as outer_tape:
    #         with tf.GradientTape() as inner_tape:
    #             loss = self.loss(y, self.model(x, training=True)) #/ bs
    #         ## D_p (loss) / Dparam
    #         grads = inner_tape.gradient(loss, kernel)
    #     ## D_p(D_p(loss)) == D^2 Loss/ d^2 x
    #     ## there is no cross derivation # No there IS cross derivation being computed!
    #     h = outer_tape.gradient(grads, kernel)
    #     return h #/ bs

    ## Diagonal of the Hessian of the loss w.r.t. ONE layer's kernel, summed over
    ## ONE batch, estimated by the true Fisher: each image's squared gradient, with
    ## a label drawn from the model's own prediction p (not the data label).
    ##  - BatchNorm in inference mode (training=False): the loss the pruned model
    ##    is used with, and the BN moving statistics stay untouched. The logits
    ##    are then piecewise linear in one layer's kernel, so its Hessian is its
    ##    Gauss-Newton matrix, and the true Fisher is an unbiased estimate of the
    ##    Gauss-Newton diagonal, i.e. of H_ii itself.
    ##  - It is >= 0, as the OBD score in zeros_volumes_per_block needs.
    ##  - Assumes the model outputs probabilities (softmax top, loss not from_logits).
    ## tape.jacobian gives the per-image gradients (B, kh, kw, cin, cout) in one
    ## vectorised backward pass.
    ## name (the layer's name, otherwise unused) makes tf.function compile once per
    ## LAYER: compiled once per kernel shape, a function kept differentiating w.r.t.
    ## the kernel of the first layer it was compiled for, and returned that layer's
    ## result for every later layer of the same shape (the old _second_derivative too).
    @tf.function(reduce_retracing=True)
    def _fisher_diagonal(self, x, kernel, name):
        with tf.GradientTape() as tape:
            p = self.model(x, training=False)
            ## label ~ p, Gumbel-max trick
            u = self.rng.uniform(tf.shape(p), 1e-20, 1.0)
            y = tf.argmax(tf.math.log(p + 1e-30) - tf.math.log(-tf.math.log(u)), axis=1)
            losses = tf.keras.losses.sparse_categorical_crossentropy(y, p)   # one per image
        J = tape.jacobian(losses, kernel)
        return tf.reduce_sum(tf.square(J), axis=0)#H ~=J^t*J, so the diag(H)=diag(J**2)

    def gradient(self, layer):
        params = [  v for v in layer.trainable_variables        ]
        num_data = 0
        ef  = tf.zeros_like(params[0])
        for ds in self.ds:
            #ef += self._second_derivative(ds[0], ds[1], params[0])
            ef += self._fisher_diagonal(ds[0], params[0], layer.name)   # sum over the batch, /num_data below
            num_data += ds[0].shape[0]
        temp_hv = ef/num_data
        return temp_hv,None

    def trace_hack_paolo(self, save_trace : bool = False):
        """
        For each SparseBlockConv2d layer not yet at its target sparsity: store the
        Hessian diagonal of its kernel (set_gradient(), used for block score) and,
        with save_trace, its mean over the unmasked weights, tr(H)/n (set_hessian(),
        used to rank the layers in set_block_sparsity()).
        """
        trace = 0.0
        tr = [ ]

        ## TF32 (on by default on Ampere GPUs) rounds conv inputs to 10 bits: the
        ## per-image gradients then differ by 10-20 % from float32. Off for this pass.
        tf32 = tf.config.experimental.tensor_float_32_execution_enabled()
        tf.config.experimental.enable_tensor_float_32_execution(False)

        
        H =  []
        
        for l in self.model.layers:
            if type(l) == SparseBlockConv2d :
                H.append([l,l.get_hessian()])
                
        #H = sorted(H, key = lambda x: -x[1])
        G = False
        gpus = tf.config.list_physical_devices('GPU')
        if True : #with tf.device("./GPU:0"):
            for layer,h in H:
                if len(layer.trainable_variables) > 0 and \
                   type(layer) in [SparseBlockConv2d or tf.keras.layers.Conv2D]:
                    
                    gamma = layer.get_gamma()
                    CIN, COUT = gamma.shape
                    Z = int(self.sparse_rate*COUT*CIN)
                    NZG = CIN*COUT - sum(sum(gamma))
                    A = CIN//8==0 or  COUT//8==0#the layer must be at least be bigger than 8by8
                    # (Rare) when the next layer is pruned, sometime some blocks of the current one become obsolete
                    # They don't contribute to the gradient anymore, so they count as 0 blocks without being full of zeroes
                    if A or  NZG >= Z:
                        continue
                    #import pdb; pdb.set_trace()
                    hv,_ = self.gradient(layer)
                    
                    layer.set_gradient(hv)
                    #t = tf.reduce_sum(hv)
                    ## per weight, so that layers of different sizes compare. Masked
                    ## weights have H_ii = 0: dividing by all the weights would make a
                    ## layer look flatter the more it is pruned
                    kh, kw = layer.kernel.shape[:2]
                    t = tf.reduce_sum(hv)/(kh*kw*tf.reduce_sum(gamma))   # unmasked weights
                    if save_trace:
                        layer.set_hessian(t)
                    print("Grad diagonal",layer.name, t, Z,NZG)
                    tr += [ t]
                    
                    if self.step: break  # Compute for encoder only #???? ONLY COMPUTE THE FIRST LAYER???

        tf.config.experimental.enable_tensor_float_32_execution(tf32)
        if len(tr)==0 : return 0;
        return np.mean(tr)



class GradientTwoFast(GradientTwo):
    """
    Same quantities as GradientTwo, computed for all layers at once.

    For each SparseBlockConv2d layer not yet at its target sparsity, it stores the
    Hessian diagonal of the kernel (true Fisher, BatchNorm in inference mode, see
    GradientTwo._fisher_diagonal) with set_gradient, and its mean over the unmasked
    weights with set_hessian. The results are per layer, as with GradientTwo.

    Motivation: GradientTwo runs one forward and one backward pass through the
    whole network per batch and PER LAYER, and compiles one function per layer
    (the layer name is part of the compile key, see GradientTwo._fisher_diagonal).
    In the CIFAR runs this pass was ~85 % of the sparsification time: ~430 s per
    call for 52 layers, about half of it compiling. Here one forward and one
    backward pass per sub-batch give the per-image gradients of every selected
    kernel together (tape.jacobian w.r.t. the list of kernels), and the function
    is compiled once per set of layers: ~50 s for 52 layers on an RTX 3060.

    Each image gets ONE label drawn from the model's prediction, shared by all
    layers: each layer's estimate is still unbiased, the sampling noise is only
    correlated between layers.

    MEMORY WARNING: the jacobian holds the per-image gradient of every selected
    kernel, i.e. sub_batch x (total number of weights of the selected layers)
    floats, and the vectorised (pfor) backward pass keeps the activations of the
    whole network for each of the sub_batch images. For ResNet50 on
    CIFAR 32x32 with sub_batch=8 and all 52 layers: 8 x 23.5 M x 4 bytes = 0.75 GB
    for the gradients alone, ~4 GB peak on the GPU. At ImageNet resolution
    (224x224) the activations are ~49x larger: use sub_batch=1 or 2, or GradientTwo.
    Too large a sub_batch fails with ResourceExhaustedError (GPU out of memory).
    The memory grows with the remaining layers, not with one layer as in GradientTwo.
    """

    def __init__(self, model, ds, step : bool = True, sparse_rate : int = 0.5,
                 sub_batch : int = 8):
        super().__init__(model, ds, step, sparse_rate)
        self.sub_batch = sub_batch

    ## One label per image, drawn from the model's prediction p (Gumbel-max), shared by
    ## all layers. Separate from _fisher_diagonals so that a test can pass its own labels.
    @tf.function(reduce_retracing=True)
    def _draw_labels(self, x):
        p = self.model(x, training=False)
        u = self.rng.uniform(tf.shape(p), 1e-20, 1.0)
        return tf.argmax(tf.math.log(p + 1e-30) - tf.math.log(-tf.math.log(u)), axis=1)

    ## Sum over the sub-batch of the squared per-image gradient, for every kernel of
    ## `kernels`, from one forward and one backward pass.
    ## names (the layers' names, otherwise unused): compiled once per SET of layers.
    ## Without it, a function compiled for one list of kernels keeps differentiating
    ## w.r.t. those kernels when it is called with another list of the same shapes
    ## (the bug fixed in GradientTwo._fisher_diagonal).
    @tf.function(reduce_retracing=True)
    def _fisher_diagonals(self, x, y, kernels, names):
        with tf.GradientTape() as tape:
            p = self.model(x, training=False)
            losses = tf.keras.losses.sparse_categorical_crossentropy(y, p)   # one per image
        J = tape.jacobian(losses, kernels)          # per kernel: (sub_batch, kh, kw, cin, cout)
        return [tf.reduce_sum(tf.square(j), axis=0) for j in J]

    def gradients(self, layers, labels = None):
        """Hessian diagonal of the mean loss for each layer of `layers` (list, same order),
        from one pass over self.ds. labels: optional list, one label tensor per batch."""
        kernels = [l.kernel for l in layers]
        names = tuple(l.name for l in layers)
        diag = [tf.zeros_like(k) for k in kernels]
        num_data = 0
        for b, ds in enumerate(self.ds):
            x = ds[0]
            y = self._draw_labels(x) if labels is None else labels[b]
            for s in range(0, x.shape[0], self.sub_batch):
                d = self._fisher_diagonals(x[s:s+self.sub_batch], y[s:s+self.sub_batch], kernels, names)
                diag = [a + c for a, c in zip(diag, d)]
            num_data += x.shape[0]
        return [d/num_data for d in diag]

    def trace_hack_paolo(self, save_trace : bool = False):
        """
        As GradientTwo.trace_hack_paolo: for each SparseBlockConv2d layer not yet at its
        target sparsity, store the Hessian diagonal (set_gradient) and, with save_trace,
        its mean over the unmasked weights (set_hessian). With self.step: only the first
        such layer. All selected layers are computed in one pass.
        """
        ## 1. the layers to compute, same conditions as GradientTwo
        todo = []
        for layer in self.model.layers:
            if type(layer) == SparseBlockConv2d and len(layer.trainable_variables) > 0:
                gamma = layer.get_gamma()
                CIN, COUT = gamma.shape
                Z = int(self.sparse_rate*COUT*CIN)
                NZG = CIN*COUT - sum(sum(gamma))
                A = CIN//8==0 or  COUT//8==0   # at least 8 by 8
                if A or  NZG >= Z:
                    continue
                todo.append((layer, gamma, Z, NZG))
                if self.step: break
        if len(todo)==0 : return 0

        ## 2. one pass for all of them. TF32 off, see GradientTwo.trace_hack_paolo
        tf32 = tf.config.experimental.tensor_float_32_execution_enabled()
        tf.config.experimental.enable_tensor_float_32_execution(False)
        try:
            diags = self.gradients([t[0] for t in todo])
        finally:
            tf.config.experimental.enable_tensor_float_32_execution(tf32)

        ## 3. store per layer
        tr = [ ]
        for (layer, gamma, Z, NZG), hv in zip(todo, diags):
            layer.set_gradient(hv)
            kh, kw = layer.kernel.shape[:2]
            t = tf.reduce_sum(hv)/(kh*kw*tf.reduce_sum(gamma))   # per unmasked weight
            if save_trace:
                layer.set_hessian(t)
            print("Grad diagonal",layer.name, t, Z,NZG)
            tr += [ t]
        return np.mean(tr)
