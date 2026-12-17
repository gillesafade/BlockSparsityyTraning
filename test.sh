#!/bin/bash

#export IMAGENET_OPT=ADAM
#export EPOCH=2

#python $DOCKERX/test.py


# code directory: /dockerx in the container; outside one, defaults to this script's directory
export DOCKERX=${DOCKERX:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}
export PYTHONPATH=$DOCKERX/keras_applications
export IMAGENET_OPT=SGD
export MACHINE=fullRecipeImagenet   # test.py writes logs-$MACHINE-dense+sparse-<ID>, test_user.py will overwrite logs-$MACHINE-sparse-<ID> copy and rename when needed
export IMAGENET=/shared 
export TF_CPP_MIN_LOG_LEVEL=3
export HESSIAN=1
export BLOCK_SPARSE=1
export BATCH=64              # ImageNet 224x224 on the 12 GB GPU: 128 runs out of memory#deprecated
export HESSIAN_SUB_BATCH=4   # GradientTwoFast images per jacobian; 8 is for CIFAR 32x32
export PRUNE_SCHEDULE=priority   # gradual: set_block_sparsity, priority: set_block_sparsity_priority
export RECIPE=torch   # ImageNet fine-tuning in test_user.py. keras: SGD 0.001, squashed images. torch: momentum, cosine LR, crop+flip
export LR=0.01        # RECIPE=torch: initial learning rate, cosine decay to 0 over the EPOCH epochs of one call
if [[ $1 == 'installtfmot' ]]
then
     pip install -q tensorflow_model_optimization
fi
# Classically train network
if [[ $1 == 'reset' ]] 
then
    export EPOCH=0
    unset ZEROS

    python3 $DOCKERX/test.py
    #exit
fi

#exit

#precompute the hessian (Fisher diagonal) of the starting weights: EPOCH=0, no training
export EPOCH=0

unset ZEROS
for i in 0 
do
    echo $i
    python3 $DOCKERX/test_user.py  #| grep -v ETA  
done

# sparsify (PRUNE_SCHEDULE: gradual = a step per epoch, priority = all layers to 50% at the start of
# the first epoch, then fine-tuning only). RECIPE=torch: the whole fine-tuning in this ONE call, as
# a new call restarts the learning rate schedule; no Hessian after training (priority does not use it)
unset HESSIAN
export ZEROS="zeros"
export EPOCH=16
python3 $DOCKERX/test_user.py  #| grep -v ETA

for j in 0 #1 2 3 4
do
    for i in #1 2 3 4 5 6 7 8 9 10 11 12 13 14 15
    do
	echo $j$i
	python3 $DOCKERX/test_user.py  #| grep -v ETA  
    done
done
exit
#fine tuning, post pruning training
for i in #1 2 3 4 5 6 7
do
    echo $i
    python3 $DOCKERX/test_user.py  #| grep -v ETA  
done
