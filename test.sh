#!/bin/bash

#export IMAGENET_OPT=ADAM
#export EPOCH=2

#python $DOCKERX/test.py


# code directory: /dockerx in the container; outside one, defaults to this script's directory
export DOCKERX=${DOCKERX:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}
export PYTHONPATH=$DOCKERX/keras_applications
export IMAGENET_OPT=SGD # test.py only
export MACHINE=block8x16Imagenet   # test.py writes logs-$MACHINE-dense+sparse-<ID>, test_user.py will overwrite logs-$MACHINE-sparse-<ID> copy and rename when needed
export IMAGENET=/shared 
export TF_CPP_MIN_LOG_LEVEL=3
export HESSIAN=1
export BLOCK_SPARSE=1
export BLOCK=8x16           # start with reset when changing it
export BATCH=64              # ImageNet 224x224 on the 12 GB GPU: 128 runs out of memory#deprecated
export HESSIAN_SUB_BATCH=4   # GradientTwoFast images per jacobian; 8 is for CIFAR 32x32
export PRUNE_SCHEDULE=priority   # gradual: set_block_sparsity, priority: set_block_sparsity_priority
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


#precompute the hessian (Fisher diagonal) of the starting weights
export EPOCH=0
unset ZEROS
for i in 0 
do
    echo $i
    python3 $DOCKERX/test_user.py  #| grep -v ETA  
done

if [[ $PRUNE_SCHEDULE == 'priority' ]]
then
    unset HESSIAN
    export ZEROS="zeros"
    export EPOCH=16
    python3 $DOCKERX/test_user.py  #| grep -v ETA
fi

if [[ $PRUNE_SCHEDULE == 'gradual' ]]
then
    export ZEROS="zeros"
    export EPOCH=1
    for j in 0 #1 2 3 4
    do
        for i in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16
        do
	        echo $j$i
	        python3 $DOCKERX/test_user.py  #| grep -v ETA  
        done
    done
fi
exit
#fine tuning, post pruning training
for i in #1 2 3 4 5 6 7
do
    echo $i
    python3 $DOCKERX/test_user.py  #| grep -v ETA  
done
