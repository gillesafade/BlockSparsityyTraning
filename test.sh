#!/bin/bash

#export IMAGENET_OPT=ADAM
#export EPOCH=2

#python /dockerx/test.py


export PYTHONPATH=/dockerx/keras_applications
export IMAGENET_OPT=SGD
export MACHINE=QstepEuc   # test.py writes logs-$MACHINE-dense+sparse-<ID>, test_user.py will overwrite logs-$MACHINE-sparse-<ID> copy and rename when needed
export IMAGENET=/imagenet #done tesstingEuc, QstepEuc
export TF_CPP_MIN_LOG_LEVEL=3
export HESSIAN=1
export BLOCK_SPARSE=1
export PRUNE_SCHEDULE=gradual   # gradual: set_block_sparsity, priority: set_block_sparsity_priority
if [[ $1 == 'installtfmot' ]]
then
     pip install -q tensorflow_model_optimization
fi
# Classically train network
if [[ $1 == 'reset' ]] 
then
    export EPOCH=30
    unset ZEROS

    python3 /dockerx/test.py
    exit
fi

#exit

export EPOCH=1

unset ZEROS
for i in #0 #
do
    echo $i
    python3 /dockerx/test_user.py  #| grep -v ETA  
done
# gradual sparsify
export ZEROS="zeros"
export EPOCH=1
python3 /dockerx/test_user.py  #| grep -v ETA

for j in 0 #1 2 3 4
do
    for i in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 
    do
	echo $j$i
	python3 /dockerx/test_user.py  #| grep -v ETA  
    done
done
exit
#fine tuning, post pruning training
for i in #1 2 3 4 5 6 7
do
    echo $i
    python3 /dockerx/test_user.py  #| grep -v ETA  
done
