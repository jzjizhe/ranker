train_dir=/data2/data/llmrs/sampling_hidden/Qwen2.5-7B-Instruct/mbpp_train_100
test_dir=/data2/data/llmrs/sampling_hidden/Qwen2.5-7B-Instruct/mbpp_test_100
model_path=/data2/data/qwen/Qwen2.5-7B-Instruct
num_large_epochs=5
ranker_structure=mlp_o128_cri_cos_t0.2
dataset_layer=28
CUDA_DEVICE=2

CUDA_VISIBLE_DEVICES=${CUDA_DEVICE} python ranker_train.py --half\
                                                --ranker_structure ${ranker_structure}\
                                                --num_layers 1\
                                                --lr_schedule cosine\
                                                --opt sgd\
                                                --momentum 0.0\
                                                --weight_decay 1e-4\
                                                --lr 0.1\
                                                --cand_num 10\
                                                --criterion dpo\
                                                --sample_num 500\
                                                --num_large_epochs ${num_large_epochs}\
                                                --train_dir ${train_dir}\
                                                --test_dir ${test_dir}\
                                                --model_path ${model_path}\
                                                --filtered\
                                                --dataset_layer ${dataset_layer}

CUDA_VISIBLE_DEVICES=${CUDA_DEVICE} python ranker_train.py --half\
                                                --ranker_structure ${ranker_structure}\
                                                --num_layers 1\
                                                --lr_schedule cosine\
                                                --opt sgd\
                                                --momentum 0.0\
                                                --weight_decay 1e-4\
                                                --lr 0.1\
                                                --cand_num 10\
                                                --criterion kl_div\
                                                --sample_num 500\
                                                --num_large_epochs ${num_large_epochs}\
                                                --train_dir ${train_dir}\
                                                --test_dir ${test_dir}\
                                                --model_path ${model_path}\
                                                --filtered\
                                                --dataset_layer ${dataset_layer}
                                                
CUDA_VISIBLE_DEVICES=${CUDA_DEVICE} python ranker_train.py --half\
                                                --ranker_structure ${ranker_structure}\
                                                --num_layers 1\
                                                --lr_schedule cosine\
                                                --opt sgd\
                                                --momentum 0.0\
                                                --weight_decay 1e-4\
                                                --lr 0.1\
                                                --cand_num 10\
                                                --criterion logistic\
                                                --sample_num 500\
                                                --num_large_epochs ${num_large_epochs}\
                                                --train_dir ${train_dir}\
                                                --test_dir ${test_dir}\
                                                --model_path ${model_path}\
                                                --filtered\
                                                --dataset_layer ${dataset_layer}                                              

CUDA_VISIBLE_DEVICES=${CUDA_DEVICE} python ranker_train.py --half\
                                                --ranker_structure ${ranker_structure}\
                                                --num_layers 1\
                                                --lr_schedule cosine\
                                                --opt sgd\
                                                --momentum 0.0\
                                                --weight_decay 1e-4\
                                                --lr 0.1\
                                                --cand_num 10\
                                                --criterion sce\
                                                --sample_num 500\
                                                --num_large_epochs ${num_large_epochs}\
                                                --train_dir ${train_dir}\
                                                --test_dir ${test_dir}\
                                                --model_path ${model_path}\
                                                --filtered\
                                                --dataset_layer ${dataset_layer}  

CUDA_VISIBLE_DEVICES=${CUDA_DEVICE} python ranker_train.py --half\
                                                --ranker_structure ${ranker_structure}\
                                                --num_layers 1\
                                                --lr_schedule constant\
                                                --opt adamw\
                                                --momentum 0.0\
                                                --weight_decay 1e-4\
                                                --lr 1e-5\
                                                --cand_num 10\
                                                --criterion dpo\
                                                --sample_num 500\
                                                --num_large_epochs ${num_large_epochs}\
                                                --train_dir ${train_dir}\
                                                --test_dir ${test_dir}\
                                                --model_path ${model_path}\
                                                --filtered\
                                                --dataset_layer ${dataset_layer}

CUDA_VISIBLE_DEVICES=${CUDA_DEVICE} python ranker_train.py --half\
                                                --ranker_structure ${ranker_structure}\
                                                --num_layers 1\
                                                --lr_schedule constant\
                                                --opt adamw\
                                                --momentum 0.0\
                                                --weight_decay 1e-4\
                                                --lr 1e-5\
                                                --cand_num 10\
                                                --criterion kl_div\
                                                --sample_num 500\
                                                --num_large_epochs ${num_large_epochs}\
                                                --train_dir ${train_dir}\
                                                --test_dir ${test_dir}\
                                                --model_path ${model_path}\
                                                --filtered\
                                                --dataset_layer ${dataset_layer}
                                                
CUDA_VISIBLE_DEVICES=${CUDA_DEVICE} python ranker_train.py --half\
                                                --ranker_structure ${ranker_structure}\
                                                --num_layers 1\
                                                --lr_schedule constant\
                                                --opt adamw\
                                                --momentum 0.0\
                                                --weight_decay 1e-4\
                                                --lr 1e-5\
                                                --cand_num 10\
                                                --criterion logistic\
                                                --sample_num 500\
                                                --num_large_epochs ${num_large_epochs}\
                                                --train_dir ${train_dir}\
                                                --test_dir ${test_dir}\
                                                --model_path ${model_path}\
                                                --filtered\
                                                --dataset_layer ${dataset_layer}                                           

CUDA_VISIBLE_DEVICES=${CUDA_DEVICE} python ranker_train.py --half\
                                                --ranker_structure ${ranker_structure}\
                                                --num_layers 1\
                                                --lr_schedule constant\
                                                --opt adamw\
                                                --momentum 0.0\
                                                --weight_decay 1e-4\
                                                --lr 1e-5\
                                                --cand_num 10\
                                                --criterion sce\
                                                --sample_num 500\
                                                --num_large_epochs ${num_large_epochs}\
                                                --train_dir ${train_dir}\
                                                --test_dir ${test_dir}\
                                                --model_path ${model_path}\
                                                --filtered\
                                                --dataset_layer ${dataset_layer}