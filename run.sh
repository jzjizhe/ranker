python ranker_train.py --num_layers 2 --half --gpu 3 --opt adamw --lr 5e-6 --dataset_layer 0 \
--ranker_structure mlp_o128_cri_cos_t0.2 \
--train_dir /data2/hhzhang/llmrs/sampling_hidden/Qwen2.5-1.5B-Instruct/gsm8k_nl_300 \
--test_dir /data2/hhzhang/llmrs/sampling_hidden/Qwen2.5-1.5B-Instruct/gsm8k_test_set_300
