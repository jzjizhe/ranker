CUDA_VISIBLE_DEVICES='0' python sampling.py --input_path data/math_algebra_train.json
CUDA_VISIBLE_DEVICES='1' python sampling.py --input_path data/math_algebra_test.json
CUDA_VISIBLE_DEVICES='2' python sampling.py --input_path data/math_geometry_train.json
CUDA_VISIBLE_DEVICES='3' python sampling.py --input_path data/math_geometry_test.json
CUDA_VISIBLE_DEVICES='4' python sampling.py --input_path data/math_c\&p_train.json
CUDA_VISIBLE_DEVICES='5' python sampling.py --input_path data/math_c\&p_test.json
CUDA_VISIBLE_DEVICES='6' python sampling.py --input_path data/math_nt_train.json
CUDA_VISIBLE_DEVICES='7' python sampling.py --input_path data/math_nt_test.json

cd lls/llmrs_reason
conda activate llmrs
