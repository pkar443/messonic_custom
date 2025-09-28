# Quick demo fine-tuning for the sample lemon parquet dataset
set -euo pipefail

SAMPLE_DATASET_PATH=${MEISSONIC_SAMPLE_DATASET:-./train/sample_data/0000.parquet}
OUTPUT_DIR=${MEISSONIC_OUTPUT_DIR:-./train/outputs/demo}
DEMO_MAX_SAMPLES=${MEISSONIC_DEMO_MAX_SAMPLES:-128}

PYTHON_PATH='./' accelerate launch --num_processes 1 --main_process_port ${MEISSONIC_PORT:-29500} train/train_meissonic.py \
        --output_dir  "${OUTPUT_DIR}" \
        --train_batch_size 1 \
        --gradient_accumulation_steps 1 \
        --learning_rate 5e-5 \
        --max_grad_norm 5 \
        --pretrained_model_name_or_path "MeissonFlow/Meissonic" \
        --text_encoder_architecture 'open_clip' \
        --pretrained_model_architecture 'Meissonic' \
        --training_from_scratch False \
        --instance_dataset 'LemonParquet' \
        --instance_data_dir  "${SAMPLE_DATASET_PATH}" \
        --demo_max_samples ${DEMO_MAX_SAMPLES} \
        --resolution 512 \
        --mixed_precision fp16 \
        --lr_scheduler cosine \
        --lr_warmup_steps 100 \
        --use_8bit_adam \
        --dataloader_num_workers 4 \
        --validation_prompts \
            'A boy playing with a paper plane inside a sunlit living room.' \
            'A serene mountain landscape reflected on a calm lake at sunrise.' \
        --max_train_steps 200 \
        --checkpointing_steps 50 \
        --validation_steps 100 \
        --report_to 'none' \
        --logging_steps 5
