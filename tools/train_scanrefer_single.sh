TORCH_DISTRIBUTED_DEBUG=INFO CUDA_VISIBLE_DEVICES=0,1 python -m torch.distributed.launch \
    --nproc_per_node 2 --master_port ${MASTER_PORT:-4444} \
    train_dist_mod.py --num_decoder_layers 6 \
    --use_color \
    --weight_decay 0.0005 \
    --data_root ./data/ \
    --val_freq 2 --batch_size 8 --save_freq 2 --print_freq 500 \
    --lr_backbone=1e-4 --lr=5e-5 \
    --dataset scanrefer --test_dataset scanrefer \
    --detect_intermediate --joint_det \
    --use_soft_token_loss --use_contrastive_align \
    --log_dir ./logs/ \
    --lr_decay_epochs 20 50 \
    --self_attend --augment_det \
    --max_epoch 20 \
    --model PVGround \
    --exp PVGround_all_ft_20ep \
    --frozen \
    --lr-scheduler cosine \
    --checkpoint_path ./data/PV-Ground_ScanRefer_single.pth \

