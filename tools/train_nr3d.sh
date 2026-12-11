#!/usr/bin/env bash
# Train PVGround on NR3D with optional symmetry-equivariant dual-view consensus.

set -u
cd "$(dirname "$0")/.." || exit 1

EXP=${EXP:-PVGround_nr3d}
EXP_ROOT=./logs/nr3d/$EXP
INIT_CKPT=${INIT_CKPT-./data/PV-Ground_NR3D_single.pth}

SAVE_FREQ=${SAVE_FREQ:-5}
VAL_FREQ=${VAL_FREQ:-1}
PRINT_FREQ=${PRINT_FREQ:-200}
BATCH_SIZE=${BATCH_SIZE:-8}
MAX_EPOCH=${MAX_EPOCH:-6}
LR=${LR:-1e-5}
LR_BACKBONE=${LR_BACKBONE:-2e-5}
LR_TEXT=${LR_TEXT:-1e-6}
LR_DECAY_EPOCHS=${LR_DECAY_EPOCHS:-"3 5"}
LR_DECAY_RATE=${LR_DECAY_RATE:-0.1}

MIRROR_PROB=${MIRROR_PROB:-1.0}
VIEW_SYN_PROB=${VIEW_SYN_PROB:-1.0}
REL_SYNONYM_PROB=${REL_SYNONYM_PROB:-0}
BUCKET_B_D4_REFLECT=${BUCKET_B_D4_REFLECT:-0}
BUCKET_C_EXACT_D4=${BUCKET_C_EXACT_D4:-0}
SCALE_JITTER=${SCALE_JITTER:-0.02}
COLOR_AUG_V2=${COLOR_AUG_V2:-0}

DUAL_VIEW=${DUAL_VIEW:-0}
CONSISTENCY_WEIGHT=${CONSISTENCY_WEIGHT:-1.0}
POS_THR=${POS_THR:-0.5}
NEG_THR=${NEG_THR:-0.25}
CONS_WARMUP_FRAC=${CONS_WARMUP_FRAC:-0.15}
EMA_DECAY=${EMA_DECAY:-0.998}
EMA_GATE_IOU=${EMA_GATE_IOU:-0.5}
EMA_MIN_CANDS=${EMA_MIN_CANDS:-4}
W_MASK_CONS=${W_MASK_CONS:-0.3}
W_LANG_CONS=${W_LANG_CONS:-0.25}
W_BOX_CONS=${W_BOX_CONS:-0.5}
BOX_CONS_TOPK=${BOX_CONS_TOPK:-4}
LANG_TARGET_ONLY=${LANG_TARGET_ONLY:-1}
CAND_SCORE_TEMP=${CAND_SCORE_TEMP:-0.1}

CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export CUDA_VISIBLE_DEVICES
NPROC=${NPROC:-$(awk -F',' '{print NF}' <<<"$CUDA_VISIBLE_DEVICES")}
PORT=${MASTER_PORT:-4445}

read -r -a DECAY_EPOCHS <<<"$LR_DECAY_EPOCHS"

aug_args=(--scale_jitter "$SCALE_JITTER")
[ "$BUCKET_B_D4_REFLECT" = "1" ] && aug_args+=(--bucket_b_d4_reflect)
[ "$BUCKET_C_EXACT_D4" = "1" ] && aug_args+=(--bucket_c_exact_d4)
[ "$COLOR_AUG_V2" = "1" ] && aug_args+=(--color_aug_v2)

dual_args=()
if [ "$DUAL_VIEW" = "1" ]; then
    dual_args=(--dual_view --consistency_weight "$CONSISTENCY_WEIGHT"
               --cons_type mask_lang --pos_thr "$POS_THR" --neg_thr "$NEG_THR"
               --cons_warmup_frac "$CONS_WARMUP_FRAC"
               --ema_decay "$EMA_DECAY" --ema_gate_iou "$EMA_GATE_IOU"
               --ema_min_cands "$EMA_MIN_CANDS"
               --w_mask_cons "$W_MASK_CONS" --w_lang_cons "$W_LANG_CONS"
               --w_box_cons "$W_BOX_CONS" --box_cons_topk "$BOX_CONS_TOPK"
               --cand_score_temp "$CAND_SCORE_TEMP")
    [ "$LANG_TARGET_ONLY" = "1" ] && dual_args+=(--lang_target_only)
fi

resume_args=()
if [ -n "${INIT_CKPT:-}" ] && [ -f "$INIT_CKPT" ]; then
    resume_args=(--checkpoint_path "$INIT_CKPT")
fi

TORCH_DISTRIBUTED_DEBUG=${TORCH_DISTRIBUTED_DEBUG:-INFO} python -m torch.distributed.launch \
    --nproc_per_node "$NPROC" --master_port "$PORT" \
    train_dist_mod.py --num_decoder_layers 6 \
    --use_color \
    --weight_decay 0.0005 \
    --data_root ./data/ \
    --val_freq "$VAL_FREQ" --batch_size "$BATCH_SIZE" --save_freq "$SAVE_FREQ" \
    --print_freq "$PRINT_FREQ" \
    --lr_backbone="$LR_BACKBONE" --lr="$LR" --text_encoder_lr="$LR_TEXT" \
    --dataset nr3d --test_dataset nr3d \
    --joint_det \
    --use_soft_token_loss --use_contrastive_align \
    --log_dir ./logs/ \
    --lr_decay_epochs "${DECAY_EPOCHS[@]}" --lr_decay_rate "$LR_DECAY_RATE" \
    --mirror_chirality_prob "$MIRROR_PROB" \
    --view_synonym_prob "$VIEW_SYN_PROB" \
    --rel_synonym_prob "$REL_SYNONYM_PROB" \
    "${aug_args[@]+"${aug_args[@]}"}" \
    "${dual_args[@]+"${dual_args[@]}"}" \
    --self_attend \
    --max_epoch "$MAX_EPOCH" \
    --model PVGround \
    --exp "$EXP" \
    "${resume_args[@]+"${resume_args[@]}"}"
