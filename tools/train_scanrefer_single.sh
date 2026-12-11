#!/usr/bin/env bash
# Train PVGround on ScanRefer, restarting automatically after a crash.
#
# Default profile is post-training: continue from ``data/ckpt_epoch_last.pth``
# for 20 epochs with a freshly built optimiser, a 20-epoch learning-rate
# schedule and the left/right mirror augmentation. Restarts resume from the
# newest ``ckpt_epoch_<N>.pth`` of this experiment, so a crash costs at most
# --save_freq epochs of work.
#
# ``ckpt_epoch_last.pth`` is skipped when looking for a resume point on
# purpose: ``load_checkpoint`` does ``int(epoch) + 1`` on the stored epoch and
# that file stores ``last``. For the same reason the very first launch passes
# --checkpoint_path without --resume (weights only, new optimiser, epoch 1).
#
# Usage:
#   bash tools/train_scanrefer_single.sh
#   CUDA_VISIBLE_DEVICES=2,3 bash tools/train_scanrefer_single.sh
#   touch logs/STOP_TRAINING        # stop the restart loop after the current run
#
# Phase-1 style run from scratch:
#   EXP=PVGround_from_scratch INIT_CKPT= MAX_EPOCH=100 LR=1e-4 \
#   LR_BACKBONE=2e-4 LR_TEXT=1e-5 LR_DECAY_EPOCHS="20 50" MIRROR_PROB=0 \
#   bash tools/train_scanrefer_single.sh
#
# Env knobs: CUDA_VISIBLE_DEVICES (1,2,3), NPROC, BATCH_SIZE (12), SAVE_FREQ (5),
#   VAL_FREQ (10), MAX_EPOCH (20), EXP (PVGround_post_chirality),
#   INIT_CKPT (./data/ckpt_epoch_last.pth), LR (1e-5), LR_BACKBONE (2e-5),
#   LR_TEXT (1e-6), LR_DECAY_EPOCHS ("4 10"), LR_DECAY_RATE (0.1),
#   MIRROR_PROB (1.0), VIEW_SYN_PROB (1.0), DUAL_VIEW (0),
#   CONSISTENCY_WEIGHT (0.5), MASTER_PORT (4444),
#   MAX_RESTARTS (20), RESTART_DELAY (30), NCCL_TIMEOUT (600).

set -u

cd "$(dirname "$0")/.." || exit 1

EXP=${EXP:-PVGround_post_chirality}
EXP_ROOT=./logs/scanrefer/$EXP
WRAPPER_LOG=./logs/train_restart.log
STOP_FILE=./logs/STOP_TRAINING

# Weights to start from on the very first launch (no --resume: the file stores
# epoch='last' and was trained with a different schedule).
INIT_CKPT=${INIT_CKPT-./data/ckpt_epoch_last.pth}

SAVE_FREQ=${SAVE_FREQ:-5}
VAL_FREQ=${VAL_FREQ:-10}
PRINT_FREQ=${PRINT_FREQ:-300}
BATCH_SIZE=${BATCH_SIZE:-12}
MAX_EPOCH=${MAX_EPOCH:-20}
LR=${LR:-1e-5}
LR_BACKBONE=${LR_BACKBONE:-2e-5}
LR_TEXT=${LR_TEXT:-1e-6}
LR_DECAY_EPOCHS=${LR_DECAY_EPOCHS:-"4 10"}
LR_DECAY_RATE=${LR_DECAY_RATE:-0.1}
# View 2 is augmented unconditionally: every handedness sentence is mirrored and
# every view-dependent sentence is paraphrased (it falls back to the +-5 degree
# jitter when nothing can be replaced). Set to 0 to turn an augmentation off.
MIRROR_PROB=${MIRROR_PROB:-1.0}
VIEW_SYN_PROB=${VIEW_SYN_PROB:-1.0}
# Bucket A/C relation paraphrases. 0 = off (v2 keeps it off even if it restarts).
REL_SYNONYM_PROB=${REL_SYNONYM_PROB:-0}
# Safe data augmentation upgrades (opt-in; defaults keep legacy behavior).
BUCKET_B_D4_REFLECT=${BUCKET_B_D4_REFLECT:-0}
BUCKET_C_EXACT_D4=${BUCKET_C_EXACT_D4:-0}
SCALE_JITTER=${SCALE_JITTER:-0.02}
COLOR_AUG_V2=${COLOR_AUG_V2:-0}
# Dual-view consistency: 1 = every step sees the clean and the augmented view of
# the same samples and pulls their object-level distributions together.
DUAL_VIEW=${DUAL_VIEW:-0}
CONSISTENCY_WEIGHT=${CONSISTENCY_WEIGHT:-0.5}
# margin = IoU-grouped target margin (default); kl = previous distribution KL;
# ema_distill = EMA-teacher sharpened candidate-object forward KL;
# sem_inv = EMA symmetry-invariant InfoNCE on last_proj_queries;
# mask_lang = EMA target superpoint mask + 7-slot phrase KL consensus
CONS_TYPE=${CONS_TYPE:-margin}
POS_THR=${POS_THR:-0.5}
NEG_THR=${NEG_THR:-0.25}
NEG_AGG=${NEG_AGG:-query}
CONS_TAU=${CONS_TAU:-0.5}
CONS_TEMP=${CONS_TEMP:-1.0}
CONS_WARMUP_FRAC=${CONS_WARMUP_FRAC:-0.2}
EMA_DECAY=${EMA_DECAY:-0.996}
EMA_TEACHER_TEMP=${EMA_TEACHER_TEMP:-0.8}
EMA_GATE_IOU=${EMA_GATE_IOU:-0.5}
EMA_MIN_CANDS=${EMA_MIN_CANDS:-4}
W_MASK_CONS=${W_MASK_CONS:-0.5}
W_LANG_CONS=${W_LANG_CONS:-0.25}
W_BOX_CONS=${W_BOX_CONS:-0.0}
BOX_CONS_TOPK=${BOX_CONS_TOPK:-4}
LANG_TARGET_ONLY=${LANG_TARGET_ONLY:-0}
CAND_SCORE_TEMP=${CAND_SCORE_TEMP:-0.1}
MAX_RESTARTS=${MAX_RESTARTS:-20}
RESTART_DELAY=${RESTART_DELAY:-30}
BASE_PORT=${MASTER_PORT:-4444}
FAST_FAIL_LIMIT=3
FAST_FAIL_SECONDS=180

read -r -a DECAY_EPOCHS <<<"$LR_DECAY_EPOCHS"

# Crash early when the environment is wrong instead of three times in a row.
if ! python -c 'import torch' >/dev/null 2>&1; then
    echo "python cannot import torch - activate the env first (conda activate 3dgrounding)" >&2
    exit 1
fi

# A 12-sample step peaks within ~1 GiB of the card capacity; without expandable
# segments the allocator keeps a couple of GiB in blocks it cannot hand out.
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
# Collectives are the first thing to stall when a rank dies; fail after 10
# minutes instead of 90 so the restart below kicks in quickly.
export NCCL_TIMEOUT=${NCCL_TIMEOUT:-600}
# Dump the NCCL flight recorder on timeout, so the next hang records which rank
# never joined the collective.
export TORCH_NCCL_TRACE_BUFFER_SIZE=${TORCH_NCCL_TRACE_BUFFER_SIZE:-1048576}
export TORCH_NCCL_DUMP_ON_TIMEOUT=${TORCH_NCCL_DUMP_ON_TIMEOUT:-1}
export TORCH_DISTRIBUTED_DEBUG=${TORCH_DISTRIBUTED_DEBUG:-INFO}

CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-1,2,3}
export CUDA_VISIBLE_DEVICES
NPROC=${NPROC:-$(awk -F',' '{print NF}' <<<"$CUDA_VISIBLE_DEVICES")}

log() {
    local msg
    msg=$(printf '[%s] %s' "$(date '+%m/%d %H:%M:%S')" "$*")
    printf '%s\n' "$msg"
    printf '%s\n' "$msg" >>"$WRAPPER_LOG"
}

# Newest checkpoint that ``--resume`` can actually load.
latest_ckpt() {
    find "$EXP_ROOT" -maxdepth 2 -type f -name 'ckpt_epoch_*.pth' \
        ! -name 'ckpt_epoch_last.pth' -printf '%T@ %p\n' 2>/dev/null \
        | sort -n | tail -n 1 | cut -d' ' -f2-
}

mkdir -p ./logs
log "devices=$CUDA_VISIBLE_DEVICES nproc=$NPROC batch/GPU=$BATCH_SIZE save_freq=$SAVE_FREQ val_freq=$VAL_FREQ max_epoch=$MAX_EPOCH"
log "exp=$EXP init_ckpt=${INIT_CKPT:-<none>} lr=$LR/$LR_BACKBONE/$LR_TEXT decay@[$LR_DECAY_EPOCHS] mirror_prob=$MIRROR_PROB view_syn_prob=$VIEW_SYN_PROB rel_syn_prob=$REL_SYNONYM_PROB b_d4=$BUCKET_B_D4_REFLECT c_d4=$BUCKET_C_EXACT_D4 scale_jit=$SCALE_JITTER color_v2=$COLOR_AUG_V2 dual_view=$DUAL_VIEW(lambda=$CONSISTENCY_WEIGHT cons=$CONS_TYPE/$NEG_AGG)"
aug_args=(--scale_jitter "$SCALE_JITTER")
if [ "$BUCKET_B_D4_REFLECT" = "1" ]; then
    aug_args+=(--bucket_b_d4_reflect)
fi
if [ "$BUCKET_C_EXACT_D4" = "1" ]; then
    aug_args+=(--bucket_c_exact_d4)
fi
if [ "$COLOR_AUG_V2" = "1" ]; then
    aug_args+=(--color_aug_v2)
fi
dual_args=()
if [ "$DUAL_VIEW" = "1" ]; then
    dual_args=(--dual_view --consistency_weight "$CONSISTENCY_WEIGHT"
               --cons_type "$CONS_TYPE"
               --pos_thr "$POS_THR" --neg_thr "$NEG_THR" --neg_agg "$NEG_AGG"
               --cons_tau "$CONS_TAU" --cons_temp "$CONS_TEMP"
               --cons_warmup_frac "$CONS_WARMUP_FRAC"
               --ema_decay "$EMA_DECAY" --ema_teacher_temp "$EMA_TEACHER_TEMP"
               --ema_gate_iou "$EMA_GATE_IOU" --ema_min_cands "$EMA_MIN_CANDS"
               --w_mask_cons "$W_MASK_CONS" --w_lang_cons "$W_LANG_CONS"
               --w_box_cons "$W_BOX_CONS" --box_cons_topk "$BOX_CONS_TOPK"
               --cand_score_temp "$CAND_SCORE_TEMP")
    if [ "$LANG_TARGET_ONLY" = "1" ]; then
        dual_args+=(--lang_target_only)
    fi
fi

stop=0
trap 'stop=1' INT TERM

restarts=0
fast_fails=0
while :; do
    if [ "$stop" -eq 1 ]; then
        log "signal received, stopping"
        break
    fi
    if [ -e "$STOP_FILE" ]; then
        log "$STOP_FILE found, stopping (remove it before the next launch)"
        break
    fi

    resume_args=()
    ckpt=$(latest_ckpt)
    if [ -n "$ckpt" ]; then
        log "resuming from $ckpt (weights, optimiser, scheduler and epoch)"
        resume_args=(--resume --checkpoint_path "$ckpt")
    elif [ -n "${INIT_CKPT:-}" ] && [ -f "$INIT_CKPT" ]; then
        log "initialising from $INIT_CKPT (weights only, fresh optimiser, epoch 1)"
        resume_args=(--checkpoint_path "$INIT_CKPT")
    else
        log "no checkpoint yet, training from scratch"
    fi
    port=$((BASE_PORT + restarts))

    started=$SECONDS
    python -m torch.distributed.launch \
        --nproc_per_node "$NPROC" --master_port "$port" \
        train_dist_mod.py --num_decoder_layers 6 \
        --use_color \
        --weight_decay 0.0005 \
        --data_root ./data/ \
        --val_freq "$VAL_FREQ" --batch_size "$BATCH_SIZE" --save_freq "$SAVE_FREQ" \
        --print_freq "$PRINT_FREQ" \
        --lr_backbone="$LR_BACKBONE" --lr="$LR" --text_encoder_lr="$LR_TEXT" \
        --dataset scanrefer --test_dataset scanrefer \
        --detect_intermediate --joint_det \
        --use_soft_token_loss --use_contrastive_align \
        --log_dir ./logs/ \
        --lr_decay_epochs "${DECAY_EPOCHS[@]}" --lr_decay_rate "$LR_DECAY_RATE" \
        --mirror_chirality_prob "$MIRROR_PROB" \
        --view_synonym_prob "$VIEW_SYN_PROB" \
        --rel_synonym_prob "$REL_SYNONYM_PROB" \
        "${aug_args[@]+"${aug_args[@]}"}" \
        "${dual_args[@]+"${dual_args[@]}"}" \
        --self_attend --augment_det \
        --max_epoch "$MAX_EPOCH" \
        --model PVGround \
        --exp "$EXP" \
        "${resume_args[@]+"${resume_args[@]}"}"
    rc=$?
    ran=$((SECONDS - started))

    if [ "$rc" -eq 0 ]; then
        log "training finished normally after ${ran}s"
        break
    fi
    if [ "$rc" -eq 130 ] || [ "$rc" -eq 143 ]; then
        log "trainer interrupted by a signal (rc=$rc), not restarting"
        break
    fi

    if [ "$ran" -lt "$FAST_FAIL_SECONDS" ]; then
        fast_fails=$((fast_fails + 1))
        log "trainer exited rc=$rc after ${ran}s - fast failure $fast_fails/$FAST_FAIL_LIMIT"
    else
        fast_fails=0
        log "trainer exited rc=$rc after ${ran}s"
    fi
    if [ "$fast_fails" -ge "$FAST_FAIL_LIMIT" ]; then
        log "giving up: $FAST_FAIL_LIMIT crashes within ${FAST_FAIL_SECONDS}s, check the log above"
        exit "$rc"
    fi

    restarts=$((restarts + 1))
    if [ "$restarts" -gt "$MAX_RESTARTS" ]; then
        log "giving up after $MAX_RESTARTS restarts"
        exit "$rc"
    fi
    log "restarting in ${RESTART_DELAY}s (restart $restarts/$MAX_RESTARTS)"
    sleep "$RESTART_DELAY"
done
