# Swin Base
#CUDA_VISIBLE_DEVICES=0 python train.py --config_file configs/msmt17/swin_base.yml MODEL.PRETRAIN_CHOICE 'self' MODEL.PRETRAIN_PATH 'path/to/SOLIDER/log/lup/swin_base/checkpoint_tea.pth' OUTPUT_DIR './log/msmt17/swin_base' SOLVER.BASE_LR 0.0002 SOLVER.OPTIMIZER_NAME 'SGD' MODEL.SEMANTIC_WEIGHT 0.2

# Swin Small
#CUDA_VISIBLE_DEVICES=0 python train.py --config_file configs/msmt17/swin_small.yml MODEL.PRETRAIN_CHOICE 'self' MODEL.PRETRAIN_PATH 'path/to/SOLIDER/log/lup/swin_small/checkpoint_tea.pth' OUTPUT_DIR './log/msmt17/swin_small' SOLVER.BASE_LR 0.0002 SOLVER.OPTIMIZER_NAME 'SGD' MODEL.SEMANTIC_WEIGHT 0.2

### Swin Tiny
# market1501
#CUDA_VISIBLE_DEVICES=5 python train.py --config_file configs/market/swin_tiny.yml MODEL.PRETRAIN_CHOICE 'self' MODEL.PRETRAIN_PATH './pretrained/solider_swin_tiny_tea.pth' OUTPUT_DIR './log/market1501/swin_tiny' SOLVER.BASE_LR 0.0008 SOLVER.OPTIMIZER_NAME 'SGD' MODEL.SEMANTIC_WEIGHT 0.2



# python convert_model.py './pretrained/lupsub_csl_300e_vit_tiny.pth' './pretrained/lupsub_csl_300e_vit_tiny_tea.pth'
# python convert_model.py './pretrained/solider_swin_tiny.pth' './pretrained/solider_swin_tiny_tea.pth'


### vit tiny
# msmt17
#CUDA_VISIBLE_DEVICES=5 python train.py --config_file configs/msmt17/vit_tiny.yml MODEL.PRETRAIN_CHOICE 'self' MODEL.PRETRAIN_PATH './pretrained/lupsub_csl_300e_vit_tiny_tea.pth' OUTPUT_DIR './log/msmt17/vit_tiny' SOLVER.BASE_LR 0.0002 SOLVER.OPTIMIZER_NAME 'AdamW' MODEL.SEMANTIC_WEIGHT 0.2


# market1501
CUDA_VISIBLE_DEVICES=0 python train.py \
    --config_file configs/market/vit_tiny.yml \
    MODEL.PRETRAIN_CHOICE 'self' \
    MODEL.PRETRAIN_PATH './pretrained/lupsub_csl_300e_vit_tiny.pth' \
    OUTPUT_DIR './log/market1501/test/vit_tiny' \
    SOLVER.BASE_LR 0.0002 \
    SOLVER.OPTIMIZER_NAME 'AdamW' \
    MODEL.SEMANTIC_WEIGHT 0.2

### starnet
# msmt17
#CUDA_VISIBLE_DEVICES=3 python train.py --config_file configs/msmt17/starnet.yml MODEL.PRETRAIN_CHOICE 'self' MODEL.PRETRAIN_PATH './pretrained/lupsub_csm_kd_starnet_s3.pth' OUTPUT_DIR './log/msmt17/starnet_s3' SOLVER.BASE_LR 0.0002 SOLVER.OPTIMIZER_NAME 'AdamW' MODEL.SEMANTIC_WEIGHT 0.2


# market1501
#CUDA_VISIBLE_DEVICES=3 python train.py --config_file configs/market/starnet.yml MODEL.PRETRAIN_CHOICE 'self' MODEL.PRETRAIN_PATH './pretrained/lupsub_csm_kd_starnet_s3.pth' OUTPUT_DIR './log/market1501/starnet_s3' SOLVER.BASE_LR 0.0002 SOLVER.OPTIMIZER_NAME 'AdamW' MODEL.SEMANTIC_WEIGHT 0.2

### tinyvit
# msmt17
#CUDA_VISIBLE_DEVICES=3 python train.py --config_file configs/msmt17/tinyvit_5m.yml MODEL.PRETRAIN_CHOICE 'self' MODEL.PRETRAIN_PATH './pretrained/lupsub_csm_kd_tinyvit_5m.pth' OUTPUT_DIR './log/msmt17/tinyvit_5m' SOLVER.BASE_LR 0.0002 SOLVER.OPTIMIZER_NAME 'AdamW' MODEL.SEMANTIC_WEIGHT 0.2


# market1501
# CUDA_VISIBLE_DEVICES=3 python train.py --config_file configs/market/tinyvit_5m.yml MODEL.PRETRAIN_CHOICE 'self' MODEL.PRETRAIN_PATH './pretrained/lupsub_csm_kd_tinyvit_5m.pth' OUTPUT_DIR './log/market1501/tinyvit_5m' SOLVER.BASE_LR 0.0002 SOLVER.OPTIMIZER_NAME 'AdamW' MODEL.SEMANTIC_WEIGHT 0.2