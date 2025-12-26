# CUDA_VISIBLE_DEVICES=5 python test.py --config_file configs/msmt17/swin_base.yml TEST.WEIGHT './log/msmt17/swin_base/transformer_120.pth' TEST.RE_RANKING True MODEL.SEMANTIC_WEIGHT 0.2

### vit tiny
# msmt17
#CUDA_VISIBLE_DEVICES=5 python test.py --config_file configs/msmt17/vit_tiny.yml TEST.WEIGHT './log/msmt17/vit_tiny/transformer_120.pth' TEST.RE_RANKING True MODEL.SEMANTIC_WEIGHT 0.2

# market1501
CUDA_VISIBLE_DEVICES=5 python test.py --config_file configs/market/vit_tiny.yml TEST.WEIGHT './log/market1501/vit_tiny/transformer_120.pth' TEST.RE_RANKING False MODEL.SEMANTIC_WEIGHT 0.2

### starnet
# msmt17
#CUDA_VISIBLE_DEVICES=5 python test.py --config_file configs/msmt17/starnet.yml TEST.WEIGHT './log/msmt17/starnet_s3/transformer_120.pth' TEST.RE_RANKING True MODEL.SEMANTIC_WEIGHT 0.2

# market1501
#CUDA_VISIBLE_DEVICES=2 python test.py --config_file configs/market/starnet.yml TEST.WEIGHT './log/market1501/starnet_s3/transformer_120.pth' TEST.RE_RANKING True MODEL.SEMANTIC_WEIGHT 0.2

### tinyvit
# msmt17
#CUDA_VISIBLE_DEVICES=2 python test.py --config_file configs/msmt17/tinyvit_5m.yml TEST.WEIGHT './log/msmt17/tinyvit_5m/transformer_120.pth' TEST.RE_RANKING True MODEL.SEMANTIC_WEIGHT 0.2

# market1501
#CUDA_VISIBLE_DEVICES=2 python test.py --config_file configs/market/tinyvit_5m.yml TEST.WEIGHT './log/market1501/tinyvit_5m/transformer_120.pth' TEST.RE_RANKING True MODEL.SEMANTIC_WEIGHT 0.2