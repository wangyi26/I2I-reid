import torch
import torch.nn as nn
from config import cfg  # 引入全局配置
class CLModelWrapper(nn.Module):
    """
    持续学习模型包装器。
    它包含一个共享的 Backbone (来自原始 model.base) 和多个特定任务的 Heads。
    """
    def __init__(self, original_model, feature_dim):
        super().__init__()
        # 1. 劫持原始模型的 Backbone
        # 你的代码中，build_transformer 将 backbone 存储在 self.base
        self.backbone = original_model.base
        
        # 2. 存储特征维度 (例如 768, 384, 192)
        self.in_planes = feature_dim
        
        # 3. 任务 Heads 字典
        # Key: task_name, Value: nn.ModuleDict(bottleneck, classifier)
        self.heads = nn.ModuleDict()
        
        # 当前激活的任务名称
        self.current_task = None

        self.test_neck_feat = 'before' 

    def add_task(self, task_name, num_classes):
        """添加一个新任务的 Head (BNNeck + Linear)"""
        if task_name in self.heads:
            print(f"Task {task_name} head already exists.")
            return

        # 创建 BNNeck (参考你原始代码 make_model.py 中的实现)
        bottleneck = nn.BatchNorm1d(self.in_planes)
        bottleneck.bias.requires_grad_(False)
        bottleneck.apply(self._weights_init_kaiming)
        
        # 创建 Classifier
        classifier = nn.Linear(self.in_planes, num_classes, bias=False)
        classifier.apply(self._weights_init_classifier)
        
        task_head = nn.ModuleDict({
            'bottleneck': bottleneck,
            'classifier': classifier
        })
        
        self.heads[task_name] = task_head
        self.current_task = task_name
        print(f"==> Added CL Task Head: [{task_name}] (Classes: {num_classes})")

    def set_current_task(self, task_name):
        if task_name not in self.heads:
            raise ValueError(f"Task {task_name} not found. Available: {list(self.heads.keys())}")
        self.current_task = task_name

    def forward(self, x, label=None, **kwargs):
        # 1. Backbone 提取特征
        # 注意：你的 backbone (tinyvit/starnet/vit) 返回的通常是 (feature, extra_info)
        feat_tuple = self.backbone(x)
        
        # 统一处理：取第一个返回值作为图像特征
        if isinstance(feat_tuple, (tuple, list)):
            global_feat = feat_tuple[0]
            # 保留 featmaps 用于可能的其他用途
            featmaps = feat_tuple[1] if len(feat_tuple) > 1 else None
        else:
            global_feat = feat_tuple
            featmaps = None

        # 2. 如果没有指定任务（如测试阶段只提取特征），直接返回 backbone 特征
        if self.current_task is None:
            return global_feat

        # 3. 获取当前任务的 Head
        head = self.heads[self.current_task]
        
        # 4. 通过 BNNeck
        bn_feat = head['bottleneck'](global_feat)
        
        # 5. 训练阶段：通过分类器；测试阶段：返回特征
        if self.training:
            cls_score = head['classifier'](bn_feat)
            # 适配 processor.py 的 do_train 期望的返回值
            if featmaps is not None:
                return cls_score, global_feat, featmaps
            return cls_score, global_feat
        else:
            if self.test_neck_feat == 'after':
                return bn_feat, global_feat
            else:
                # 'before': 返回原始 global_feat 作为主特征
                return global_feat, bn_feat

    def _weights_init_kaiming(self, m):
        classname = m.__class__.__name__
        if classname.find('Linear') != -1:
            nn.init.kaiming_normal_(m.weight, a=0, mode='fan_out')
            nn.init.constant_(m.bias, 0.0)
        elif classname.find('Conv') != -1:
            nn.init.kaiming_normal_(m.weight, a=0, mode='fan_in')
            if m.bias is not None:
                nn.init.constant_(m.bias, 0.0)
        elif classname.find('BatchNorm') != -1:
            if m.affine:
                nn.init.constant_(m.weight, 1.0)
                nn.init.constant_(m.bias, 0.0)

    def _weights_init_classifier(self, m):
        classname = m.__class__.__name__
        if classname.find('Linear') != -1:
            nn.init.normal_(m.weight, std=0.001)
            if m.bias:
                nn.init.constant_(m.bias, 0.0)