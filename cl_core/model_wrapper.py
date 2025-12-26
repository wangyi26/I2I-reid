import torch
import torch.nn as nn
from .heads import build_head

class UniversalCLModel(nn.Module):
    """
    通用持续学习模型包装器 (Universal Continual Learning Model Wrapper)
    兼容旧版 CLModelWrapper 的用法，同时支持多任务扩展。
    """
    def __init__(self, original_model, feature_dim):
        super().__init__()
        # 1. 劫持 Backbone
        self.backbone = original_model.base
        self.in_planes = feature_dim
        
        # 2. 任务 Heads 容器
        self.heads = nn.ModuleDict()
        self.current_task = None
        
        # 记录每个任务的类型
        self.task_types = {} 
        
        # [关键保留] 显式存储测试时的特征模式 (before/after)
        # 默认为 'before' (ViT ReID 最佳实践)
        self.test_neck_feat = 'before'

    def add_task(self, task_name, num_classes=None, task_type='reid', init_fn=None, **kwargs):
        """
        通用添加任务接口 (兼容旧版用法)。
        
        用法 1 (标准 ReID, 像原来一样):
            model.add_task("Market1501", 751)
            
        用法 2 (未来扩展任务):
            model.add_task("CocoPose", task_type='pose', num_joints=17)
        """
        if task_name in self.heads: 
            print(f"Task {task_name} already exists.")
            return

        # 兼容性处理：如果传入了 num_classes，自动塞入 kwargs
        if num_classes is not None:
            kwargs['num_classes'] = num_classes

        print(f"==> Adding Task [{task_name}] Type: [{task_type}] Params: {kwargs}")
        
        # 调用工厂构建 Head
        head = build_head(task_type, self.in_planes, **kwargs)
        # 如果外部传入了 init_fn (例如 make_model.weights_init_classifier), 则应用它
        # if init_fn is not None:
        #     print(f"    -> Applying custom initialization: {init_fn.__name__}")
        #     head.apply(init_fn)
        # else:
        #     # 如果没传，保持默认 (PyTorch default or build_head internal default)
        #     pass
        
        self.heads[task_name] = head
        self.task_types[task_name] = task_type
        self.current_task = task_name

    def set_current_task(self, task_name):
        if task_name not in self.heads:
            raise ValueError(f"Task {task_name} not found in model.")
        self.current_task = task_name

    def forward(self, x, **kwargs):
        # 1. Backbone 提取特征
        feat_tuple = self.backbone(x, **kwargs)
        
        # 统一处理特征输出 (适配 ViT/TransReID)
        if isinstance(feat_tuple, (tuple, list)):
            global_feat = feat_tuple[0]
            # 某些任务(如Pose)可能需要 spatial feature (feat_tuple[1])
            # 这里简单处理，后续做Pose时可扩展
            featmaps = feat_tuple[1] if len(feat_tuple) > 1 else None
        else:
            global_feat = feat_tuple
            featmaps = None

        # 如果没有指定任务，直接返回骨干特征
        if self.current_task is None:
            return global_feat

        # 2. 获取当前任务信息
        head = self.heads[self.current_task]
        current_type = self.task_types[self.current_task]

        # === 分支 A: 标准 ReID 任务 (你的当前需求) ===
        if current_type == 'reid':
            feat_cls, feat = head(global_feat)
            
            if self.training:
                cls_score = head.classifier(feat_cls)
                return cls_score, global_feat, featmaps
            else:
                if self.test_neck_feat == 'after':
                    return feat, featmaps
                else:
                    # 默认 'before' -> 返回原始 global_feat
                    return global_feat, featmaps
        # === 分支 B: 其他任务 (Pose, Parsing, Attribute) ===
        else:
            # 对于非 ReID 任务，通常直接返回 Head 的输出
            # 如果是 Pose，输入可能是 featmaps 而不是 global_feat
            # 这里留作未来扩展接口
            input_feat = featmaps if featmaps is not None else global_feat
            return head(input_feat)