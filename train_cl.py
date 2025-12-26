import os
import argparse
import torch
import copy
import random
import numpy as np
import logging
from config import cfg
from utils.logger import setup_logger
from datasets import make_dataloader
from model import make_model
from solver import make_optimizer, WarmupMultiStepLR
from solver.scheduler_factory import create_scheduler  # <--- [修复] 引入 create_scheduler
from loss import make_loss
from processor import do_train, do_inference, do_train_cl

# from cl_model import CLModelWrapper
from cl_core.model_wrapper import UniversalCLModel
from cl_core.algorithms import build_algorithm

from model.make_model import weights_init_classifier, weights_init_kaiming

def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = True

def reset_config(config_file, opts=None):
    """重置全局cfg配置"""
    cfg.defrost()
    cfg.merge_from_file(config_file)
    if opts:
        cfg.merge_from_list(opts)
    cfg.freeze()

def cleanup_logger(logger_name):
    """清理Logger，防止多任务日志重叠"""
    logger = logging.getLogger(logger_name)
    while logger.handlers:
        logger.removeHandler(logger.handlers[0])

def make_cl_optimizer(cfg, model, center_criterion, backbone_lr_scale=1.0):
    params = []
    
    # 定义不需要 decay 的关键词 (Transformer 标准)
    # pos_embed: 位置编码
    # cls_token: 类别 Token
    # dist_token: 蒸馏 Token (如果有)
    # bias: 偏置
    # norm: LayerNorm / BatchNorm
    no_decay_keys = ['pos_embed', 'cls_token', 'dist_token', 'bias', 'norm', 'bn']

    # === 1. Backbone 参数处理 ===
    for key, value in model.backbone.named_parameters():
        if not value.requires_grad:
            continue
            
        lr = cfg.SOLVER.BASE_LR * backbone_lr_scale
        
        # 默认使用配置文件的 decay
        weight_decay = cfg.SOLVER.WEIGHT_DECAY
        
        # [核心修复] 如果参数名包含任何 no_decay 关键词，强制 weight_decay = 0.0
        if any(nd in key for nd in no_decay_keys):
            weight_decay = 0.0

        params += [{"params": [value], "lr": lr, "weight_decay": weight_decay}]

    # === 2. Heads 参数处理 ===
    for key, value in model.heads.named_parameters():
        if not value.requires_grad:
            continue
        
        lr = cfg.SOLVER.BASE_LR
        
        weight_decay = cfg.SOLVER.WEIGHT_DECAY
        # Head 部分同样保护 bias 和 BN
        if any(nd in key for nd in no_decay_keys):
            weight_decay = 0.0
            
        params += [{"params": [value], "lr": lr, "weight_decay": weight_decay}]

    # 3. 优化器构建 (保持不变)
    if cfg.SOLVER.OPTIMIZER_NAME == 'SGD':
        optimizer = torch.optim.SGD(params, momentum=cfg.SOLVER.MOMENTUM)
    elif cfg.SOLVER.OPTIMIZER_NAME == 'Adam':
        optimizer = torch.optim.Adam(params)
    elif cfg.SOLVER.OPTIMIZER_NAME == 'AdamW':
        optimizer = torch.optim.AdamW(params, lr=cfg.SOLVER.BASE_LR, weight_decay=cfg.SOLVER.WEIGHT_DECAY)
    else:
        optimizer = torch.optim.SGD(params, momentum=cfg.SOLVER.MOMENTUM)

    # 4. Center Loss 优化器
    optimizer_center = torch.optim.SGD(center_criterion.parameters(), lr=cfg.SOLVER.CENTER_LR)
    
    return optimizer, optimizer_center
def evaluate_all_tasks(model, seen_tasks, output_dir):
    """
    在所有已学过的任务上评估模型
    seen_tasks: list of (task_name, config_file, num_classes)
    """
    global cfg
    
    # 清理旧的 eval logger (如果有)
    cleanup_logger("transreid")
    logger = setup_logger("transreid", output_dir, if_train=False)
    
    logger.info("\n" + "=" * 20 + " START CL EVALUATION " + "=" * 20)
    
    # 记录每个任务的性能
    results = {}
    
    # 备份当前配置
    backup_cfg = cfg.clone()

    for task_name, config_file, _ in seen_tasks:
        logger.info(f"Evaluating on Task: {task_name} ...")
        
        # 1. 切换 Config 以加载对应的数据集
        # 注意：这里不应用 opts，只加载基础配置，因为测试不需要改 LR 等训练参数
        reset_config(config_file)
        
        # 2. 重新构建数据加载器 (Validation Loader)
        # 我们只需要 val_loader, 其他可以用 _ 忽略
        model.test_neck_feat = cfg.TEST.NECK_FEAT
        logger.info(f"Test Config: NECK_FEAT={model.test_neck_feat}, RE_RANKING={cfg.TEST.RE_RANKING}")
        
        _, _, val_loader, num_query, _, _, _ = make_dataloader(cfg)
        logger.info(f"Loaded {len(val_loader.dataset)} images for testing.")
        
        # 3. 切换模型的 Head 到对应任务
        model.set_current_task(task_name)
        
        # 4. 执行推理
        # do_inference 返回 Rank-1 和 Rank-5
        rank1, rank5 = do_inference(cfg, model, val_loader, num_query)
        
        results[task_name] = {'Rank-1': rank1, 'Rank-5': rank5}
        logger.info(f"Task [{task_name}] Result: Rank-1={rank1:.1%}, Rank-5={rank5:.1%}")

    # 恢复配置
    cfg = backup_cfg

    logger.info("-" * 50)
    logger.info("Summary of Continual Learning Performance:")
    for t, res in results.items():
        logger.info(f"{t}: Rank-1: {res['Rank-1']:.1%}, Rank-5: {res['Rank-5']:.1%}")
    logger.info("=" * 60 + "\n")



def load_pretrained_task1_model(config_file, model_path, task_name, num_classes):
    """
    加载一个标准的预训练 ReID 模型（非 CL 结构），并将其转换为 CLModelWrapper 结构。
    适用于直接加载你之前跑完的 Market1501 模型。
    """
    import os
    global cfg
    print(f"\n[CL Manager] 正在加载 Task 1 已训练模型: {model_path}")
    
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"找不到模型文件: {model_path}")

    # 1. 临时切换到 Task 1 的配置 (为了正确构建模型结构)
    # 我们需要临时 defrost cfg 来加载配置，然后再 freeze
    current_cfg_state = cfg.clone()
    cfg.defrost()
    cfg.merge_from_file(config_file)
    cfg.freeze()
    
    # 2. 构建原始的标准模型 (使用你原有的 make_model)
    # 注意：这里不需要 pretrain_choice='imagenet'，因为我们要加载的是你自己的权重
    print(f"[CL Manager] 构建原始模型架构...")
    original_model = make_model(cfg, num_class=num_classes, camera_num=0, view_num=0, semantic_weight=cfg.MODEL.SEMANTIC_WEIGHT)
    
    # 3. 加载权重 (.pth)
    # 你的 make_model 返回的对象 (Backbone 或 build_transformer) 都有 load_param 方法
    # 注意：load_param 通常处理 'module.' 前缀和路径加载
    try:
        original_model.load_param(model_path)
    except Exception as e:
        print(f"[Warning] 使用 load_param 失败，尝试直接 load_state_dict: {e}")
        state_dict = torch.load(model_path, map_location='cpu')
        if 'state_dict' in state_dict:
            state_dict = state_dict['state_dict']
        # 移除 module. 前缀 (如果存在)
        new_state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
        original_model.load_state_dict(new_state_dict, strict=False)
        
    print(f"[CL Manager] 成功将权重加载到原始模型。")

    # 4. 构建 CL 包装器 (Wrapper)
    # 获取特征维度 (根据你的代码，base.in_planes 或 num_features[-1])
    if hasattr(original_model, 'in_planes'):
        feat_dim = original_model.in_planes
    else:
        feat_dim = original_model.base.num_features[-1]
        
    #cl_model = CLModelWrapper(original_model, feat_dim)
    cl_model = UniversalCLModel(original_model, feat_dim)
    
    # 5. 初始化 Task 1 的 Head 结构
    cl_model.add_task(task_name, num_classes)
    
    # 6. 【关键步骤】权重迁移 (Migration)
    # 将原始模型的 BNNeck 和 Classifier 权重复制到 CL Wrapper 的 heads 中
    print(f"[CL Manager] 正在迁移分类头权重到 CL Wrapper...")
    

    target_head = cl_model.heads[task_name] # 获取 ReIDHead 对象
    
    if hasattr(original_model, 'bottleneck') and original_model.bottleneck is not None:
        target_head.bottleneck.load_state_dict(original_model.bottleneck.state_dict())
        
    if hasattr(original_model, 'classifier') and original_model.classifier is not None:
        target_head.classifier.load_state_dict(original_model.classifier.state_dict())
    # 恢复全局配置
    
    cfg = current_cfg_state
    
    # 设置当前任务上下文并转到 GPU
    cl_model.set_current_task(task_name)
    cl_model.cuda()
    
    return cl_model
def train_one_task(task_name, config_file, opts, prev_model=None, task_id=0, cl_method='finetuning', prev_algorithm=None):
    """
    训练单个任务的通用函数
    Args:
        task_name: 任务名称 (如 Market1501)
        config_file: 配置文件路径
        opts: 命令行参数列表
        prev_model: 上一个任务训练好的模型 (如果是 Task 1 则为 None)
        task_id: 任务索引 (0, 1, 2...)
        cl_method: 持续学习算法名称 ('finetuning', 'ewc', 'er')
    """
    
    # 1. 配置加载与合并
    cfg.defrost()
    cfg.merge_from_file(config_file)

    if opts: 
        cfg.merge_from_list(opts)
    
    # 后续任务特定逻辑 (不重新加载 ImageNet 权重，防止覆盖学到的知识)
    if task_id > 0:
        cfg.MODEL.PRETRAIN_CHOICE = 'self' 
        
    cfg.OUTPUT_DIR = os.path.join(cfg.OUTPUT_DIR, f"CL_Step{task_id+1}_{task_name}")
    cfg.freeze()

    if not os.path.exists(cfg.OUTPUT_DIR): os.makedirs(cfg.OUTPUT_DIR)

    # 2. Logger 设置
    # 清理旧 handler 防止重复打印
    logger_name = "transreid"
    logger = logging.getLogger(logger_name)
    while logger.handlers: logger.removeHandler(logger.handlers[0])
    
    logger = setup_logger(logger_name, cfg.OUTPUT_DIR, if_train=True)
    logger.info(f"Start Training CL Task {task_id+1}: {task_name}")
    logger.info(f"Using CL Algorithm: {cl_method}")
    logger.info(f"Optimizer: {cfg.SOLVER.OPTIMIZER_NAME}, Base LR: {cfg.SOLVER.BASE_LR}")
    
    # 3. 数据准备
    # set_seed(cfg.SOLVER.SEED) # 建议保留随机种子设置
    # os.environ['CUDA_VISIBLE_DEVICES'] = cfg.MODEL.DEVICE_ID
    train_loader, train_loader_normal, val_loader, num_query, num_classes, camera_num, view_num = make_dataloader(cfg)
    
    # 4. 模型构建 / 继承
    if prev_model is None:
        logger.info("Building Base Model (Task 1)...")
        # 第一次构建 Backbone
        base_model = make_model(cfg, num_class=num_classes, camera_num=camera_num, view_num=view_num, semantic_weight=cfg.MODEL.SEMANTIC_WEIGHT)
        
        # 获取特征维度
        if hasattr(base_model, 'in_planes'): feat_dim = base_model.in_planes
        else: feat_dim = base_model.base.num_features[-1]
            
        # 包装模型
        model = UniversalCLModel(base_model, feat_dim)
    else:
        logger.info("Inheriting Previous CL Model...")
        model = prev_model

    # 添加当前任务的 Head
    # task_type='reid' 是为了适应 UniversalCLModel 的扩展性
    model.add_task(task_name,  num_classes=num_classes)
    # print(f"分类头初始化应用{init_fn.__name__ if init_fn is not None else '默认初始化'}")
    model.set_current_task(task_name)
    model.cuda()

    # 5. 构建 Loss 和 优化器
    loss_func, center_criterion = make_loss(cfg, num_classes=num_classes)
    
    # 应用差分学习率策略 (make_cl_optimizer 是之前定义的函数)
    if task_id == 0:
        # 第一个任务：全量微调，backbone 学习率不打折
        optimizer, optimizer_center = make_cl_optimizer(cfg, model, center_criterion, backbone_lr_scale=1.0)
    else:
        # 后续任务：Backbone x0.1 (保护旧知识), Head x1.0 (快速学习)
        logger.info("Applying Differential Learning Rate: Backbone x1.0, Heads x1.0")
        optimizer, optimizer_center = make_cl_optimizer(cfg, model, center_criterion, backbone_lr_scale=1.0)
    
    # 构建 Scheduler
    if cfg.SOLVER.WARMUP_METHOD == 'cosine':
        scheduler = create_scheduler(cfg, optimizer)
    else:
        scheduler = WarmupMultiStepLR(optimizer, cfg.SOLVER.STEPS, cfg.SOLVER.GAMMA, 
                                      cfg.SOLVER.WARMUP_FACTOR, cfg.SOLVER.WARMUP_EPOCHS, 
                                      cfg.SOLVER.WARMUP_METHOD)

    # ====================================================
    # [核心修改] 构建算法并移交控制权
    # ====================================================
    
    # 实例化算法 (传入 optimizer 和 optimizer_center)
    # 可以在这里通过 kwargs 传入超参，如 ewc_lambda, buffer_size 等
    algorithm = build_algorithm(
        cl_method, 
        model, 
        optimizer, 
        optimizer_center=optimizer_center, # 必须传入 center loss 优化器
        ewc_lambda=cfg.CL.EWC_LAMBDA if hasattr(cfg, 'CL') else 5000, # 可选：从cfg读取超参
        buffer_size=2000
    )

    if prev_algorithm is not None:
        if hasattr(prev_algorithm, 'fisher'):
            algorithm.fisher = prev_algorithm.fisher
            algorithm.params = prev_algorithm.params
            algorithm.valid_keys = prev_algorithm.valid_keys
            logger.info(f"Inherited Fisher Matrix from previous task. Protected params: {len(algorithm.fisher)}")
        if hasattr(prev_algorithm, 'buffer'):
            algorithm.buffer = prev_algorithm.buffer

    # 使用 do_train_cl 替代 do_train
    do_train_cl(
        cfg,
        algorithm,      # 传入算法对象
        train_loader,
        val_loader,
        scheduler,
        loss_func,      # 传入 loss 计算函数 (闭包会在 do_train_cl 里定义)
        num_query,
        task_id
    )
    
    # ====================================================
    
    # 保存最终模型
    save_path = os.path.join(cfg.OUTPUT_DIR, f"{task_name}_final.pth")
    torch.save(model.state_dict(), save_path)
    logger.info(f"Task {task_name} finished. Model saved to {save_path}")
    
    return model, algorithm

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Continual Learning Training")
    parser.add_argument("--config_file", default="", type=str)
    parser.add_argument("--cl_method", default="finetuning", type=str, help="CL algorithm: finetuning, ewc, er")
    parser.add_argument("opts", default=None, nargs=argparse.REMAINDER)
    args = parser.parse_args()

    # === 定义任务序列 ===
    # 任务 1: Market1501
    task1_name = "Market1501"
    task1_config = "configs/market/vit_tiny.yml" # 确保路径正确
    task1_classes = 751

    # # 如果留空 ""，则会从 ImageNet 预训练开始从头训练 Task 1
    # task1_pretrained_path = "./log/market1501/vit_tiny/transformer_120.pth"
    task1_pretrained_path = ""
    # # 任务 2: MSMT17
    task2_name = "MSMT17"
    task2_config = "configs/msmt17/vit_tiny.yml" # 确保路径正确
    task2_classes = 1041

    # # 任务 1: MSMT17
    # task1_name = "MSMT17"
    # task1_config = "configs/msmt17/vit_tiny.yml" # 确保路径正确
    # task1_classes = 1041

    # # task1_pretrained_path = "./log/msmt17/vit_tiny/transformer_120.pth" 
    # task1_pretrained_path = ""
    # # 任务 2: MARKET1501
    # task2_name = "Market1501"
    # task2_config = "configs/market/vit_tiny.yml" # 确保路径正确
    # task2_classes = 751


    curr_model = None
    curr_algorithm = None
    seen_tasks = []

    # ================= 阶段 1: 处理 Market1501 =================
    if task1_pretrained_path and os.path.exists(task1_pretrained_path):
        # [情况 A] 加载已有模型
        print(f"\n{'='*20} Task 1: {task1_name} (Load Pretrained) {'='*20}")
        curr_model = load_pretrained_task1_model( 
            task1_config, 
            task1_pretrained_path, 
            task1_name, 
            task1_classes
        )
        # 记录已学任务，方便后续评估
        if args.cl_method in ['ewc']:
            print(f"[{args.cl_method.upper()}] Pre-calculating stats for Task 1 ({task1_name})...")
            
            # 1. 临时加载 Task 1 数据
            reset_config(task1_config, args.opts)
            train_loader, _, _, _, num_classes, _, _ = make_dataloader(cfg)
            loss_func, center_criterion = make_loss(cfg, num_classes=num_classes)
            
            # 2. 构建临时 Optimizer (只为构建 Algorithm，不真正更新)
            optim, optim_c = make_cl_optimizer(cfg, curr_model, center_criterion)
            
            # 3. 构建 Algorithm
            curr_algorithm = build_algorithm(args.cl_method, curr_model, optim, optimizer_center=optim_c, ewc_lambda=5000)
            
            # 4. 定义辅助 Loss 函数
            def val_loss_helper(outputs, targets, target_cam):
                if isinstance(outputs, (tuple, list)):
                    score, feat = outputs[0], outputs[1]
                else:
                    score, feat = outputs, None
                return loss_func(score, feat, targets, target_cam)
            
            # 5. 执行 on_task_end (计算 Fisher)
            curr_model.cuda()
            curr_algorithm.on_task_end(train_loader, val_loss_helper)
            print(f"[{args.cl_method.upper()}] Stats calculated.")
        seen_tasks.append((task1_name, task1_config, None))
        
        
    else:
        # [情况 B] 从头训练
        print(f"\n{'='*20} Task 1: {task1_name} (Train from Scratch) {'='*20}")
        curr_model, curr_algorithm = train_one_task(task1_name, task1_config, args.opts,  prev_model=None, task_id=0,cl_method=args.cl_method)
        seen_tasks.append((task1_name, task1_config, None))

    # ================= 阶段 2: 持续学习 MSMT17 =================
    print(f"\n{'='*20} Task 2: {task2_name} (Continual Learning) {'='*20}")
    
    # 使用上一步得到的 curr_model 作为起点 (prev_model)
    curr_model, curr_algorithm = train_one_task(
        task2_name, 
        task2_config, 
        args.opts, 
        prev_model=curr_model, 
        task_id=1,
        cl_method=args.cl_method,
        prev_algorithm=curr_algorithm
    )
    # 记录 MSMT17
    seen_tasks.append((task2_name, task2_config, None))

