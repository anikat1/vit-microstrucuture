# Script to count model parameter sizes

import os
import sys
import torch
import yaml

# Add train_simple to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'train_simple'))
from src.arch import MAE, UNETR

def count_finetune_parameters(model, num_heads, depth, decoder_num_heads, decoder_depth, device):
    #total_params = torch.tensor(0,dtype=torch.long)
    decoder_params = torch.tensor(0,dtype=torch.long)
    decoder_attn_params = torch.tensor(0,dtype=torch.long)
    encoder_params = torch.tensor(0,dtype=torch.long)
    encoder_attn_params = torch.tensor(0,dtype=torch.long)
    params_per_gpu = torch.tensor(0,dtype=torch.long)

    for name, param in model.named_parameters():
        print("parameter name ",name," requires_gradient ",param.requires_grad, "size",param.shape, flush=True)

        params_per_gpu = params_per_gpu + torch.prod(torch.tensor(list(param.size()),dtype=torch.int),dtype=torch.long)

        if 'decoder' not in name:
            encoder_params = encoder_params + torch.prod(torch.tensor(list(param.size()),dtype=torch.int),dtype=torch.long)
            if 'attn' in name:
                encoder_attn_params = encoder_attn_params + torch.prod(torch.tensor(list(param.size()),dtype=torch.int),dtype=torch.long)
        else:
            decoder_params = decoder_params + torch.prod(torch.tensor(list(param.size()),dtype=torch.int),dtype=torch.long)
            if 'attn' in name:
                decoder_attn_params = decoder_attn_params + torch.prod(torch.tensor(list(param.size()),dtype=torch.int),dtype=torch.long)

        #if 'attn' not in name and 'mlp' not in name and 'var_agg' not in name: 
        #    total_params = total_params + torch.prod(torch.tensor(list(param.size()),dtype=torch.int),dtype=torch.long)
        #else:
        #    total_params = total_params + tensor_par_size * torch.prod(torch.tensor(list(param.size()),dtype=torch.int),dtype=torch.long)

    print("Attn Params Per Encoder Block:", encoder_attn_params/depth)
    print("Attn Params Per Decoder Block:", decoder_attn_params/decoder_depth)
    print("Params Per Encoder Attention Head:", encoder_attn_params/depth/num_heads)
    print("Params Per Decoder Attention Head:", encoder_attn_params/decoder_depth/decoder_num_heads)
    print("Encoder Params:",encoder_params,flush=True)
    print("Decoder Params:",decoder_params,flush=True)
    #print("total_params before FSDP",total_params,"params_per_gpu",params_per_gpu,flush=True)
    print("torch.cuda.memory_reserved: %fGB"%(torch.cuda.memory_reserved(device)/1024/1024/1024),flush=True)

def count_parameters(model):
    """Count the number of parameters in a model."""
    return sum(p.numel() for p in model.parameters())

def count_parameters_mb(model):
    """Count the memory size of parameters in MB (assuming float32)."""
    param_size = sum(p.numel() * p.element_size() for p in model.parameters())
    return param_size / (1024 ** 2)  # Convert to MB

def main():
    # Load config
    config_path = os.path.join(os.path.dirname(__file__), '..', 'configs', 'crystal', 'base_config.yaml')
    with open(config_path, 'r') as file:
        conf = yaml.safe_load(file)

    # Model parameters
    net_args = conf['model']['net']['init_args']
    tile_size = net_args['tile_size']
    patch_size = net_args['patch_size']
    embed_dim = net_args['embed_dim']
    depth = net_args['depth']
    num_heads = net_args['num_heads']
    mlp_ratio = net_args['mlp_ratio']
    drop_path = net_args['drop_path']
    drop_rate = net_args['drop_rate']
    linear_decoder = net_args['linear_decoder']
    twoD = net_args['twoD']
    use_varemb = net_args['use_varemb']
    feature_size = net_args['feature_size']
    skip_connection = net_args['skip_connection']
    num_classes = conf['data']['num_classes']  # Assuming

    # MAE parameters (if added to config)
    mae_args = conf['model'].get('mae', {}).get('init_args', {})
    mae_img_size = mae_args.get('img_size', tile_size)
    mae_patch_size = mae_args.get('patch_size', patch_size)
    mae_in_chans = mae_args.get('in_chans', 1)  # Assuming
    mae_embed_dim = mae_args.get('embed_dim', embed_dim)
    mae_depth = mae_args.get('depth', depth)
    mae_num_heads = mae_args.get('num_heads', num_heads)
    mae_decoder_depth = mae_args.get('decoder_depth', 8)  # Assuming
    mae_decoder_embed_dim = mae_args.get('decoder_embed_dim', embed_dim // 2)
    mae_decoder_num_heads = mae_args.get('decoder_num_heads', num_heads // 2)
    mae_mlp_ratio = mae_args.get('mlp_ratio', mlp_ratio)
    mae_drop_path_rate = mae_args.get('drop_path_rate', drop_path)
    mae_drop_rate = mae_args.get('drop_rate', drop_rate)
    mae_mask_ratio = mae_args.get('mask_ratio', 0.4)
    mae_linear_decoder = mae_args.get('linear_decoder', linear_decoder)
    mlp_ratio_decoder = conf['model']['net']['init_args']['mlp_ratio_decoder']
    mae_twoD = mae_args.get('twoD', twoD)

    # UNETR parameters (if added to config)
    unetr_args = conf['model'].get('unetr', {}).get('init_args', net_args)
    unetr_patch_size = unetr_args.get('patch_size', patch_size)
    unetr_embed_dim = unetr_args.get('embed_dim', embed_dim)
    unetr_depth = unetr_args.get('depth', depth)
    unetr_num_heads = unetr_args.get('num_heads', num_heads)
    unetr_mlp_ratio = unetr_args.get('mlp_ratio', mlp_ratio)
    unetr_drop_path = unetr_args.get('drop_path', drop_path)
    unetr_drop_rate = unetr_args.get('drop_rate', drop_rate)
    unetr_linear_decoder = unetr_args.get('linear_decoder', linear_decoder)
    unetr_twoD = unetr_args.get('twoD', twoD)
    unetr_use_varemb = unetr_args.get('use_varemb', use_varemb)
    unetr_feature_size = unetr_args.get('feature_size', feature_size)
    unetr_skip_connection = unetr_args.get('skip_connection', skip_connection)
    unetr_in_chans = unetr_args.get('in_chans', 1)
    unetr_num_classes = unetr_args.get('num_classes', num_classes)
    
    device = torch.cuda.current_device()
    
    mae_model = MAE(
        img_size=mae_img_size,
        patch_size=mae_patch_size,
        in_chans=mae_in_chans,
        embed_dim=mae_embed_dim,
        depth=mae_depth,
        num_heads=mae_num_heads,
        decoder_depth=mae_decoder_depth,
        decoder_embed_dim=mae_decoder_embed_dim,
        decoder_num_heads=mae_decoder_num_heads,
        mlp_ratio=mae_mlp_ratio,
        drop_path_rate=mae_drop_path_rate,
        drop_rate=mae_drop_rate,
        mask_ratio=mae_mask_ratio,
        linear_decoder=mae_linear_decoder,
        twoD=mae_twoD,
        global_pool='no_reduce',
        class_token=False,
        mlp_ratio_decoder=mlp_ratio_decoder,
        weight_init='skip',
    ).to(device)
    '''
    # UNETR Model
    unetr_model = UNETR(
        img_size=tile_size,
        patch_size=patch_size,
        embed_dim=unetr_embed_dim,
        depth=unetr_depth,
        num_heads=unetr_num_heads,
        mlp_ratio=unetr_mlp_ratio,
        drop_path_rate=unetr_drop_path,
        drop_rate=unetr_drop_rate,
        linear_decoder=unetr_linear_decoder,
        twoD=unetr_twoD,
        use_varemb=unetr_use_varemb,
        feature_size=unetr_feature_size,
        skip_connection=unetr_skip_connection,
        num_classes=unetr_num_classes,
        class_token=False,
        global_pool='no_reduce',
        weight_init='skip',
    ).to(device)
    
    # Load checkpoint for UNETR
    checkpoint_path = os.path.join(os.path.dirname(__file__), '..', 'checkpoints', 'crystal-unetr', 'crystal_unetr_tl_64_ps_2_train_100.ckpt')
    if os.path.exists(checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        unetr_model.load_state_dict(checkpoint['model_state_dict'])
        print("Loaded checkpoint for UNETR.")
    else:
        print("Checkpoint not found, using initialized model.")
    '''
    # Count parameters
    count_finetune_parameters(mae_model, num_heads, depth, mae_num_heads, mae_depth, device)
    mae_params = count_parameters(mae_model)
    mae_size_mb = count_parameters_mb(mae_model)
    '''
    count_finetune_parameters(unetr_model, num_heads, depth, unetr_num_heads, unetr_depth, device)
    unetr_params = count_parameters(unetr_model)
    unetr_size_mb = count_parameters_mb(unetr_model)

    # Count encoder and decoder params if available
    if hasattr(unetr_model, 'encoder'):
        encoder_params = count_parameters(unetr_model.encoder)
        encoder_size_mb = count_parameters_mb(unetr_model.encoder)
    else:
        encoder_params = 0
        encoder_size_mb = 0.0

    if hasattr(unetr_model, 'decoder'):
        decoder_params = count_parameters(unetr_model.decoder)
        decoder_size_mb = count_parameters_mb(unetr_model.decoder)
    else:
        decoder_params = 0
        decoder_size_mb = 0.0
    '''
    #total_params = mae_params + unetr_params
    #total_size_mb = mae_size_mb + unetr_size_mb
    
    print("Model Parameter Counts:")
    print(f"MAE: {mae_params:,} parameters ({mae_size_mb:.2f} MB)")
    '''
    print(f"UNETR: {unetr_params:,} parameters ({unetr_size_mb:.2f} MB)")
    if encoder_params > 0:
        print(f"UNETR Encoder: {encoder_params:,} parameters ({encoder_size_mb:.2f} MB)")
    if decoder_params > 0:
        print(f"UNETR Decoder: {decoder_params:,} parameters ({decoder_size_mb:.2f} MB)")
    #print(f"Whole Model (MAE + UNETR): {total_params:,} parameters ({total_size_mb:.2f} MB)")
    '''
if __name__ == "__main__":
    main()