
from functools import lru_cache

from typing import Callable, Dict, Optional, Set, Tuple, Type, Union, List
try:
    from typing import Literal
except ImportError:
    from typing_extensions import Literal
from functools import partial
import math
import numpy as np
import torch
import torch.nn as nn
from .building_blocks import Block, PatchEmbed, Mlp, DropPath, AttentionPoolLatent, PatchDropout, \
    trunc_normal_, resample_patch_embed, resample_abs_pos_embed, \
    get_act_layer, get_norm_layer, LayerType, \
    MyUnetBlock
from torch.jit import Final

from timm.models._manipulate import named_apply, checkpoint_seq

from .utils.pos_embed import (
    get_1d_sincos_pos_embed_from_grid,
    get_2d_sincos_pos_embed,
    get_3d_sincos_pos_embed,
)
import torch.distributed as dist

from einops import rearrange

from monai.networks.blocks import UnetrBasicBlock, UnetrPrUpBlock, UnetrUpBlock
from monai.networks.blocks.dynunet_block import UnetOutBlock

#from timm.models._features import feature_take_indices
#Hacked in since feature_take_indices isn't included in Timm Release, maybe update timm package in conda environment
def feature_take_indices(
        num_features: int,
        indices: Optional[Union[int, List[int]]] = None,
        as_set: bool = False,
) -> Tuple[List[int], int]:
    """ Determine the absolute feature indices to 'take' from.

    Note: This function can be called in forwar() so must be torchscript compatible,
    which requires some incomplete typing and workaround hacks.

    Args:
        num_features: total number of features to select from
        indices: indices to select,
          None -> select all
          int -> select last n
          list/tuple of int -> return specified (-ve indices specify from end)
        as_set: return as a set

    Returns:
        List (or set) of absolute (from beginning) indices, Maximum index
    """
    if indices is None:
        indices = num_features  # all features if None

    if isinstance(indices, int):
        # convert int -> last n indices
        torch._assert(0 < indices <= num_features, f'last-n ({indices}) is out of range (1 to {num_features})')
        take_indices = [num_features - indices + i for i in range(indices)]
    else:
        take_indices: List[int] = []
        for i in indices:
            idx = num_features + i if i < 0 else i
            torch._assert(0 <= idx < num_features, f'feature index {idx} is out of range (0 to {num_features - 1})')
            take_indices.append(idx)

    if not torch.jit.is_scripting() and as_set:
        return set(take_indices), max(take_indices)

    return take_indices, max(take_indices)

def init_weights_vit_timm(module: nn.Module, name: str = '') -> None:
    """ ViT weight initialization, original timm impl (for reproducibility) """
    if isinstance(module, nn.Linear):
        trunc_normal_(module.weight, std=.02)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif hasattr(module, 'init_weights'):
        module.init_weights()


def init_weights_vit_jax(module: nn.Module, name: str = '', head_bias: float = 0.0) -> None:
    """ ViT weight initialization, matching JAX (Flax) impl """
    if isinstance(module, nn.Linear):
        if name.startswith('head'):
            nn.init.zeros_(module.weight)
            nn.init.constant_(module.bias, head_bias)
        else:
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.normal_(module.bias, std=1e-6) if 'mlp' in name else nn.init.zeros_(module.bias)
    elif isinstance(module, nn.Conv2d):
        lecun_normal_(module.weight)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif hasattr(module, 'init_weights'):
        module.init_weights()


def init_weights_vit_moco(module: nn.Module, name: str = '') -> None:
    """ ViT weight initialization, matching moco-v3 impl minus fixed PatchEmbed """
    if isinstance(module, nn.Linear):
        if 'qkv' in name:
            # treat the weights of Q, K, V separately
            val = math.sqrt(6. / float(module.weight.shape[0] // 3 + module.weight.shape[1]))
            nn.init.uniform_(module.weight, -val, val)
        else:
            nn.init.xavier_uniform_(module.weight)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif hasattr(module, 'init_weights'):
        module.init_weights()


def get_init_weights_vit(mode: str = 'jax', head_bias: float = 0.0) -> Callable:
    if 'jax' in mode:
        return partial(init_weights_vit_jax, head_bias=head_bias)
    elif 'moco' in mode:
        return init_weights_vit_moco
    else:
        return init_weights_vit_timm

def global_pool_nlc(
        x: torch.Tensor,
        pool_type: str = 'token',
        num_prefix_tokens: int = 1,
        reduce_include_prefix: bool = False,
):
    if not pool_type:
        return x

    if pool_type == 'token':
        x = x[:, 0]  # class token
    elif pool_type == 'no_reduce':
        x = x[:, num_prefix_tokens:]
    else:
        x = x if reduce_include_prefix else x[:, num_prefix_tokens:]
        if pool_type == 'avg':
            x = x.mean(dim=1)
        elif pool_type == 'avgmax':
            x = 0.5 * (x.amax(dim=1) + x.mean(dim=1))
        elif pool_type == 'max':
            x = x.amax(dim=1)
        else:
            assert not pool_type, f'Unknown pool type {pool_type}'

    return x

class VisionTransformer(nn.Module):
    """ Vision Transformer

    A PyTorch impl of : `An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale`
        - https://arxiv.org/abs/2010.11929
    """
    dynamic_img_size: Final[bool]

    def __init__(
            self,
            img_size: Union[int, Tuple[int, int], Tuple[int,int,int]] = 224,
            patch_size: Union[int, Tuple[int, int], Tuple[int,int,int]] = 16,
            in_chans: int = 3,
            num_classes: int = 1000,
            global_pool: Literal['', 'avg', 'avgmax', 'max', 'token', 'map', 'noreduce'] = 'token',
            embed_dim: int = 768,
            depth: int = 12,
            num_heads: int = 12,
            mlp_ratio: float = 4.,
            qkv_bias: bool = True,
            qk_norm: bool = False,
            init_values: Optional[float] = None,
            class_token: bool = True,
            pos_embed: str = 'learn',
            no_embed_class: bool = False,
            reg_tokens: int = 0,
            pre_norm: bool = False,
            fc_norm: Optional[bool] = None,
            dynamic_img_size: bool = False,
            dynamic_img_pad: bool = False,
            drop_rate: float = 0.,
            pos_drop_rate: float = 0.,
            patch_drop_rate: float = 0.,
            proj_drop_rate: float = 0.,
            attn_drop_rate: float = 0.,
            drop_path_rate: float = 0.,
            weight_init: Literal['skip', 'jax', 'jax_nlhb', 'moco', ''] = '',
            fix_init: bool = False,
            embed_layer: Callable = PatchEmbed,
            norm_layer: Optional[LayerType] = None,
            act_layer: Optional[LayerType] = None,
            block_fn: Type[nn.Module] = Block,
            mlp_layer: Type[nn.Module] = Mlp,
            twoD: Optional[bool] = True,
    ) -> None:
        """
        Args:
            img_size: Input image size.
            patch_size: Patch size.
            in_chans: Number of image input channels.
            num_classes: Number of classes for classification head.
            global_pool: Type of global pooling for final sequence (default: 'token').
            embed_dim: Transformer embedding dimension.
            depth: Depth of transformer.
            num_heads: Number of attention heads.
            mlp_ratio: Ratio of mlp hidden dim to embedding dim.
            qkv_bias: Enable bias for qkv projections if True.
            init_values: Layer-scale init values (layer-scale enabled if not None).
            class_token: Use class token.
            no_embed_class: Don't include position embeddings for class (or reg) tokens.
            reg_tokens: Number of register tokens.
            fc_norm: Pre head norm after pool (instead of before), if None, enabled when global_pool == 'avg'.
            drop_rate: Head dropout rate.
            pos_drop_rate: Position embedding dropout rate.
            attn_drop_rate: Attention dropout rate.
            drop_path_rate: Stochastic depth rate.
            weight_init: Weight initialization scheme.
            fix_init: Apply weight initialization fix (scaling w/ layer index).
            embed_layer: Patch embedding layer.
            norm_layer: Normalization layer.
            act_layer: MLP activation layer.
            block_fn: Transformer block layer.
            twoD: Input is two or three dimensionsal
        """
        super().__init__()
        assert global_pool in ('', 'avg', 'avgmax', 'max', 'token', 'map', 'no_reduce')
        assert class_token or global_pool != 'token'
        assert pos_embed in ('', 'none', 'learn')
        use_fc_norm = global_pool in ('avg', 'avgmax', 'max') if fc_norm is None else fc_norm
        norm_layer = get_norm_layer(norm_layer) or partial(nn.LayerNorm, eps=1e-6)
        act_layer = get_act_layer(act_layer) or nn.GELU

        self.num_classes = num_classes
        self.global_pool = global_pool
        self.num_features = self.head_hidden_size = self.embed_dim = embed_dim  # for consistency with other models
        self.num_prefix_tokens = 1 if class_token else 0
        self.num_prefix_tokens += reg_tokens
        self.num_reg_tokens = reg_tokens
        self.has_class_token = class_token
        self.no_embed_class = no_embed_class  # don't embed prefix positions (includes reg)
        self.dynamic_img_size = dynamic_img_size
        self.grad_checkpointing = False
        self.in_chans = in_chans
        self.patch_size = patch_size
        self.twoD = twoD
        self.mlp_ratio = mlp_ratio
        self.qkv_bias = qkv_bias
        self.qk_norm = qk_norm
        self.drop_path_rate = drop_path_rate
        self.block_fn = block_fn
        self.img_size = img_size

        embed_args = {}
        if dynamic_img_size:
            # flatten deferred until after pos embed
            embed_args.update(dict(strict_img_size=False, output_fmt='NHWC'))
        self.patch_embed = embed_layer(
            img_size=img_size,
            patch_size=patch_size,
            in_chans=in_chans,
            embed_dim=embed_dim,
            bias=not pre_norm,  # disable bias if pre-norm is used (e.g. CLIP)
            dynamic_img_pad=dynamic_img_pad,
            twoD=twoD,
            **embed_args,
        )
        num_patches = self.patch_embed.num_patches
        self.num_patches = num_patches
        reduction = self.patch_embed.feat_ratio() if hasattr(self.patch_embed, 'feat_ratio') else patch_size

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim)) if class_token else None
        self.reg_token = nn.Parameter(torch.zeros(1, reg_tokens, embed_dim)) if reg_tokens else None
        embed_len = num_patches if no_embed_class else num_patches + self.num_prefix_tokens
        self.embed_len = embed_len
        self.embed_dim = embed_dim
        if not pos_embed or pos_embed == 'none':
            self.pos_embed = None
        else:
            self.pos_embed = nn.Parameter(torch.randn(1, embed_len, embed_dim) * .02)
        self.pos_drop = nn.Dropout(p=pos_drop_rate)
        if patch_drop_rate > 0:
            self.patch_drop = PatchDropout(
                patch_drop_rate,
                num_prefix_tokens=self.num_prefix_tokens,
            )
        else:
            self.patch_drop = nn.Identity()
        self.norm_pre = norm_layer(embed_dim) if pre_norm else nn.Identity()

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]  # stochastic depth decay rule
        self.blocks = nn.Sequential(*[
            block_fn(
                dim=embed_dim,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                qk_norm=qk_norm,
                init_values=init_values,
                proj_drop=proj_drop_rate,
                attn_drop=attn_drop_rate,
                drop_path=dpr[i],
                norm_layer=norm_layer,
                act_layer=act_layer,
                mlp_layer=mlp_layer,
            )
            for i in range(depth)])
        self.feature_info = [
            dict(module=f'blocks.{i}', num_chs=embed_dim, reduction=reduction) for i in range(depth)]
        self.norm = norm_layer(embed_dim) if not use_fc_norm else nn.Identity()

        # Classifier Head
        if global_pool == 'map':
            self.attn_pool = AttentionPoolLatent(
                self.embed_dim,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                norm_layer=norm_layer,
            )
        else:
            self.attn_pool = None
        self.fc_norm = norm_layer(embed_dim) if use_fc_norm else nn.Identity()
        self.head_drop = nn.Dropout(drop_rate)
        self.head = nn.Linear(self.embed_dim, num_classes) if num_classes > 0 else nn.Identity()

        if weight_init != 'skip':
            self.init_weights(weight_init)
        if fix_init:
            self.fix_init_weight()

    def fix_init_weight(self):
        def rescale(param, _layer_id):
            param.div_(math.sqrt(2.0 * _layer_id))

        for layer_id, layer in enumerate(self.blocks):
            rescale(layer.attn.proj.weight.data, layer_id + 1)
            rescale(layer.mlp.fc2.weight.data, layer_id + 1)

    def init_weights(self, mode: str = '') -> None:
        assert mode in ('jax', 'jax_nlhb', 'moco', '')
        head_bias = -math.log(self.num_classes) if 'nlhb' in mode else 0.
        if self.pos_embed is not None:
            trunc_normal_(self.pos_embed, std=.02)
        if self.cls_token is not None:
            nn.init.normal_(self.cls_token, std=1e-6)
        if self.reg_token is not None:
            nn.init.normal_(self.reg_token, std=1e-6)
        named_apply(get_init_weights_vit(mode, head_bias), self)

    def _init_weights(self, m: nn.Module) -> None:
        # this fn left here for compat with downstream users
        init_weights_vit_timm(m)

    @torch.jit.ignore()
    def load_pretrained(self, checkpoint_path: str, prefix: str = '') -> None:
        _load_weights(self, checkpoint_path, prefix)

    @torch.jit.ignore
    def no_weight_decay(self) -> Set:
        return {'pos_embed', 'cls_token', 'dist_token'}

    @torch.jit.ignore
    def group_matcher(self, coarse: bool = False) -> Dict:
        return dict(
            stem=r'^cls_token|pos_embed|patch_embed',  # stem and embed
            blocks=[(r'^blocks\.(\d+)', None), (r'^norm', (99999,))]
        )

    @torch.jit.ignore
    def set_grad_checkpointing(self, enable: bool = True) -> None:
        self.grad_checkpointing = enable
        if hasattr(self.patch_embed, 'set_grad_checkpointing'):
            self.patch_embed.set_grad_checkpointing(enable)

    @torch.jit.ignore
    def get_classifier(self) -> nn.Module:
        return self.head

    def reset_classifier(self, num_classes: int, global_pool: Optional[str] = None):
        self.num_classes = num_classes
        if global_pool is not None:
            assert global_pool in ('', 'avg', 'avgmax', 'max', 'token', 'map')
            if global_pool == 'map' and self.attn_pool is None:
                assert False, "Cannot currently add attention pooling in reset_classifier()."
            elif global_pool != 'map' and self.attn_pool is not None:
                self.attn_pool = None  # remove attention pooling
            self.global_pool = global_pool
        self.head = nn.Linear(self.embed_dim, num_classes) if num_classes > 0 else nn.Identity()

    def set_input_size(
            self,
            img_size: Optional[Tuple[int, int]] = None,
            patch_size: Optional[Tuple[int, int]] = None,
    ):
        """Method updates the input image resolution, patch size

        Args:
            img_size: New input resolution, if None current resolution is used
            patch_size: New patch size, if None existing patch size is used
        """
        prev_grid_size = self.patch_embed.grid_size
        self.patch_embed.set_input_size(img_size=img_size, patch_size=patch_size)
        if self.pos_embed is not None:
            num_prefix_tokens = 0 if self.no_embed_class else self.num_prefix_tokens
            num_new_tokens = self.patch_embed.num_patches + num_prefix_tokens
            if num_new_tokens != self.pos_embed.shape[1]:
                self.pos_embed = nn.Parameter(resample_abs_pos_embed(
                    self.pos_embed,
                    new_size=self.patch_embed.grid_size,
                    old_size=prev_grid_size,
                    num_prefix_tokens=num_prefix_tokens,
                    verbose=True,
                ))

    def _pos_embed(self, x: torch.Tensor) -> torch.Tensor:
        if self.pos_embed is None:
            return x.view(x.shape[0], -1, x.shape[-1])

        if self.dynamic_img_size:
            B, H, W, C = x.shape
            pos_embed = resample_abs_pos_embed(
                self.pos_embed,
                (H, W),
                num_prefix_tokens=0 if self.no_embed_class else self.num_prefix_tokens,
            )
            x = x.view(B, -1, C)
        else:
            pos_embed = self.pos_embed

        to_cat = []
        if self.cls_token is not None:
            to_cat.append(self.cls_token.expand(x.shape[0], -1, -1))
        if self.reg_token is not None:
            to_cat.append(self.reg_token.expand(x.shape[0], -1, -1))

        if self.no_embed_class:
            # deit-3, updated JAX (big vision)
            # position embedding does not overlap with class token, add then concat
            x = x + pos_embed
            if to_cat:
                x = torch.cat(to_cat + [x], dim=1)
        else:
            # original timm, JAX, and deit vit impl
            # pos_embed has entry for class token, concat then add
            if to_cat:
                x = torch.cat(to_cat + [x], dim=1)
            x = x + pos_embed

        return self.pos_drop(x)

    def forward_intermediates(
            self,
            x: torch.Tensor,
            indices: Optional[Union[int, List[int]]] = None,
            return_prefix_tokens: bool = False,
            norm: bool = False,
            stop_early: bool = False,
            output_fmt: str = 'NCHW',
            intermediates_only: bool = False,
    ) -> Union[List[torch.Tensor], Tuple[torch.Tensor, List[torch.Tensor]]]:
        """ Forward features that returns intermediates.

        Args:
            x: Input image tensor
            indices: Take last n blocks if int, all if None, select matching indices if sequence
            return_prefix_tokens: Return both prefix and spatial intermediate tokens
            norm: Apply norm layer to all intermediates
            stop_early: Stop iterating over blocks when last desired intermediate hit
            output_fmt: Shape of intermediate feature outputs
            intermediates_only: Only return intermediate features
        Returns:

        """
        assert output_fmt in ('NCHW', 'NLC'), 'Output format must be one of NCHW or NLC.'
        reshape = output_fmt == 'NCHW'
        intermediates = []
        take_indices, max_index = feature_take_indices(len(self.blocks), indices)

        # forward pass
        B, _, height, width = x.shape
        x = self.patch_embed(x)
        x = self._pos_embed(x)
        x = self.patch_drop(x)
        x = self.norm_pre(x)

        if torch.jit.is_scripting() or not stop_early:  # can't slice blocks in torchscript
            blocks = self.blocks
        else:
            blocks = self.blocks[:max_index + 1]
        for i, blk in enumerate(blocks):
            x = blk(x)
            if i in take_indices:
                # normalize intermediates with final norm layer if enabled
                intermediates.append(self.norm(x) if norm else x)

        # process intermediates
        if self.num_prefix_tokens:
            # split prefix (e.g. class, distill) and spatial feature tokens
            prefix_tokens = [y[:, 0:self.num_prefix_tokens] for y in intermediates]
            intermediates = [y[:, self.num_prefix_tokens:] for y in intermediates]
        if reshape:
            # reshape to BCHW output format
            H, W = self.patch_embed.dynamic_feat_size((height, width))
            intermediates = [y.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous() for y in intermediates]
        if not torch.jit.is_scripting() and return_prefix_tokens:
            # return_prefix not support in torchscript due to poor type handling
            intermediates = list(zip(intermediates, prefix_tokens))

        if intermediates_only:
            return intermediates

        x = self.norm(x)

        return x, intermediates

    def prune_intermediate_layers(
            self,
            indices: Union[int, List[int]] = 1,
            prune_norm: bool = False,
            prune_head: bool = True,
    ):
        """ Prune layers not required for specified intermediates.
        """
        take_indices, max_index = feature_take_indices(len(self.blocks), indices)
        self.blocks = self.blocks[:max_index + 1]  # truncate blocks
        if prune_norm:
            self.norm = nn.Identity()
        if prune_head:
            self.fc_norm = nn.Identity()
            self.reset_classifier(0, '')
        return take_indices

    def get_intermediate_layers(
            self,
            x: torch.Tensor,
            n: Union[int, List[int], Tuple[int]] = 1,
            reshape: bool = False,
            return_prefix_tokens: bool = False,
            norm: bool = False,
    ) -> List[torch.Tensor]:
        """ Intermediate layer accessor inspired by DINO / DINOv2 interface.
        NOTE: This API is for backwards compat, favour using forward_intermediates() directly.
        """
        return self.forward_intermediates(
            x, n,
            return_prefix_tokens=return_prefix_tokens,
            norm=norm,
            output_fmt='NCHW' if reshape else 'NLC',
            intermediates_only=True,
        )

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.patch_embed(x)
        x = self._pos_embed(x)
        x = self.patch_drop(x)
        x = self.norm_pre(x)
        if self.grad_checkpointing and not torch.jit.is_scripting():
            x = checkpoint_seq(self.blocks, x)
        else:
            x = self.blocks(x)
        x = self.norm(x)
        return x

    def pool(self, x: torch.Tensor, pool_type: Optional[str] = None) -> torch.Tensor:
        if self.attn_pool is not None:
            x = self.attn_pool(x)
            return x
        pool_type = self.global_pool if pool_type is None else pool_type
        x = global_pool_nlc(x, pool_type=pool_type, num_prefix_tokens=self.num_prefix_tokens)
        return x

    def forward_head(self, x: torch.Tensor, pre_logits: bool = False) -> torch.Tensor:
        x = self.pool(x)
        x = self.fc_norm(x)
        x = self.head_drop(x)
        return x if pre_logits else self.head(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.forward_features(x)
        x = self.forward_head(x)
        return x

class MAE(VisionTransformer):


    def __init__(self, *args, **kwargs):
        self.mask_ratio = kwargs.pop('mask_ratio', '')
        self.linear_decoder = kwargs.pop('linear_decoder', '')
        self.decoder_depth = kwargs.pop('decoder_depth', '')
        self.decoder_embed_dim = kwargs.pop('decoder_embed_dim', '')
        self.decoder_num_heads = kwargs.pop('decoder_num_heads', '')
        self.mlp_ratio_decoder = kwargs.pop('mlp_ratio_decoder', '')
        super().__init__(*args, **kwargs)
        
        if self.twoD:
            self.patch_dim = self.in_chans*self.patch_size**2
        else:
            self.patch_dim = self.in_chans*self.patch_size**3
            
        if self.linear_decoder:
            self.decoder_pred = nn.Linear(self.embed_dim, self.patch_dim)
        else:
            self.decoder_pred = nn.Linear(self.decoder_embed_dim, self.patch_dim)

        if self.linear_decoder:
            self.mask_token = nn.Parameter(torch.zeros(1,1,self.embed_dim))
        else:
            self.mask_token = nn.Parameter(torch.zeros(1,1,self.decoder_embed_dim))

        if not self.linear_decoder:
            self.decoder_embed = nn.Linear(self.embed_dim, self.decoder_embed_dim)
            self.decoder_norm = nn.LayerNorm(self.decoder_embed_dim)
            self.decoder_pos_embed = nn.Parameter(torch.zeros(1, self.num_patches, self.decoder_embed_dim), requires_grad=False)
            dpr = [x.item() for x in torch.linspace(0, self.drop_path_rate, self.decoder_depth)]  # stochastic depth decay rule
            self.decoder_blocks = nn.Sequential(*[
                self.block_fn(
                    dim=self.decoder_embed_dim,
                    num_heads=self.decoder_num_heads,
                    mlp_ratio=self.mlp_ratio_decoder,
                    qkv_bias=self.qkv_bias,
                    qk_norm=self.qk_norm,
                    drop_path=dpr[i],
                )
                for i in range(self.decoder_depth)])
        else:
            self.decoder_pos_embed = None

        self.head = None
        self.pos_embed = nn.Parameter(torch.zeros(1, self.embed_len, self.embed_dim), requires_grad=False)
        self.init_weights('')

    def init_weights(self, mode: str = '') -> None:
        assert mode in ('jax', 'jax_nlhb', 'moco', '')
        head_bias = -math.log(self.num_classes) if 'nlhb' in mode else 0.
        if self.pos_embed is not None:
            #trunc_normal_(self.pos_embed, std=.02)
            if self.twoD:
                pos_embed = get_2d_sincos_pos_embed(
                    self.pos_embed.shape[-1],
                    int(self.img_size[0] / self.patch_size),
                    int(self.img_size[1] / self.patch_size),
                    cls_token=False,
                )
            else: #3D
                pos_embed = get_3d_sincos_pos_embed(
                    self.pos_embed.shape[-1],
                    int(self.img_size[0] / self.patch_size),
                    int(self.img_size[1] / self.patch_size),
                    int(self.img_size[2] / self.patch_size),
                    cls_token=False,
                )
            self.pos_embed.data.copy_(torch.from_numpy(pos_embed).float().unsqueeze(0))

        if self.decoder_pos_embed is not None:
            if self.twoD:
                decoder_pos_embed = get_2d_sincos_pos_embed(
                    self.decoder_pos_embed.shape[-1],
                    int(self.img_size[0] / self.patch_size),
                    int(self.img_size[1] / self.patch_size),
                    cls_token=False,
                )
            else: #3D
                decoder_pos_embed = get_3d_sincos_pos_embed(
                    self.decoder_pos_embed.shape[-1],
                    int(self.img_size[0] / self.patch_size),
                    int(self.img_size[1] / self.patch_size),
                    int(self.img_size[2] / self.patch_size),
                    cls_token=False,
                )
            self.decoder_pos_embed.data.copy_(torch.from_numpy(decoder_pos_embed).float().unsqueeze(0))

        if self.cls_token is not None:
            nn.init.normal_(self.cls_token, std=1e-6)
        if self.reg_token is not None:
            nn.init.normal_(self.reg_token, std=1e-6)
        named_apply(get_init_weights_vit(mode, head_bias), self)
    
    def random_masking(self, sequence, noise=None):
        batch_size, seq_length, dim = sequence.shape
        len_keep = int(seq_length * (1-self.mask_ratio))

        if noise is None:
            noise = torch.rand(batch_size, seq_length, device=sequence.device)
        ids_shuffle = torch.argsort(noise, dim=1).to(sequence.device)
        ids_restore = torch.argsort(ids_shuffle,dim=1).to(sequence.device)
        ids_keep = ids_shuffle[:,:len_keep]
        sequence_unmasked = torch.gather(sequence, dim=1, index=ids_keep.unsqueeze(-1).repeat(1, 1, dim))

        mask = torch.ones([batch_size, seq_length], device=sequence.device)
        mask[:, :len_keep] = 0
        mask = torch.gather(mask, dim=1, index = ids_restore)

        return sequence_unmasked, mask, ids_restore

    def mask_head(self, x: torch.Tensor, ids_restore):
        if not self.linear_decoder:
            x = self.decoder_embed(x)

        mask_tokens = self.mask_token.repeat(x.shape[0], ids_restore.shape[1] - x.shape[1], 1)
        x_ = torch.cat([x,mask_tokens], dim=1)
        x_ = torch.gather(x_, dim=1, index=ids_restore.unsqueeze(-1).repeat(1,1,x.shape[2]))
        if self.linear_decoder:
            x = self.decoder_pred(x_)
        else:
            x = x_ + self.decoder_pos_embed
            x = self.decoder_blocks(x)
            x = self.decoder_norm(x)
            x = self.decoder_pred(x)
    
        return x

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.patch_embed(x)
        x = self._pos_embed(x)
        x, mask, ids_restore = self.random_masking(x)
        x = self.patch_drop(x)
        x = self.norm_pre(x)
        if self.grad_checkpointing and not torch.jit.is_scripting():
            x = checkpoint_seq(self.blocks, x)
        else:
            x = self.blocks(x)
        x = self.norm(x)
        return x, mask, ids_restore

    def forward_head(self, x: torch.Tensor, ids_restore):
        x = self.pool(x)
        x = self.fc_norm(x)
        x = self.head_drop(x)
        return self.mask_head(x, ids_restore)


    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x, mask, ids_restore = self.forward_features(x)
        x = self.forward_head(x, ids_restore)
        return x, mask

class UNETR(VisionTransformer):

    def __init__(self, *args, **kwargs):
        """
        Args:
            img_size: Input image size.
            patch_size: Patch size.
            in_chans: Number of image input channels.
            num_classes: Number of classes for classification head.
            global_pool: Type of global pooling for final sequence (default: 'token').
            embed_dim: Transformer embedding dimension.
            depth: Depth of transformer.
            num_heads: Number of attention heads.
            mlp_ratio: Ratio of mlp hidden dim to embedding dim.
            qkv_bias: Enable bias for qkv projections if True.
            init_values: Layer-scale init values (layer-scale enabled if not None).
            class_token: Use class token.
            no_embed_class: Don't include position embeddings for class (or reg) tokens.
            reg_tokens: Number of register tokens.
            fc_norm: Pre head norm after pool (instead of before), if None, enabled when global_pool == 'avg'.
            drop_rate: Head dropout rate.
            pos_drop_rate: Position embedding dropout rate.
            attn_drop_rate: Attention dropout rate.
            drop_path_rate: Stochastic depth rate.
            weight_init: Weight initialization scheme.
            fix_init: Apply weight initialization fix (scaling w/ layer index).
            embed_layer: Patch embedding layer.
            norm_layer: Normalization layer.
            act_layer: MLP activation layer.
            block_fn: Transformer block layer.
            twoD: Variable for indicating two or three dimensionsal input, if False, three dimensional input.
            linear_decoder: Variable for indicating whether to use linear decoder or convolutional decoder.
            feature_size: Variable for feature size, which determines the dimensions for which to project convolutional layers to.
            skip_connection: Whether or not to use skip connections from encoder blocks in convolutional decoder
            default_vars: List of different potential modalities to be used as input.
            single_channel: Variable for indicating that multiple modalities will be used, but the model will be fed with modalities separated into batches only containing a single modality
            use_varemb: Whether to use variable embedding tokens as an additional learnable parameter
        """
        self.linear_decoder = kwargs.pop('linear_decoder', '')
        self.feature_size = kwargs.pop('feature_size', '')
        self.skip_connection = kwargs.pop('skip_connection', '')
        #self.default_vars = kwargs.pop('default_vars', '')
        self.single_channel = kwargs.pop('single_channel', '')
        self.use_varemb = kwargs.pop('use_varemb', '')
        self.aggregated_variables = 1
        super().__init__(*args, **kwargs)

        if self.twoD:
            self.patch_dim = self.in_chans*self.patch_size**2
        else:
            self.patch_dim = self.in_chans*self.patch_size**3
            
        if self.twoD:
            self.feat_size = (
                int(self.img_size[0] / self.patch_size),
                int(self.img_size[1] / self.patch_size),
            )
        else:
            self.feat_size = (
                int(self.img_size[0] / self.patch_size),
                int(self.img_size[1] / self.patch_size),
                int(self.img_size[2] / self.patch_size),
            )

        if not self.linear_decoder:
            if self.twoD:
                spatial_dims = 2
            else:
                spatial_dims = 3

            if self.skip_connection:
                increment_size = self.depth//4
                self.skip_indices = []
                for i in range(3):
                    self.skip_indices.append((i+1)*increment_size)
                #self.skip_indices = [3,6,9]
                #self.skip_indices = [6,12,18]
                #self.skip_indices = [8,16,24]

                self.encoder1 = UnetrBasicBlock(
                    spatial_dims=spatial_dims,
                    in_channels=self.in_chans,
                    out_channels=self.feature_size,
                    kernel_size=3,
                    stride=1,
                    norm_name="instance",
                    res_block=True,
                )
                if self.patch_size == 8:
                    self.encoder2 = UnetrPrUpBlock(
                        spatial_dims=spatial_dims,
                        in_channels=self.embed_dim, #Hidden_size
                        out_channels=self.feature_size * 2,
                        num_layer=2,
                        kernel_size=3,
                        stride=1,
                        upsample_kernel_size=1,
                        norm_name="instance",
                        conv_block=True,
                        res_block=True,
                    )
                else:
                    self.encoder2 = UnetrPrUpBlock(
                        spatial_dims=spatial_dims,
                        in_channels=self.embed_dim, #Hidden_size
                        out_channels=self.feature_size * 2,
                        num_layer=2,
                        kernel_size=3,
                        stride=1,
                        upsample_kernel_size=2,
                        norm_name="instance",
                        conv_block=True,
                        res_block=True,
                    )
                self.encoder3 = UnetrPrUpBlock(
                    spatial_dims=spatial_dims,
                    in_channels=self.embed_dim, #Hidden_size
                    out_channels=self.feature_size * 4,
                    num_layer=1,
                    kernel_size=3,
                    stride=1,
                    upsample_kernel_size=2,
                    norm_name="instance",
                    conv_block=True,
                    res_block=True,
                )
                self.encoder4 = UnetrPrUpBlock(
                    spatial_dims=spatial_dims,
                    in_channels=self.embed_dim, #Hidden_size
                    out_channels=self.feature_size * 8,
                    num_layer=0,
                    kernel_size=3,
                    stride=1,
                    upsample_kernel_size=2,
                    norm_name="instance",
                    conv_block=True,
                    res_block=True,
                )
                self.decoder5 = UnetrUpBlock(
                    spatial_dims=spatial_dims,
                    in_channels=self.embed_dim, #Hidden_size
                    out_channels= self.feature_size * 8, #feature_size=4
                    kernel_size=3, #Conv Kernel Size
                    upsample_kernel_size=2, #Conv Kernel Stride
                    norm_name="instance",
                    res_block=True,
                )
                self.decoder4 = UnetrUpBlock(
                    spatial_dims=spatial_dims,
                    in_channels= self.feature_size * 8, #Out_channels from decoder5
                    out_channels= self.feature_size * 4, #feature_size=4
                    kernel_size=3, #Conv Kernel Size
                    upsample_kernel_size=2, #Conv Kernel Stride
                    norm_name="instance",
                    res_block=True,
                )
                if self.patch_size == 4:
                    self.decoder3 = UnetrUpBlock(
                        spatial_dims=spatial_dims,
                        in_channels= self.feature_size * 4, #Out_channels from decoder4
                        out_channels= self.feature_size * 2, #feature_size=4
                        kernel_size=3, #Conv Kernel Size
                        upsample_kernel_size=1, #Conv Kernel Stride
                        norm_name="instance",
                        res_block=True,
                    )
                else:
                    self.decoder3 = UnetrUpBlock(
                        spatial_dims=spatial_dims,
                        in_channels= self.feature_size * 4, #Out_channels from decoder4
                        out_channels= self.feature_size * 2, #feature_size=4
                        kernel_size=3, #Conv Kernel Size
                        upsample_kernel_size=2, #Conv Kernel Stride
                        norm_name="instance",
                        res_block=True,
                    )
                if self.patch_size == 8 or self.patch_size == 4:
                    self.decoder2 = UnetrUpBlock(
                        spatial_dims=spatial_dims,
                        in_channels= self.feature_size * 2, #Out_channels from decoder3
                        out_channels= self.feature_size, #feature_size=4
                        kernel_size=3, #Conv Kernel Size
                        upsample_kernel_size=1, #Conv Kernel Stride
                        norm_name="instance",
                        res_block=True,
                    )
                else: #self.patch_size == 16
                    self.decoder2 = UnetrUpBlock(
                        spatial_dims=spatial_dims,
                        in_channels= self.feature_size * 2, #Out_channels from decoder3
                        out_channels= self.feature_size, #feature_size=4
                        kernel_size=3, #Conv Kernel Size
                        upsample_kernel_size=2, #Conv Kernel Stride
                        norm_name="instance",
                        res_block=True,
                    )
            else:
                self.decoder5 = MyUnetBlock(
                    spatial_dims=spatial_dims,
                    in_channels=self.embed_dim, #Hidden_size
                    out_channels= self.feature_size * 8, #feature_size=4
                    upsample_kernel_size=2, #Conv Kernel Stride
                    res_block=True,
                )
                if self.patch_size==2:
                    self.decoder4 = MyUnetBlock(
                        spatial_dims=spatial_dims,
                        in_channels= self.feature_size * 8, #Out_channels from decoder5
                        out_channels= self.feature_size * 4, #feature_size=4
                        upsample_kernel_size=1, #Conv Kernel Stride
                        res_block=True,
                    )
                else:
                    self.decoder4 = MyUnetBlock(
                        spatial_dims=spatial_dims,
                        in_channels= self.feature_size * 8, #Out_channels from decoder5
                        out_channels= self.feature_size * 4, #feature_size=4
                        upsample_kernel_size=2, #Conv Kernel Stride
                        res_block=True,
                    ) 
                if self.patch_size == 4 or self.patch_size==2:
                    self.decoder3 = MyUnetBlock(
                        spatial_dims=spatial_dims,
                        in_channels= self.feature_size * 4, #Out_channels from decoder4
                        out_channels= self.feature_size * 2, #feature_size=4
                        upsample_kernel_size=1, #Conv Kernel Stride
                        res_block=True,
                    )
                else:
                    self.decoder3 = MyUnetBlock(
                        spatial_dims=spatial_dims,
                        in_channels= self.feature_size * 4, #Out_channels from decoder4
                        out_channels= self.feature_size * 2, #feature_size=4
                        upsample_kernel_size=2, #Conv Kernel Stride
                        res_block=True,
                    )
                if self.patch_size == 8 or self.patch_size == 4 or self.patch_size == 2:
                    self.decoder2 = MyUnetBlock(
                        spatial_dims=spatial_dims,
                        in_channels= self.feature_size * 2, #Out_channels from decoder3
                        out_channels= self.feature_size, #feature_size=4
                        upsample_kernel_size=1, #Conv Kernel Stride
                        res_block=True,
                    )
                else: #self.patch_size == 16
                    self.decoder2 = MyUnetBlock(
                        spatial_dims=spatial_dims,
                        in_channels= self.feature_size * 2, #Out_channels from decoder3
                        out_channels= self.feature_size, #feature_size=4
                        upsample_kernel_size=2, #Conv Kernel Stride
                        #norm_name="instance",
                        res_block=True,
                    )
            self.out = UnetOutBlock(spatial_dims=spatial_dims, in_channels=self.feature_size, out_channels=self.num_classes)

        else: #Use Linear Decoder
            self.mlp_head = nn.Linear(self.embed_dim, self.num_classes) 
            self.upsample = nn.Upsample(scale_factor=self.patch_size,mode='trilinear',align_corners=True)

        self.head = None
        self.token_embeds = nn.ModuleList(
            [PatchEmbed(img_size=self.img_size, patch_size=self.patch_size, in_chans=1, embed_dim=self.embed_dim, twoD=self.twoD)]
        )

        #Uncomment if desired to remove learnable weights on pos_embed
        #self.pos_embed = nn.Parameter(torch.zeros(1, self.embed_len, self.embed_dim), requires_grad=False)
        '''
        if self.use_varemb:
            self.var_embed, self.var_map = self.create_var_embedding(self.embed_dim)
        else:
            self.var_map = self.create_var_embedding(self.embed_dim)

        if self.single_channel or len(self.default_vars) == 1:
            self.var_query = None
            self.var_agg = None
        else:
            self.var_query = nn.Parameter(torch.zeros(1, self.aggregated_variables, self.embed_dim), requires_grad=True)
            #TODO: Different parameter for specifying num_heads in var_agg rather than encoder num_heads
            self.var_agg = nn.MultiheadAttention(self.embed_dim, self.num_heads, batch_first=True)
        '''
        self.init_weights('')

    def init_weights(self, mode: str = '') -> None:
        assert mode in ('jax', 'jax_nlhb', 'moco', '')
        head_bias = -math.log(self.num_classes) if 'nlhb' in mode else 0.
        if self.pos_embed is not None:
            #trunc_normal_(self.pos_embed, std=.02)
            if self.twoD:
                pos_embed = get_2d_sincos_pos_embed(
                    self.pos_embed.shape[-1],
                    int(self.img_size[0] / self.patch_size),
                    int(self.img_size[1] / self.patch_size),
                    cls_token=False,
                )
            else: #3D
                pos_embed = get_3d_sincos_pos_embed(
                    self.pos_embed.shape[-1],
                    int(self.img_size[0] / self.patch_size),
                    int(self.img_size[1] / self.patch_size),
                    int(self.img_size[2] / self.patch_size),
                    cls_token=False,
                )
            self.pos_embed.data.copy_(torch.from_numpy(pos_embed).float().unsqueeze(0))

        if self.cls_token is not None:
            nn.init.normal_(self.cls_token, std=1e-6)
        if self.reg_token is not None:
            nn.init.normal_(self.reg_token, std=1e-6)

        for i in range(len(self.token_embeds)):
            w = self.token_embeds[i].proj.weight.data
            trunc_normal_(w.view([w.shape[0], -1]), std=0.02)
        '''
        if self.use_varemb:
            var_embed = get_1d_sincos_pos_embed_from_grid(self.var_embed.shape[-1], np.arange(len(self.default_vars)))
            self.var_embed.data.copy_(torch.from_numpy(var_embed).float().unsqueeze(0))
        '''
        named_apply(get_init_weights_vit(mode, head_bias), self)

    @torch.jit.ignore
    def create_var_embedding(self, dim):
        var_map = {}
        idx = 0
        for var in self.default_vars:
            var_map[var] = idx
            idx += 1

        if self.use_varemb:
            var_embed = nn.Parameter(torch.zeros(1, len(self.default_vars), dim), requires_grad=True)
            return var_embed, var_map
        else:
            return var_map

    @lru_cache(maxsize=None)
    def get_var_ids(self, vars, device):
        ids = np.array([self.var_map[var] for var in vars])
        return torch.from_numpy(ids).to(device)

    @torch.jit.ignore
    def get_var_emb(self, var_emb, vars):
        ids = self.get_var_ids(vars, var_emb.device)
        return var_emb[:, ids, :]

    @torch.jit.ignore   
    def aggregate_variables(self, x: torch.Tensor):
        """
        x: B, V, L, D
        """
        b, _, l, _ = x.shape
        print('inside aggregated variable:', x.shape)
        x = torch.einsum("bvld->blvd", x)
        print('aggregated variable (after einsum):', x.shape)
        x = x.flatten(0, 1)  # BxL, V, D
        print('aggregated variable (after flatten):', x.shape)
        var_query = self.var_query.repeat_interleave(x.shape[0], dim=0)
        x , _ = self.var_agg(var_query, x, x)  # BxL, V~ , D, where V~ is the aggregated variables
        x = x.squeeze()
        x = x.unflatten(dim=0, sizes=(b, l))  # B, L, V~, D

        if self.aggregated_variables >1:
            x = rearrange(x,'b l v d -> b v l d')

        return x

    def proj_feat(self, x, hidden_size, feat_size):
        if self.twoD:
            x = x.view(x.size(0), feat_size[0], feat_size[1], hidden_size)
            x = x.permute(0,3,1,2)
        else:
            x = x.view(x.size(0), feat_size[0], feat_size[1], feat_size[2], hidden_size)
            x = x.permute(0,4,1,2,3)
        return x

    def unetr_head(self, x: torch.Tensor, intermediates, enc1):

        if not self.skip_connection:
            if self.linear_decoder:
                x = self.mlp_head(x)
                if self.twoD:
                    x = rearrange(x, 'b (p1 p2) c -> b c p1 p2', p1=self.grid_size[0], p2=self.grid_size[1])
                else:
                    x = rearrange(x, 'b (p1 p2 p3) c -> b c p1 p2 p3', p1=self.grid_size[0], p2=self.grid_size[1], p3=self.grid_size[2])
                x = self.upsample(x)

            else:
                x = self.proj_feat(x, self.embed_dim, self.feat_size)
                dec3 = self.decoder5(x)
                dec2 = self.decoder4(dec3)
                dec1 = self.decoder3(dec2)
                out = self.decoder2(dec1) #this one is giving torch.Size([1, 16, 256, 256, 256])
                x = self.out(out)
                
        else:
            int_len = len(intermediates)
            dec4 = self.proj_feat(x, self.embed_dim, self.feat_size)
            enc4 = self.encoder4(self.proj_feat(intermediates[int_len-1], self.embed_dim, self.feat_size))
            dec3 = self.decoder5(dec4, enc4)
            enc3 = self.encoder3(self.proj_feat(intermediates[int_len-2], self.embed_dim, self.feat_size))
            dec2 = self.decoder4(dec3, enc3)
            enc2 = self.encoder2(self.proj_feat(intermediates[int_len-3], self.embed_dim, self.feat_size))
            dec1 = self.decoder3(dec2, enc2)
            out = self.decoder2(dec1, enc1)
            x = self.out(out)
        return x

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        '''
        embeds = []
        if isinstance(variables, list):
            variables = tuple(variables)
        var_ids = self.get_var_ids(variables, x.device)
        for i in range(len(var_ids)):
            id = var_ids[i]
            if self.single_channel:
                x = self.token_embeds[id](x) # B, L, D 
                break #Should only be one channel
            else:
                embeds.append(self.token_embeds[id](x[:,i : i+1]))
                
        if self.use_varemb:
            var_embed = self.get_var_emb(self.var_embed, variables) # 1, V, D
            if not self.single_channel: #V > 1
                x = torch.stack(embeds, dim=1)  # B, L, D -> B, V, L, D
                x = x + var_embed.unsqueeze(2)  # 1, V, D -> 1, V, 1, D
                #this line is causing error shows datattype None
                #x = self.aggregate_variables(x)  # B, V~ , L, D, where V~ is the aggregated variables
            else: # V=1
                #x -> B, L, D
                var_embed = var_embed.unsqueeze(2) # 1, V=1, D -> 1, V=1, L=1, D
                x = x + var_embed.squeeze(1)  # 1, V=1, L=1, D -> 1, L=1, D
        else:
        
            if not self.single_channel: #V > 1
                x = torch.stack(embeds, dim=1)  # B, L, D -> B, V, L, D
                #not using variables now
                #x = self.aggregate_variables(x)  # B, V~ , L, D, where V~ is the aggregated variables
        '''
        #print("in fwd feature unetr before pos_embed:",x.size())
        x = self.patch_embed(x)
        #print("in fwd feature unetr after patch_embed:",x.size())
        x = self._pos_embed(x) # Same thing as x = x + pos_embed
        x = self.patch_drop(x)
        x = self.norm_pre(x)
        if self.grad_checkpointing and not torch.jit.is_scripting():
            x = checkpoint_seq(self.blocks, x)
        else:
            x = self.blocks(x)
        x = self.norm(x)
        return x

    def forward_intermediates(
            self,
            x: torch.Tensor,
            indices: Optional[Union[int, List[int]]] = None,
            return_prefix_tokens: bool = False,
            norm: bool = False,
            stop_early: bool = False,
            intermediates_only: bool = False,
    ) -> Union[List[torch.Tensor], Tuple[torch.Tensor, List[torch.Tensor]]]:
        """ Forward features that returns intermediates.

        Args:
            x: Input image tensor
            indices: Take last n blocks if int, all if None, select matching indices if sequence
            return_prefix_tokens: Return both prefix and spatial intermediate tokens
            norm: Apply norm layer to all intermediates
            stop_early: Stop iterating over blocks when last desired intermediate hit
            intermediates_only: Only return intermediate features
        Returns:

        """
        intermediates = []
        take_indices, max_index = feature_take_indices(len(self.blocks), indices)
        '''
        # forward pass
        embeds = []
        if isinstance(variables, list):
            variables = tuple(variables)
        var_ids = self.get_var_ids(variables, x.device)
        for i in range(len(var_ids)):
            id = var_ids[i]
            if self.single_channel:
                x = self.token_embeds[id](x) # B, L, D 
                break #Should only be one channel
            else:
                embeds.append(self.token_embeds[id](x[:,i : i+1]))

        if self.use_varemb:
            var_embed = self.get_var_emb(self.var_embed, variables) # 1, V, D
            if not self.single_channel: #V > 1
                x = x + var_embed.unsqueeze(2)  # 1, V, D -> 1, V, 1, D
                x = torch.stack(embeds, dim=1)  # B, L, D -> B, V, L, D
                x = self.aggregate_variables(x)  # B, V~ , L, D, where V~ is the aggregated variables
            else: # V=1
                #x -> B, L, D
                var_embed = var_embed.unsqueeze(2) # 1, V=1, D -> 1, V=1, L=1, D
                x = x + var_embed.squeeze(1)  # 1, V=1, L=1, D -> 1, L=1, D
        else:
            if not self.single_channel: #V > 1
                x = torch.stack(embeds, dim=1)  # B, L, D -> B, V, L, D
                #x = self.aggregate_variables(x)  # B, V~ , L, D, where V~ is the aggregated variables
        '''
        x = self._pos_embed(x)
        x = self.patch_drop(x)
        x = self.norm_pre(x)

        if torch.jit.is_scripting() or not stop_early:  # can't slice blocks in torchscript
            blocks = self.blocks
        else:
            blocks = self.blocks[:max_index + 1]
        for i, blk in enumerate(blocks):
            x = blk(x)
            if i in take_indices:
                # normalize intermediates with final norm layer if enabled
                intermediates.append(self.norm(x) if norm else x)

        # process intermediates
        if self.num_prefix_tokens:
            # split prefix (e.g. class, distill) and spatial feature tokens
            prefix_tokens = [y[:, 0:self.num_prefix_tokens] for y in intermediates]
            intermediates = [y[:, self.num_prefix_tokens:] for y in intermediates]

        if not torch.jit.is_scripting() and return_prefix_tokens:
            # return_prefix not support in torchscript due to poor type handling
            intermediates = list(zip(intermediates, prefix_tokens))

        if intermediates_only:
            return intermediates

        x = self.norm(x)

        return x, intermediates

    def forward_head(self, x: torch.Tensor, intermediates, enc1):
        #x size: torch.Size([1, 4096, 768]) #same as after patch_embed+pos_embed
        #x size does not change with pool and fc_norm
        x = self.pool(x)
        x = self.fc_norm(x)
        return self.unetr_head(x, intermediates, enc1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.skip_connection:
            enc1 = self.encoder1(x)
            x, intermediates = self.forward_intermediates(x, indices=self.skip_indices)
            x = self.forward_head(x, intermediates, enc1)
        else:
            enc1 = None
            x = self.forward_features(x)
            intermediates = None
            x = self.forward_head(x, intermediates, enc1)

        return x
