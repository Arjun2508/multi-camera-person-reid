import torch
import torch.nn as nn
import timm

class ShViT(nn.Module):
    def __init__(self, num_classes, model_name='vit_base_patch16_224', pretrained=True):
        super().__init__()
        self.vit = timm.create_model(model_name, pretrained=pretrained, num_classes=0)
        self.classifier = nn.Linear(self.vit.embed_dim, num_classes)
        
    def forward(self, x):
        x = self.vit.patch_embed(x)
        x = self.vit._pos_embed(x)
        x = self.vit.norm_pre(x)
        
        for i, blk in enumerate(self.vit.blocks):
            if i == len(self.vit.blocks) - 1 and self.training:
                cls_token = x[:, 0:1, :]
                patch_tokens = x[:, 1:, :]
                
                idx = torch.randperm(patch_tokens.size(1), device=x.device)
                shuffled_patches = patch_tokens[:, idx, :]
                
                x = torch.cat((cls_token, shuffled_patches), dim=1)
                
            x = blk(x)
            
        x = self.vit.norm(x)
        global_feat = x[:, 0]
        
        if self.training:
            logits = self.classifier(global_feat)
            return logits, global_feat 
        return global_feat 

def build_sh_vit(num_classes, loss='softmax', pretrained=True, **kwargs):
    return ShViT(num_classes=num_classes, pretrained=pretrained)
