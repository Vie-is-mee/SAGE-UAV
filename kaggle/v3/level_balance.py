"""QueryDet Eq. 5, VisDrone endpoints, adapted to the three GFL losses."""
from mmdet.models.dense_heads.gfl_head import GFLHead
from mmdet.registry import MODELS

@MODELS.register_module()
class LevelBalancedGFLHead(GFLHead):
    def loss_by_feat(self,*args,**kwargs):
        losses=super().loss_by_feat(*args,**kwargs)
        assert set(losses)=={'loss_cls','loss_bbox','loss_dfl'}
        beta=(1.,1.32,1.64,1.96,2.28,2.60)
        return {key:[x*b for x,b in zip(values,beta,strict=True)]
                for key,values in losses.items()}
