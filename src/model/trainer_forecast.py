import datetime
from pathlib import Path
import time
import pickle
import pytorch_lightning as pl
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchmetrics import MetricCollection
from torchmetrics.classification import MulticlassAccuracy, MulticlassF1Score
from torch.optim.lr_scheduler import CosineAnnealingLR
from src.metrics import MR, minADE, minFDE, brier_minFDE
from src.utils.optim import WarmupCosLR
from src.utils.submission_av2 import SubmissionAv2
from src.utils.LaplaceNLLLoss import LaplaceNLLLoss
from .model_forecast import ModelForecast, StreamModelForecast


class Trainer(pl.LightningModule):
    def __init__(
        self,
        model: dict,
        pretrained_weights: str = None,
        lr: float = 1e-3,
        warmup_epochs: int = 10,
        epochs: int = 60,
        weight_decay: float = 1e-4,
        intention_weight: float = 0.5,
        intention_class_weights: list = None,
        freeze_backbone: bool = False,
        train_scope: str = 'all',
        semantic_weight: float = 1.0,
        anchor_weight: float = 0.0,
        slot_wta: bool = False,
        slot_lr_mult: float = 1.0,
    ) -> None:
        super(Trainer, self).__init__()
        assert train_scope in ('all', 'heads', 'decoder', 'modes')
        if freeze_backbone:
            train_scope = 'heads'
        self.train_scope = train_scope
        self.semantic_weight = semantic_weight
        # v2 of the semantic slots:
        # anchor_weight: every named query (not only the true maneuver's) is pulled to
        #   end at its map anchor, so the lane-change query always proposes a lane change
        # slot_wta: best-of-6 picks only among FREE queries and the true maneuver's query,
        #   so straight driving cannot take over a named query
        # slot_lr_mult: larger learning rate for the new slot embeddings only
        self.anchor_weight = anchor_weight
        self.slot_wta = slot_wta
        self.slot_lr_mult = slot_lr_mult
        self.intention_weight = intention_weight
        self.freeze_backbone = freeze_backbone
        self.warmup_epochs = warmup_epochs
        self.epochs = epochs
        self.lr = lr
        self.weight_decay = weight_decay
        self.save_hyperparameters()
        self.submission_handler = SubmissionAv2()

        model_type = model.pop('type')

        self.net = self.get_model(model_type)(**model)

        if pretrained_weights is not None:
            self.net.load_from_checkpoint(pretrained_weights)
            print('Pretrained weights have been loaded.')

        if train_scope != 'all':
            # 'heads': only the intention heads, DeMo's trajectories stay exactly as released
            # 'decoder': DeMo's encoders stay frozen; the decoder (with the semantic
            #            slots) and the intention heads are trained
            # 'modes': only the mode-query branch (+ semantic slots); the state queries
            #          and the hybrid refinement stay as released (least forgetting)
            keep = {
                'heads': ('intention_head',),
                'decoder': ('intention_head', 'time_decoder.'),
                'modes': ('intention_head', 'time_decoder.sem_embed', 'time_decoder.anchor_embed',
                          'time_decoder.multi_modal_query_embedding', 'time_decoder.cross_block_mode',
                          'time_decoder.self_block_mode', 'time_decoder.predictor.'),
            }[train_scope]
            for n, p in self.net.named_parameters():
                p.requires_grad = any(k in n for k in keep)
            n_train = sum(p.numel() for p in self.net.parameters() if p.requires_grad)
            print(f'train_scope={train_scope}: training {n_train} parameters only.')

        metrics = MetricCollection(
            {
                "minADE1": minADE(k=1),
                "minADE6": minADE(k=6),
                "minFDE1": minFDE(k=1),
                "minFDE6": minFDE(k=6),
                "MR": MR(),
                "b-minFDE6": brier_minFDE(k=6),
            }
        )
        self.laplace_loss = LaplaceNLLLoss()
        self.val_metrics = metrics.clone(prefix="val_")
        self.val_metrics_new = metrics.clone(prefix="val_new_")

        num_intentions = model.get('num_intentions', 0)
        if num_intentions > 0:
            # class weights counter the imbalance (most agents go straight)
            w = torch.tensor(intention_class_weights, dtype=torch.float) \
                if intention_class_weights is not None else torch.ones(num_intentions)
            self.register_buffer('intention_class_weights', w)
            self.val_intent_acc = MulticlassAccuracy(num_classes=num_intentions, average='micro')
            self.val_intent_f1 = MulticlassF1Score(num_classes=num_intentions, average='macro')
    
    def get_model(self, model_type):
        model_dict = {
            'ModelForecast': ModelForecast,  # only 'DeMo'
            'StreamModelForecast': StreamModelForecast,  # integrate 'DeMo' with 'RealMotion'
        }
        assert model_type in model_dict
        return model_dict[model_type]

    def forward(self, data):
        return self.net(data)

    def predict(self, data):
        memory_dict = None
        predictions = []
        probs = []
        for i in range(len(data)):
            cur_data = data[i]
            cur_data['memory_dict'] = memory_dict
            out = self(cur_data)
            memory_dict = out['memory_dict']
            prediction, prob = self.submission_handler.format_data(
                cur_data, out["y_hat"], out["pi"], inference=True)
            predictions.append(prediction)
            probs.append(prob)

        return predictions, probs

    def cal_loss(self, out, data, tag=''):
        y_hat, pi, y_hat_others = out["y_hat"], out["pi"], out["y_hat_others"]
        scal, scal_new = out["scal"], out["scal_new"]
        new_y_hat = out.get("new_y_hat", None)
        new_pi = out.get("new_pi", None)
        dense_predict = out.get("dense_predict", None)

        # gt
        y, y_others = data["target"][:, 0], data["target"][:, 1:]

        # loss for output of state query
        if dense_predict is not None:
            dense_reg_loss = F.smooth_l1_loss(dense_predict, y)
        else:
            dense_reg_loss = 0

        # which queries may win best-of-6 (all, unless slot_wta)
        wta_mask = None
        use_slots = "slot_sem" in data and getattr(self.net, "semantic_slots", False)
        if use_slots and self.slot_wta:
            free_id = self.net.time_decoder.free_id
            tgt = data["slot_target"]
            k = torch.arange(y_hat.shape[1], device=y_hat.device)
            wta_mask = (data["slot_sem"] == free_id) | (k.unsqueeze(0) == tgt.unsqueeze(1))
            wta_mask[~wta_mask.any(-1)] = True   # nothing allowed -> plain best-of-6

        def pick(l2):
            if wta_mask is not None:
                l2 = l2.masked_fill(~wta_mask, float('inf'))
            return torch.argmin(l2, dim=-1)

        # loss for output of mode query
        l2_norm = torch.norm(y_hat[..., :2] - y.unsqueeze(1), dim=-1).sum(dim=-1)
        best_mode = pick(l2_norm)
        y_hat_best = y_hat[torch.arange(y_hat.shape[0]), best_mode]
        agent_reg_loss = F.smooth_l1_loss(y_hat_best[..., :2], y)
        agent_cls_loss = F.cross_entropy(pi, best_mode.detach(), label_smoothing=0.2)
        
        # loss for final output
        if new_y_hat is not None:
            l2_norm_new = torch.norm(new_y_hat[..., :2] - y.unsqueeze(1), dim=-1).sum(dim=-1)
            best_mode_new = pick(l2_norm_new)
            new_y_hat_best = new_y_hat[torch.arange(new_y_hat.shape[0]), best_mode_new]
            new_agent_reg_loss = F.smooth_l1_loss(new_y_hat_best[..., :2], y)
        else:
            new_agent_reg_loss = 0
        if new_pi is not None:
            new_pi_reg_loss = F.cross_entropy(new_pi, best_mode_new.detach(), label_smoothing=0.2)
        else:
            new_pi_reg_loss = 0

        # loss for other agents
        others_reg_mask = data["target_mask"][:, 1:]
        others_reg_loss = F.smooth_l1_loss(
            y_hat_others[others_reg_mask], y_others[others_reg_mask]
        )

        # Laplace loss, which is not necessary
        predictions = {}
        predictions['traj'] = y_hat
        predictions['scale'] = scal
        predictions['probs'] = pi
        laplace_loss = self.laplace_loss.compute(predictions, y)

        predictions['traj'] = new_y_hat
        predictions['scale'] = scal_new
        predictions['probs'] = new_pi
        laplace_loss_new = self.laplace_loss.compute(predictions, y)

        # total loss
        loss = agent_reg_loss + agent_cls_loss + others_reg_loss + \
                new_agent_reg_loss + dense_reg_loss + new_pi_reg_loss
        loss = loss + laplace_loss + laplace_loss_new

        # semantic slots: the query that stands for the true maneuver must fit
        # the true path (this is what teaches a query what "lane change" means)
        sem_loss = None
        if "slot_target" in data and getattr(self.net, "semantic_slots", False):
            tgt = data["slot_target"]
            sel = tgt >= 0
            if sel.any():
                idx = torch.arange(tgt.shape[0], device=tgt.device)[sel]
                sem_loss = F.smooth_l1_loss(y_hat[idx, tgt[sel]], y[sel])
                if new_y_hat is not None:
                    sem_loss = sem_loss + F.smooth_l1_loss(new_y_hat[idx, tgt[sel]], y[sel])
                loss = loss + self.semantic_weight * sem_loss

        # semantic slots v2: every named query (except the true maneuver's, which fits
        # the true path above) ends at its own map anchor
        anchor_loss = None
        if use_slots and self.anchor_weight > 0:
            free_id = self.net.time_decoder.free_id
            tgt = data["slot_target"]
            k = torch.arange(y_hat.shape[1], device=y_hat.device)
            # only the rare maneuvers (turns, lane changes): STRAIGHT is learned anyway, and
            # STOP's anchor is the start point (pulling it there dragged every path back)
            sem = data["slot_sem"]
            rare = (sem >= 1) & (sem <= 4)          # LEFT_TURN, RIGHT_TURN, LANE_CHANGE_L/R
            named = rare & (k.unsqueeze(0) != tgt.unsqueeze(1))
            if named.any():
                # in units of anchor_scale (50 m): the gradient is 1/50 of a metre-scale loss, so
                # anchor_weight ~20-50 matches the size of the regression loss
                s = self.net.time_decoder.anchor_scale
                anc = data["slot_anchor"][named] / s
                anchor_loss = F.smooth_l1_loss(y_hat[..., -1, :2][named] / s, anc, beta=0.02)
                if new_y_hat is not None:
                    anchor_loss = anchor_loss + F.smooth_l1_loss(new_y_hat[..., -1, :2][named] / s, anc, beta=0.02)
                loss = loss + self.anchor_weight * anchor_loss

        # intention loss: the agent's intention, and the intention of the
        # mode closest to the ground truth (that mode should carry the name)
        intent_loss = None
        if "intent_logits" in out and "intention" in data:
            label = data["intention"]
            if (label >= 0).any():
                w = self.intention_class_weights
                intent_loss = F.cross_entropy(out["intent_logits"], label, weight=w, ignore_index=-100)
                mode_logits = out["mode_intent_logits"][torch.arange(label.shape[0]), best_mode]
                intent_loss = intent_loss + F.cross_entropy(mode_logits, label, weight=w, ignore_index=-100)
                loss = loss + self.intention_weight * intent_loss

        disp_dict = {
            f"{tag}loss": loss.item(),
            f"{tag}reg_loss": agent_reg_loss.item(),
            f"{tag}cls_loss": agent_cls_loss.item(),
            f"{tag}others_reg_loss": others_reg_loss.item(),
            f"{tag}laplace_loss": laplace_loss.item(),
            f"{tag}laplace_loss_new": laplace_loss_new.item(),
        }
        if new_y_hat is not None:
            disp_dict[f"{tag}reg_loss_refine"] = new_agent_reg_loss.item()
        if new_pi is not None:
            disp_dict[f"{tag}reg_loss_new_pi"] = new_pi_reg_loss.item()
        if dense_predict is not None:
            disp_dict[f"{tag}reg_loss_dense"] = dense_reg_loss.item()
        if intent_loss is not None:
            disp_dict[f"{tag}intent_loss"] = intent_loss.item()
        if sem_loss is not None:
            disp_dict[f"{tag}semantic_loss"] = sem_loss.item()
        if anchor_loss is not None:
            disp_dict[f"{tag}anchor_loss"] = anchor_loss.item()

        return loss, disp_dict

    def training_step(self, data, batch_idx):
        if isinstance(data, list):
            data = data[-1]
        if self.train_scope == 'heads':
            self.net.eval()  # no drop-path noise in the frozen backbone
        elif self.train_scope in ('decoder', 'modes'):
            self.net.eval()
            self.net.time_decoder.train()
        out = self(data)
        loss, loss_dict = self.cal_loss(out, data)

        for k, v in loss_dict.items():
            self.log(
                f"train/{k}",
                v,
                on_step=True,
                on_epoch=True,
                prog_bar=False,
                sync_dist=True,
            )

        return loss

    def validation_step(self, data, batch_idx):
        if isinstance(data, list):
            data = data[-1]
        out = self(data)
        _, loss_dict = self.cal_loss(out, data)
        metrics = self.val_metrics(out, data['target'][:, 0])
        if out['new_y_hat'] is not None:
            out['y_hat'] = out['new_y_hat']
            out['pi'] = out['new_pi']
        if out['new_y_hat'] is not None:
            metrics_new = self.val_metrics_new(out, data['target'][:, 0])

        if "intent_logits" in out and "intention" in data:
            valid = data["intention"] >= 0
            if valid.any():
                pred = out["intent_logits"][valid].argmax(-1)
                self.val_intent_acc.update(pred, data["intention"][valid])
                self.val_intent_f1.update(pred, data["intention"][valid])
                self.log("val_intent_acc", self.val_intent_acc, on_step=False, on_epoch=True)
                self.log("val_intent_f1", self.val_intent_f1, on_step=False, on_epoch=True)

        self.log_dict(
            metrics,
            prog_bar=True,
            on_step=False,
            on_epoch=True,
            batch_size=1,
            sync_dist=True,
        )
        if out['new_y_hat'] is not None:
            self.log_dict(
                metrics_new,
                prog_bar=True,
                on_step=False,
                on_epoch=True,
                batch_size=1,
                sync_dist=True,
            )

    def on_test_start(self) -> None:
        save_dir = Path("./submission")
        save_dir.mkdir(exist_ok=True)
        self.submission_handler = SubmissionAv2(
            save_dir=save_dir
        )

    def test_step(self, data, batch_idx) -> None:
        if isinstance(data, list):
            data = data[-1]
        out = self(data)
        if out['new_y_hat'] is not None:
            out['y_hat'] = out['new_y_hat']
            out['pi'] = out['new_pi']
        self.submission_handler.format_data(data, out["y_hat"], out["pi"])

    def on_test_end(self) -> None:
        self.submission_handler.generate_submission_file()

    def configure_optimizers(self):
        decay = set()
        no_decay = set()
        whitelist_weight_modules = (
            nn.Linear,
            nn.Conv1d,
            nn.Conv2d,
            nn.Conv3d,
            nn.MultiheadAttention,
            nn.LSTM,
            nn.GRU,
        )
        blacklist_weight_modules = (
            nn.BatchNorm1d,
            nn.BatchNorm2d,
            nn.BatchNorm3d,
            nn.SyncBatchNorm,
            nn.LayerNorm,
            nn.Embedding,
        )
        for module_name, module in self.named_modules():
            for param_name, param in module.named_parameters():
                full_param_name = (
                    "%s.%s" % (module_name, param_name) if module_name else param_name
                )
                if "bias" in param_name:
                    no_decay.add(full_param_name)
                elif "weight" in param_name:
                    if isinstance(module, whitelist_weight_modules):
                        decay.add(full_param_name)
                    elif isinstance(module, blacklist_weight_modules):
                        no_decay.add(full_param_name)
                elif not ("weight" in param_name or "bias" in param_name):
                    no_decay.add(full_param_name)
        param_dict = {
            param_name: param for param_name, param in self.named_parameters()
        }
        inter_params = decay & no_decay
        union_params = decay | no_decay
        assert len(inter_params) == 0

        is_slot = lambda n: 'time_decoder.sem_embed' in n or 'time_decoder.anchor_embed' in n
        optim_groups = []
        for names, wd in ((decay, self.weight_decay), (no_decay, 0.0)):
            for slot in (False, True):
                ps = [param_dict[n] for n in sorted(names) if is_slot(n) == slot]
                if ps:
                    optim_groups.append({"params": ps, "weight_decay": wd,
                                         "lr_scale": self.slot_lr_mult if slot else 1.0})

        optimizer = torch.optim.AdamW(
            optim_groups, lr=self.lr, weight_decay=self.weight_decay
        )
        scheduler = WarmupCosLR(
            optimizer=optimizer,
            lr=self.lr,
            min_lr=1e-5,
            warmup_epochs=self.warmup_epochs,
            epochs=self.epochs,
        )
        return [optimizer], [scheduler]


# integrate 'DeMo' with 'RealMotion'
class StreamTrainer(Trainer):
    def __init__(self,
                 num_grad_frame=2,
                 **kwargs):
        super().__init__(**kwargs)
        self.num_grad_frame = num_grad_frame
    
    def training_step(self, data, batch_idx):
        total_step = len(data)
        num_grad_frames = min(self.num_grad_frame, total_step)
        num_no_grad_frames = total_step - num_grad_frames

        memory_dict = None
        self.eval()
        with torch.no_grad():
            for i in range(num_no_grad_frames):
                cur_data = data[i]
                cur_data['memory_dict'] = memory_dict
                out = self(cur_data)
                memory_dict = out['memory_dict']
        
        self.train()
        sum_loss = 0
        loss_dict = {}
        for i in range(num_grad_frames):
            cur_data = data[i + num_no_grad_frames]
            cur_data['memory_dict'] = memory_dict
            out = self(cur_data)
            cur_loss, cur_loss_dict = self.cal_loss(out, cur_data, tag=f'step{i + num_no_grad_frames}_')
            loss_dict.update(cur_loss_dict)
            sum_loss += cur_loss
            memory_dict = out['memory_dict']
        loss_dict['loss'] = sum_loss.item()
        for k, v in loss_dict.items():
            self.log(
                f"train/{k}",
                v,
                on_step=True,
                on_epoch=True,
                prog_bar=False,
                sync_dist=True,
            )

        return sum_loss
    
    def validation_step(self, data, batch_idx):
        memory_dict = None
        all_outs = []
        for i in range(len(data)):
            cur_data = data[i]
            if cur_data['x_positions_diff'].size(1) == 1:
                return
            cur_data['memory_dict'] = memory_dict
            out = self(cur_data)
            _, cur_loss_dict = self.cal_loss(out, cur_data, tag=f'step{i}_')
            memory_dict = out['memory_dict']
            all_outs.append(out)
        
        metrics = self.val_metrics(all_outs[-1], data[-1]['target'][:, 0])
        if all_outs[-1]['new_y_hat'] is not None:
            all_outs[-1]['y_hat'] = all_outs[-1]['new_y_hat']
            all_outs[-1]['pi'] = all_outs[-1]['new_pi']
        if all_outs[-1]['new_y_hat'] is not None:
            metrics_new = self.val_metrics_new(all_outs[-1], data[-1]['target'][:, 0])

        self.log_dict(
            metrics,
            prog_bar=True,
            on_step=False,
            on_epoch=True,
            batch_size=1,
            sync_dist=True,
        )
        if all_outs[-1]['new_y_hat'] is not None:
            self.log_dict(
                metrics_new,
                prog_bar=True,
                on_step=False,
                on_epoch=True,
                batch_size=1,
                sync_dist=True,
            )
    
    def test_step(self, data, batch_idx) -> None:
        memory_dict = None
        all_outs = []
        for i in range(len(data)):
            cur_data = data[i]
            cur_data['memory_dict'] = memory_dict
            out = self(cur_data)
            memory_dict = out['memory_dict']
            all_outs.append(out)

        if all_outs[-1]['new_y_hat'] is not None:
            all_outs[-1]['y_hat'] = all_outs[-1]['new_y_hat']
            all_outs[-1]['pi'] = all_outs[-1]['new_pi']

        self.submission_handler.format_data(data[-1], all_outs[-1]["y_hat"], all_outs[-1]["pi"])
