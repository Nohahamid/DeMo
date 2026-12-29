# CPU check of a few training steps (random init) with the repo config. Usage: python tools/cpu_train_step.py key=value ...
# Paths below point at a small local test set; edit them for your machine.
import sys, torch, warnings; warnings.filterwarnings("ignore")
import mamba_ssm.ops.triton.layernorm as ln
def _w(f):
    def g(*a, residual_in_fp32=False, **k):
        out = f(*a, **k)
        return out
    return g
ln.layer_norm_fn = _w(ln.layer_norm_ref); ln.rms_norm_fn = _w(ln.rms_norm_ref)
import importlib
for mod in ['mamba_ssm.modules.mamba_simple', 'src.model.layers.mamba.vim_mamba', 'src.model.model_forecast', 'src.model.layers.time_decoder', 'mamba_ssm.models.mixer_seq_simple']:
    try:
        sys.path.insert(0, '/home/claude/demo'); mm = importlib.import_module(mod)
        for n in ('layer_norm_fn', 'rms_norm_fn'):
            if hasattr(mm, n): setattr(mm, n, getattr(ln, n))
    except Exception as e: print('skip', mod, e)
sys.path.insert(0, '/home/claude/demo')
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
ov = sys.argv[1:]
with initialize_config_dir(config_dir='/home/claude/demo/conf', version_base=None):
    c = compose(config_name='config', overrides=["datamodule.target.data_root=/home/claude/pp40/data/DeMo_processed",
        "intention_dir=/tmp/lab2", "slot_dir=/tmp/sl2", "semantic_slots=true", "train_scope=decoder",
        "batch_size=8", "num_workers=0", "lr=5e-5"] + ov)
m = instantiate(c.model.target); dm = instantiate(c.datamodule.target); dm.setup()
opt = m.configure_optimizers(); opt = opt[0][0] if isinstance(opt, tuple) else (opt['optimizer'] if isinstance(opt, dict) else opt)
opt = opt[0] if isinstance(opt, list) else opt
m.train(); m.log = lambda *a, **k: None; m.log_dict = lambda *a, **k: None
for i, b in enumerate(dm.train_dataloader()):
    loss = m.training_step(b, i); loss = loss['loss'] if isinstance(loss, dict) else loss
    opt.zero_grad(); loss.backward(); opt.step()
    print(f'step {i} loss {loss.item():.3f}')
    if i == 3: break
