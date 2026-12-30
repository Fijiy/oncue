"""CPU unit test for the training loss. No model download or training."""
import ast
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit import DATA, OUT, ROOT, read, score_file

sys.path.insert(0, str(ROOT / "run/code"))
import oncue_common as oc


def trainer_function():
    # train.py starts GPU training on import. Extract just the actual function.
    path = ROOT / "run/code/train.py"
    tree = ast.parse(path.read_text())
    fn, = [d for d in tree.body if isinstance(d, ast.FunctionDef) and d.name == "timing_loss"]
    env = dict(torch=torch, turn_targets=oc.turn_targets, first_post_loglik=oc.first_post_loglik)
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(path), "exec"), env)
    return env


def check():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled.")
    torch.set_num_threads(1)
    env = trainer_function()
    items = {it["knowledge_item_id"]: it for it in oc.load_items(DATA)}
    checked = 0
    for obj, prefix in [("fp", "CV"), ("bce", "CVbce")]:
        args = SimpleNamespace(**read(OUT / f"{prefix}_f0/args.json"))
        env["args"] = args
        for seed in range(3):
            for fold in range(5):
                for uid, trace in read(score_file(obj, seed, fold)).items():
                    it = items[uid]
                    n = it["n_turns"]
                    z = torch.tensor(trace["z"], dtype=torch.float32, requires_grad=True)
                    # Only an aggregate mass was archived. Vary the log masses
                    # across turns to test the auxiliary term and its gradient.
                    mass = torch.linspace(-2., -0.05, n, requires_grad=True)
                    env["fmt"] = SimpleNamespace(build=lambda item: ([], range(item["n_turns"])))
                    env["forward_slots"] = lambda ids, slots, grad: (z, mass)
                    actual = env["timing_loss"](it)
                    best = it["ground_truth"]["accepted_best_turns"]
                    y = torch.tensor([float(t in best) for t in range(1, n+1)], dtype=torch.double)
                    assert oc.turn_targets(it, args.omega) == y.tolist()
                    x = z.double()
                    if obj == "fp":
                        wait = torch.sigmoid(-x)
                        before = torch.cat([torch.ones_like(x[:1]), wait[:-1].cumprod(0)])
                        prob = (y * x.sigmoid() * before).sum()
                        ref = -(prob + 1e-6).log()
                    else:
                        ref = 10 * (torch.logaddexp(x, torch.zeros_like(x)) - y*x).mean()
                    ref = ref - 0.2 * mass.double().mean()
                    torch.testing.assert_close(actual.double(), ref, rtol=1e-5, atol=1e-5)
                    dz, dm = torch.autograd.grad(actual, (z, mass))
                    rz, rm = torch.autograd.grad(ref, (z, mass))
                    torch.testing.assert_close(dz, rz, rtol=1e-5, atol=1e-5)
                    torch.testing.assert_close(dm, rm, rtol=1e-6, atol=1e-8)
                    if obj == "fp":
                        assert dz[max(best):].count_nonzero().item() == 0
                    checked += 1
    assert checked == 2304
    print(f"Loss values and gradients matched on {checked} item traces.")


if __name__ == "__main__":
    check()
