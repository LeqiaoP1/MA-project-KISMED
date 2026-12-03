"""W&B loss logging: per-step train loss + per-epoch validation loss.

The four-stream arm runs 150 epochs, so a per-EPOCH aggregate (150 points) is
too coarse to diagnose a divergence -- `train/loss` is written every optimizer
step by the engine through the generic ``log_writer`` sink, and `val/loss` is
written on every eval epoch. Both must share ONE step axis (the global optimizer
step), otherwise the backend rejects the later points as non-monotonic.
"""
import os
import sys

import pytest
import torch

CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if CODE_DIR not in sys.path:
    sys.path.insert(0, CODE_DIR)

from engines.pretrain import train_one_epoch
from utils.wandb_logger import WandbLogger


class _RecordingWriter:
    """Stands in for the W&B logger; records (tag, value, step)."""

    def __init__(self):
        self.calls = []

    def add_scalar(self, tag, value, step):
        self.calls.append((tag, value, step))


class _StubModel(torch.nn.Module):
    """Returns the exact dict shape the multimodal engine consumes."""

    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(1))

    def forward(self, batch, counts_generator=None, placement_generator=None):
        assert isinstance(batch, dict) and 'tir' in batch
        assert counts_generator is not None and placement_generator is not None
        return {'loss': self.w + 1.0, 'losses_mse': {'tir': 1.0},
                'kept': {'tir': 50.0}, 'mode': 1.0, 'n_batch': 350.0}


def _batches(n):
    return [{'tir': torch.zeros(1, 3, 4, 8, 8)} for _ in range(n)]


def test_engine_writes_one_train_loss_per_optimizer_step():
    writer = _RecordingWriter()
    model = _StubModel()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
    train_one_epoch(
        model=model, data_loader=_batches(3), optimizer=optimizer,
        device=torch.device('cpu'), epoch=1, loss_scaler=None,
        log_writer=writer, start_steps=5, steps_per_epoch=3, rank=0)

    assert [c[0] for c in writer.calls] == ['train/loss'] * 3
    # The step axis is the GLOBAL optimizer step, so epoch 1 resumes at 5.
    assert [c[2] for c in writer.calls] == [5, 6, 7]
    assert all(c[1] == pytest.approx(1.0) for c in writer.calls)


def test_engine_without_a_writer_still_runs():
    model = _StubModel()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
    stats = train_one_epoch(
        model=model, data_loader=_batches(2), optimizer=optimizer,
        device=torch.device('cpu'), epoch=0, loss_scaler=None,
        log_writer=None, start_steps=0, steps_per_epoch=2, rank=0)
    assert stats['loss'] == pytest.approx(1.0)


class _FakeRun:
    def __init__(self):
        self.calls = []

    def log(self, metrics, step=None):
        self.calls.append((dict(metrics), step))


def test_add_scalar_delegates_to_the_run():
    run = _FakeRun()
    WandbLogger(run).add_scalar('train/loss', 1.5, 3)
    assert run.calls == [({'train/loss': 1.5}, 3)]


def test_disabled_logger_is_a_noop():
    logger = WandbLogger(None)
    assert not logger.enabled
    logger.add_scalar('train/loss', 1.5, 3)      # must not raise
    logger.log({'val/loss': 1.0}, step=1)
    logger.finish()


def test_fourstream_config_enables_wandb_and_the_runner_wires_it():
    import yaml
    # Path intentionally archived (2026-11-30); retained for regression coverage.
    cfg_path = os.path.join(
        CODE_DIR, 'configs', 'pretrain', 'archive',
        'stage2_fourstream_tir_rgb2d_bp_resp_small_random.yaml')
    with open(cfg_path) as fh:
        cfg = yaml.safe_load(fh)
    assert cfg['log_wandb'] is True
    assert cfg['wandb_project']

    src = open(os.path.join(CODE_DIR, 'runners', 'run_pretrain.py')).read()
    assert 'log_writer=wandb_logger' in src
    assert "wandb_logger.log({'val/loss'" in src
    engine = open(os.path.join(CODE_DIR, 'engines', 'pretrain.py')).read()
    assert "add_scalar('train/loss'" in engine


def _tiny_probe_model(grad_balance_freq: int):
    """Tiny two-stream fixture matching `_tiny_model`'s ADR-007 feasibility
    envelope (`n_budget=80`, `video_cap_ratio=0.5`, `video_min_tubes=7`)."""
    from core.multimae import _tiny_model

    torch.manual_seed(0)
    return _tiny_model(
        streams=('tir', 'resp'),
        n_budget=80, video_cap_ratio=0.5, video_min_tubes=7,
        target_norm='none', signal_weight=2.0,
        resp_loss_mse_weight=1.0, resp_loss_pearson_weight=1.0,
        grad_balance_freq=grad_balance_freq,
    )


def _tiny_batches(model, n: int):
    return [{
        'tir': torch.randn(2, 3, model.num_frames,
                           model.input_size, model.input_size),
        'resp': torch.randn(2, 1, model.seq_len),
    } for _ in range(n)]


def test_engine_and_runner_payload_trace_grad_ratio_and_cosine_together():
    """ADR-018: real engine stats -> runner epoch_wandb_payload -> WandbLogger."""
    import math
    from runners.run_pretrain import epoch_wandb_payload

    model = _tiny_probe_model(grad_balance_freq=1)
    batches = _tiny_batches(model, 2)
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-3)
    fake_run = _FakeRun()
    wb = WandbLogger(fake_run)

    stats = train_one_epoch(
        model=model, data_loader=batches, optimizer=optimizer,
        device=torch.device('cpu'), epoch=1, loss_scaler=None,
        log_writer=wb, start_steps=2, steps_per_epoch=2, rank=0)

    for key in ('grad_norm_tir', 'grad_norm_resp',
                'grad_ratio_resp_to_tir', 'grad_cos_resp_tir'):
        assert key in stats, f'missing {key} in train_one_epoch stats'
        assert math.isfinite(stats[key]), f'non-finite {key}: {stats[key]}'
    assert stats['grad_ratio_resp_to_tir'] >= 0.0
    assert -1.0 <= stats['grad_cos_resp_tir'] <= 1.0

    # Exercise the ACTUAL runner payload helper rather than hand-crafting keys.
    payload, wb_step = epoch_wandb_payload(
        stats, epoch=1, steps_per_epoch=2, epoch_seconds=1.25)
    assert wb_step == 4
    wb.log(payload, step=wb_step)
    logged_epoch, logged_step = fake_run.calls[-1]
    assert logged_step == 4
    assert logged_epoch['train_epoch/grad_ratio_resp_to_tir'] == pytest.approx(
        stats['grad_ratio_resp_to_tir'])
    assert logged_epoch['train_epoch/grad_cos_resp_tir'] == pytest.approx(
        stats['grad_cos_resp_tir'])
    assert logged_epoch['epoch'] == 1
    assert logged_epoch['train_epoch/seconds'] == pytest.approx(1.25)


def test_engine_omits_grad_probe_keys_when_freq_is_zero():
    """ADR-018: grad_balance_freq=0 must emit no grad_* keys in engine stats."""
    model = _tiny_probe_model(grad_balance_freq=0)
    batches = _tiny_batches(model, 2)
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-3)

    stats = train_one_epoch(
        model=model, data_loader=batches, optimizer=optimizer,
        device=torch.device('cpu'), epoch=0, loss_scaler=None,
        log_writer=None, start_steps=0, steps_per_epoch=2, rank=0)

    for key in ('grad_norm_tir', 'grad_norm_resp',
                'grad_ratio_resp_to_tir', 'grad_cos_resp_tir'):
        assert key not in stats


def test_probe_step_uses_monotonic_optimizer_step_under_update_freq():
    """ADR-018: with update_freq=2, probe step fires only on final_step and
    advances monotonically across epochs (0, 1, 2, 3, 4, 5)."""
    seen_steps = []

    class _StepSpyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros(1))

        def forward(self, batch, counts_generator=None,
                    placement_generator=None, epoch=0, step=None):
            seen_steps.append(step)
            out = {'loss': self.w + 1.0, 'losses_mse': {'tir': 1.0}}
            if step is not None and step % 2 == 0:
                out['diagnostics'] = {
                    'grad_norm_tir': 1.0,
                    'grad_norm_resp': 2.0,
                    'grad_ratio_resp_to_tir': 2.0,
                    'grad_cos_resp_tir': 0.25,
                }
            return out

    model = _StepSpyModel()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
    # 6 micro-batches per epoch with update_freq=2 -> 3 optimizer steps / epoch.
    steps_per_epoch = 3
    for epoch in (0, 1):
        stats = train_one_epoch(
            model=model, data_loader=_batches(6), optimizer=optimizer,
            device=torch.device('cpu'), epoch=epoch, loss_scaler=None,
            update_freq=2, start_steps=epoch * steps_per_epoch,
            steps_per_epoch=steps_per_epoch, rank=0)
        assert stats['grad_cos_resp_tir'] == pytest.approx(0.25)

    assert seen_steps == [
        None, 0, None, 1, None, 2,   # epoch 0: 3 optimizer steps
        None, 3, None, 4, None, 5,   # epoch 1: monotonic continuation
    ]


def _ddp_asymmetric_meter_worker(rank: int, world_size: int, init_file: str,
                                 out_file: str):
    import json
    import torch.distributed as dist
    from utils.logger import MetricLogger

    dist.init_process_group(
        backend='gloo',
        init_method=f'file://{init_file}',
        rank=rank,
        world_size=world_size,
    )
    try:
        logger = MetricLogger(delimiter='  ')
        logger.update(loss=1.0 + rank, grad_norm_tir=1.0)
        if rank == 0:
            logger.update(grad_norm_resp=2.0,
                          grad_ratio_resp_to_tir=2.0,
                          grad_cos_resp_tir=0.5)
        else:
            # Simulates a rank whose probed batch had zero resp gradient and
            # therefore omitted `grad_cos_resp_tir`.
            logger.update(grad_norm_resp=0.0,
                          grad_ratio_resp_to_tir=0.0)

        logger.synchronize_between_processes()
        rendered = str(logger)  # must not fail on empty local deque on rank 1
        assert 'grad_cos_resp_tir' in rendered
        if rank == 1:
            assert len(logger.meters['grad_cos_resp_tir'].deque) == 0
            assert 'grad_cos_resp_tir: n/a (0.5000)' in rendered
        result = {
            k: {'count': m.count, 'global_avg': m.global_avg,
                'local_n': len(m.deque)}
            for k, m in logger.meters.items()
        }
        with open(f'{out_file}.{rank}.json', 'w') as fh:
            json.dump(result, fh)
    finally:
        dist.destroy_process_group()


def test_metric_logger_ddp_sync_handles_asymmetric_diagnostic_keys(tmp_path):
    """ADR-018 I2: 2-rank gloo sync with missing grad_cos_resp_tir on rank 1
    must not deadlock (bounded timeout) and must average strictly over valid
    entries without fabricating a local deque sample on rank 1."""
    import json
    import time
    import torch.multiprocessing as mp

    init_file = str(tmp_path / 'ddp_init')
    out_prefix = str(tmp_path / 'rank_out')
    ctx = mp.start_processes(
        _ddp_asymmetric_meter_worker,
        args=(2, init_file, out_prefix),
        nprocs=2,
        join=False,
        start_method='spawn',
    )
    deadline = time.monotonic() + 60.0
    try:
        while not ctx.join(timeout=max(0.1, deadline - time.monotonic())):
            if time.monotonic() >= deadline:
                for proc in ctx.processes:
                    if proc.is_alive():
                        proc.terminate()
                for proc in ctx.processes:
                    proc.join(timeout=5.0)
                pytest.fail(
                    '2-rank gloo MetricLogger.synchronize_between_processes '
                    'timed out after 60s (possible DDP collective deadlock).')
    finally:
        for proc in ctx.processes:
            if proc.is_alive():
                proc.kill()

    r0 = json.loads(open(f'{out_prefix}.0.json').read())
    r1 = json.loads(open(f'{out_prefix}.1.json').read())

    assert {k: (v['count'], v['global_avg']) for k, v in r0.items()} == {
        k: (v['count'], v['global_avg']) for k, v in r1.items()
    }
    assert r0['loss']['global_avg'] == pytest.approx(1.5)
    assert r0['grad_ratio_resp_to_tir']['count'] == 2
    assert r0['grad_ratio_resp_to_tir']['global_avg'] == pytest.approx(1.0)
    # Valid-only average: rank 1 omitted grad_cos_resp_tir, so count == 1,
    # global_avg stays 0.5 (not diluted to 0.25), and rank 1 keeps local_n == 0.
    assert r0['grad_cos_resp_tir']['count'] == 1
    assert r0['grad_cos_resp_tir']['global_avg'] == pytest.approx(0.5)
    assert r0['grad_cos_resp_tir']['local_n'] == 1
    assert r1['grad_cos_resp_tir']['local_n'] == 0


@pytest.mark.parametrize('bad_uf', [0, -1])
def test_update_freq_lt_one_is_rejected_at_startup_and_engine(bad_uf, monkeypatch):
    """ADR-018 §2.1.B.1: update_freq >= 1 enforced by runner and engine."""
    from runners.run_pretrain import get_args

    monkeypatch.setattr('sys.argv',
                        ['run_pretrain.py', '--update_freq', str(bad_uf)])
    with pytest.raises(SystemExit, match='--update_freq must be >= 1'):
        get_args()

    model = _StubModel()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
    with pytest.raises(ValueError, match='update_freq must be >= 1'):
        train_one_epoch(
            model=model, data_loader=_batches(1), optimizer=optimizer,
            device=torch.device('cpu'), epoch=0, loss_scaler=None,
            update_freq=bad_uf, start_steps=0, steps_per_epoch=1, rank=0)
