"""Logging / metric tracking utilities.

``SmoothedValue`` tracks a running value with EMA-like smoothing across a
window plus global averages. ``MetricLogger`` wraps a data iterator and logs
matching MultiMAE / VideoMAE ``utils.py`` semantics.
"""
import time
import datetime
from collections import defaultdict, deque

import torch
import torch.distributed as dist

__all__ = ['SmoothedValue', 'MetricLogger']


def is_dist_avail_and_initialized():
    if not dist.is_available():
        return False
    if not dist.is_initialized():
        return False
    return True


class SmoothedValue(object):
    """Track a series of values and provide access to smoothed values over a
    window or the global series average."""

    def __init__(self, window_size=20, fmt=None):
        if fmt is None:
            fmt = '{median:.4f} ({global_avg:.4f})'
        self.deque = deque(maxlen=window_size)
        self.total = 0.0
        self.count = 0
        self.fmt = fmt

    def update(self, value, n=1):
        self.deque.append(value)
        self.count += n
        self.total += value * n

    @property
    def median(self):
        d = torch.tensor(list(self.deque))
        return d.median().item()

    @property
    def avg(self):
        d = torch.tensor(list(self.deque), dtype=torch.float32)
        return d.mean().item()

    @property
    def global_avg(self):
        return self.total / self.count

    @property
    def max(self):
        return max(self.deque)

    @property
    def value(self):
        return self.deque[-1]

    def __str__(self):
        if not self.deque:
            return f'n/a ({self.global_avg:.4f})' if self.count > 0 else 'n/a'
        return self.fmt.format(
            median=self.median, avg=self.avg, global_avg=self.global_avg,
            max=self.max, value=self.value)


class MetricLogger(object):
    def __init__(self, delimiter='\t'):
        self.meters = defaultdict(SmoothedValue)
        self.delimiter = delimiter

    def update(self, **kwargs):
        for k, v in kwargs.items():
            if v is None:
                continue
            if isinstance(v, torch.Tensor):
                v = v.item()
            assert isinstance(v, (float, int))
            self.meters[k].update(v)

    def __getattr__(self, attr):
        if attr in self.meters:
            return self.meters[attr]
        raise AttributeError(f'{type(self).__name__} has no attribute "{attr}"')

    def __str__(self):
        loss_str = []
        for name, meter in self.meters.items():
            loss_str.append(f'{name}: {str(meter)}')
        return self.delimiter.join(loss_str)

    def synchronize_between_processes(self):
        """Aggregate meter ``(count, total)`` across all DDP ranks safely.

        Uses a single ``all_gather_object`` collective over the local meter
        mapping instead of one ``barrier + all_reduce`` per meter key. This
        prevents collective deadlocks when a data-dependent diagnostic (e.g.
        ``grad_cos_resp_tir``, omitted on a rank whose probed batch had zero
        respiration gradient) is present on some ranks and absent on others,
        and averages strictly over the ranks/steps that emitted valid values.
        """
        if not is_dist_avail_and_initialized():
            return
        local = {k: (int(m.count), float(m.total))
                 for k, m in self.meters.items()}
        gathered = [None] * dist.get_world_size()
        dist.all_gather_object(gathered, local)

        # Preserve insertion order starting from rank 0, then any remaining keys.
        ordered_keys = []
        seen = set()
        for part in gathered:
            for k in (part or {}):
                if k not in seen:
                    seen.add(k)
                    ordered_keys.append(k)

        for k in ordered_keys:
            total_count = sum(int(part[k][0]) for part in gathered
                              if part and k in part)
            total_sum = sum(float(part[k][1]) for part in gathered
                            if part and k in part)
            meter = self.meters[k]
            meter.count = total_count
            meter.total = total_sum

    def add_meter(self, name, meter):
        self.meters[name] = meter

    def log_every(self, iterable, print_freq, header=None):
        i = 0
        if not header:
            header = ''
        start_time = time.time()
        end = time.time()
        iter_time = SmoothedValue(fmt='{avg:.4f}')
        data_time = SmoothedValue(fmt='{avg:.4f}')
        space_fmt = ':' + str(len(str(len(iterable)))) + 'd'
        log_msg = self.delimiter.join([
            header, '[{0' + space_fmt + '}/{1}]',
            'eta: {eta}', '{meters}', 'time: {time}', 'data: {data}'
        ])
        for obj in iterable:
            data_time.update(time.time() - end)
            yield obj
            iter_time.update(time.time() - end)
            if i % print_freq == 0 or i == len(iterable) - 1:
                eta_seconds = iter_time.global_avg * (len(iterable) - i)
                eta_string = str(datetime.timedelta(seconds=int(eta_seconds)))
                print(log_msg.format(
                    i, len(iterable), eta=eta_string,
                    meters=str(self), time=str(iter_time), data=str(data_time)))
            i += 1
            end = time.time()
        total_time = time.time() - start_time
        total_time_str = str(datetime.timedelta(seconds=int(total_time)))
        if len(iterable) == 0:
            # An empty iterable is a CONFIGURATION problem (a split smaller than
            # batch_size with drop_last, an over-narrow task filter, ...) and the
            # runners report it with an actionable message at loader creation.
            # Do not turn it into a ZeroDivisionError here -- that hid the cause
            # behind a traceback in this print statement.
            print(f'{header} WARNING: the iterable is EMPTY (0 batches) -- '
                  f'nothing was trained; check --batch_size / --max_entries / '
                  f'the data selection.')
            return
        print(f'{header} Total time: {total_time_str} ({total_time / len(iterable):.4f} s / it)')
