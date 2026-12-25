"""多个对局进程共享一份 Mortal S42，按固定批量推理，避免批量大小改变配对决策。"""

import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from multiprocessing.connection import wait
from threading import Thread
from time import monotonic

import numpy as np


class Client:
    engine_type = "mortal"
    name = "S42.8k"
    version = 4
    is_oracle = False
    enable_quick_eval = False
    enable_rule_based_agari_guard = True

    def __init__(self, pipe):
        self.pipe = pipe
        self.cache = {}

    def react_batch(self, obs, masks, invisible_obs):
        if invisible_obs is not None:
            raise RuntimeError("禁止向 Mortal 提供隐藏信息")
        # 同一局面的多个策略在分歧前会遇到完全相同的公开观测。
        key = (np.stack(obs).tobytes(), np.stack(masks).tobytes())
        if key not in self.cache:
            self.pipe.send((obs, masks))
            result = self.pipe.recv()
            if isinstance(result, str):
                raise RuntimeError(result)
            if len(self.cache) >= 512:
                self.cache.clear()
            self.cache[key] = result
        return self.cache[key]


class Graph:
    """固定大小的 S42 贪心推理。首次启动将输出与原始引擎对齐。"""

    def __init__(self, engine):
        self.engine = engine
        self.graph = None

    def react_batch(self, obs, masks, invisible):
        import torch

        x, mask = torch.from_numpy(np.stack(obs)), torch.from_numpy(np.stack(masks))
        with torch.inference_mode():
            if self.graph is None:
                reference = self.engine.react_batch(obs, masks, invisible)
                self.x, self.mask = x.cuda(), mask.cuda()
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream), torch.autocast("cuda"):
                    for _ in range(3):
                        self.engine.dqn(self.engine.brain(self.x), self.mask)
                torch.cuda.current_stream().wait_stream(stream)
                self.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph, stream=stream), torch.autocast("cuda"):
                    self.q = self.engine.dqn(self.engine.brain(self.x), self.mask)
                    self.actions = self.q.argmax(dim=-1)
                self.graph.replay()
                if self.actions.tolist() != reference[0] or not np.allclose(self.q.tolist(), reference[1]):
                    raise RuntimeError("Mortal 批量推理校验失败")
            self.x.copy_(x)
            self.mask.copy_(mask)
            self.graph.replay()
            return self.actions.tolist(), self.q.tolist(), mask.tolist(), [True] * len(obs)


def serve(pipes, device, batch, ready):
    from Mortal.mortal import MortalTeacher
    import torch

    try:
        torch.set_num_threads(1)
        teacher = MortalTeacher(device=device)
        teacher.open()
        engine = Graph(teacher._engine) if device == "cuda" else teacher._engine
    except BaseException as exc:
        ready.put(exc)
        return
    ready.put(None)
    active = set(pipes)
    while active:
        jobs, obs, masks = [], [], []
        deadline = None
        while active and len(obs) <= batch - 2:
            timeout = None if not jobs else max(0., deadline - monotonic())
            pending = wait(active, timeout=timeout)
            if not pending:
                break
            for pipe in pending:
                try:
                    x, mask = pipe.recv()
                except EOFError:
                    active.remove(pipe)
                    continue
                if not jobs:
                    deadline = monotonic() + .00025
                jobs.append((pipe, len(obs), len(x)))
                obs.extend(x)
                masks.extend(mask)
                if len(obs) > batch - 2:
                    break
            if jobs and monotonic() >= deadline:
                break
        if jobs:
            try:
                pad = batch - len(obs)
                result = engine.react_batch(obs + [obs[-1]] * pad, masks + [masks[-1]] * pad, None)
                for pipe, offset, size in jobs:
                    pipe.send(tuple(col[offset:offset + size] for col in result))
            except Exception as exc:
                for pipe, _, _ in jobs:
                    pipe.send(str(exc))


def parallel(jobs, fn, initialize, args, workers, device):
    """先启动 worker 再由本进程加载 CUDA。每个 worker 只创建独立的 Rust 会话。"""
    from queue import Queue

    ctx = mp.get_context("spawn")
    endpoints = ctx.Queue()
    pipes = [ctx.Pipe() for _ in range(workers)]
    for client, _ in pipes:
        endpoints.put(client)
    ready = Queue()
    server = Thread(target=serve, args=([s for _, s in pipes], device, max(4, workers), ready), daemon=True)
    server.start()
    error = ready.get()
    if error:
        raise error
    try:
        with ProcessPoolExecutor(workers, mp_context=ctx, initializer=initialize,
                                 initargs=(endpoints, *args)) as pool:
            yield from pool.map(fn, jobs, chunksize=1)
    finally:
        for client, _ in pipes:
            client.close()
        endpoints.close()
        server.join(timeout=5)
