"""Optional domain-aware samplers."""

from __future__ import annotations

from typing import Dict, Iterable, Iterator, List

import numpy as np
from torch.utils.data import Sampler


class RoundRobinDomainSampler(Sampler[int]):
    """Alternate indices across domains to reduce domain imbalance inside an epoch."""

    def __init__(self, domain_ids: Iterable[int], shuffle: bool = True, seed: int = 42) -> None:
        self.domain_ids = np.asarray(list(domain_ids), dtype=np.int64)
        self.shuffle = shuffle
        self.seed = seed

        self.domain_to_indices: Dict[int, List[int]] = {}
        for idx, domain_id in enumerate(self.domain_ids.tolist()):
            self.domain_to_indices.setdefault(domain_id, []).append(idx)

    def __iter__(self) -> Iterator[int]:
        rng = np.random.default_rng(self.seed)
        pools = {domain: indices.copy() for domain, indices in self.domain_to_indices.items()}
        if self.shuffle:
            for indices in pools.values():
                rng.shuffle(indices)
        exhausted = False
        while not exhausted:
            exhausted = True
            for domain in sorted(pools):
                if pools[domain]:
                    exhausted = False
                    yield pools[domain].pop()

    def __len__(self) -> int:
        return int(len(self.domain_ids))

