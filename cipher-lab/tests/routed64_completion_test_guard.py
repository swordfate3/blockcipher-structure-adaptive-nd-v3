"""Test-only child guard: public tensors, no optimizer, cipher, private data or network."""
from __future__ import annotations

import importlib.abc
import os
import secrets
import socket
import sys
from typing import NoReturn


def forbidden(*args: object, **kwargs: object) -> NoReturn:
    raise AssertionError('artificial-only child: forbidden operation')


def install(*, public_kat: bool = False) -> None:
    class ArtificialOnly(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname: str, path: object = None,
                      target: object = None) -> None:
            if ((fullname.startswith('cipher_lab.ciphers') and not public_kat)
                    or fullname.startswith('backups')
                    or fullname.rsplit('.', 1)[-1] in {
                        'config', 'data', 'key_archive', 'training', 'artifacts'}
                    and fullname.startswith(('cipher_lab.', 'cipher_lab_plugins.'))):
                raise ModuleNotFoundError('artificial-only child forbids ' + fullname,
                                          name=fullname)

    sys.meta_path.insert(0, ArtificialOnly())
    # Torch/NumPy lazy imports receive only artificial bootstrap bytes.
    os.urandom = lambda size: bytes(size)
    secrets.randbits = lambda k: 0
    import numpy.random  # noqa: F401
    import torch

    os.urandom = forbidden
    for name in ('randbits', 'token_bytes', 'token_hex', 'token_urlsafe', 'randbelow', 'choice'):
        setattr(secrets, name, forbidden)
    import random

    setattr(random, 'SystemRandom', forbidden)
    random._urandom = forbidden  # type: ignore[attr-defined]
    socket.socket.connect = forbidden  # type: ignore[method-assign]
    socket.create_connection = forbidden
    for name in ('init', '_lazy_init', 'is_available'):
        setattr(torch.cuda, name, forbidden)
    for cls in (torch.optim.Adam, torch.optim.AdamW, torch.optim.SGD, torch.optim.RMSprop):
        for name in ('__init__', 'step', 'zero_grad'):
            setattr(cls, name, forbidden)
