import pytest
import torch


@pytest.fixture(autouse=True, scope='session')
def single_cpu_thread():
    """Small workloads run faster and more reproducibly on one thread."""
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def random_field(shape=(2, 2, 7, 10), dtype=torch.complex128, seed=12, device='cpu'):
    generator = torch.Generator(device=device).manual_seed(seed)
    return torch.randn(shape, dtype=dtype, device=device, generator=generator)


cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA not available')
