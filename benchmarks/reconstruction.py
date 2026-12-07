"""Seeded CPU/CUDA reconstruction benchmark on simulated speckles; prints a JSON report.

python -m benchmarks.reconstruction --method phase --device cpu
python -m benchmarks.reconstruction --method raar --device cuda --restarts 4
python -m benchmarks.reconstruction --method oss --object-type positive --iterations 2000
python -m benchmarks.reconstruction --method hybrid --optimizer lbfgs --refinement-iterations 20

Success means a far amplitude NMSE below --success-nmse, not unique phase recovery.
Timings cover the reconstruction only (CUDA is synchronized around it).
"""
import argparse
import json
import platform
import time
from functools import partial

import torch

from speckleret import initializers, losses, metrics, optimization, retrieval, supports, transforms
from speckleret.measurements import Measurement
from speckleret.projections import OSS, RAAR, Constraints

AD_METHODS = ('phase', 'lbfgs', 'hybrid')


def parse_arguments():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--method', choices=AD_METHODS + ('raar', 'oss'), default='phase')
    parser.add_argument('--optimizer', choices=['adam', 'lbfgs'], default='adam', help='AD optimizer (phase/hybrid)')
    parser.add_argument('--loss', choices=list(losses.LOSSES), default='amplitude_mse')
    parser.add_argument('--optimize-amplitude', action='store_true')
    parser.add_argument('--refinement-iterations', type=int, default=50, help='hybrid AD steps after RAAR')
    parser.add_argument('--lbfgs-inner-iterations', type=int, default=5)
    parser.add_argument('--detector-mask-fraction', type=float, default=0., help='random missing far pixels')
    parser.add_argument('--object-type', choices=['complex', 'positive'], default='complex')
    parser.add_argument('--batch', type=int, default=4)
    parser.add_argument('--size', type=int, default=32)
    parser.add_argument('--seeds', type=int, default=3)
    parser.add_argument('--iterations', type=int, default=200)
    parser.add_argument('--restarts', type=int, default=4, help='RAAR/OSS/hybrid random starts')
    parser.add_argument('--oss-enforce-magnitude', action='store_true')
    parser.add_argument('--oss-stages', type=int, default=10)
    parser.add_argument('--threads', type=int, default=1, help='CPU threads')
    parser.add_argument('--success-nmse', type=float, default=1e-3)
    parser.add_argument('--noise-std', type=float, default=0., help='Gaussian far intensity noise, relative to the peak')
    parser.add_argument('--photons-per-peak', type=float, default=0., help='Poisson noise: counts at the brightest pixel')
    parser.add_argument('--shift-y', type=int, default=0, help='far-field calibration error in pixels')
    parser.add_argument('--shift-x', type=int, default=0, help='far-field calibration error in pixels')
    args = parser.parse_args()
    if args.method == 'lbfgs':
        args.optimizer = 'lbfgs'
    return args


def simulate(args, seed, device):
    """Random supported object and its (possibly noisy, shifted, masked) measurements.

    Also returns the measured far amplitude including masked pixels, for reporting.
    """
    generator = torch.Generator(device=device).manual_seed(seed)
    shape = (args.batch, 1, args.size, args.size)
    if args.object_type == 'positive':
        target = torch.rand(shape, device=device, generator=generator).to(torch.complex64)
    else:
        target = torch.randn(shape, dtype=torch.complex64, device=device, generator=generator)
    support = supports.disk_support(target, radius=args.size / 4)
    target = transforms.apply_support(target, support)
    near, ideal_far = target.abs(), transforms.fourier_transform(target).abs()
    near_data, far_data = Measurement(near), Measurement(ideal_far)
    if args.photons_per_peak:
        planes = []
        for amplitude in (near, ideal_far):
            intensity = amplitude.square()
            gain = args.photons_per_peak / intensity.amax((-2, -1), keepdim=True)
            planes.append(Measurement(torch.poisson(gain * intensity, generator=generator), 'counts', gain=gain))
        near_data, far_data = planes
    if args.noise_std:
        intensity = far_data.amplitude().square()
        noise = torch.randn(intensity.shape, device=device, generator=generator)
        noisy = intensity + args.noise_std * intensity.amax((-2, -1), keepdim=True) * noise
        far_data = Measurement(noisy.clamp_min(0).sqrt())
    far_data.data = torch.roll(far_data.data, (args.shift_y, args.shift_x), dims=(-2, -1))
    measured_far = far_data.amplitude()
    if args.detector_mask_fraction:
        far_data.mask = torch.rand(ideal_far.shape, device=device, generator=generator) >= args.detector_mask_fraction
    return target, support, ideal_far, measured_far, near_data, far_data


def reconstruct(args, support, near, far, iterations, generator):
    """Run the selected method; return the field and optimizer diagnostics (AD only)."""
    if args.method in AD_METHODS:
        optimizer = (partial(torch.optim.LBFGS, max_iter=args.lbfgs_inner_iterations, history_size=10,
                         line_search_fn='strong_wolfe')
                     if args.optimizer == 'lbfgs' else None)
        options = dict(loss=args.loss, optimize_amplitude=args.optimize_amplitude, optimizer=optimizer,
                       record_every=20)
        if args.method == 'hybrid':
            return optimization.hybrid_reconstruct((near, far), support, restarts=args.restarts,
                                                   projection_iterations=iterations, generator=generator,
                                                   iterations=args.refinement_iterations, **options)
        start = initializers.random_phases(near.amplitude(), generator)
        return optimization.reconstruct((near, far), support, init=start, iterations=iterations, **options)
    if args.method == 'oss':
        algorithm = OSS(positivity=args.object_type == 'positive', enforce_magnitude=args.oss_enforce_magnitude,
                        n_stages=args.oss_stages)
    else:
        algorithm = RAAR()
    near_amplitude = near.amplitude()
    if args.method == 'oss' and not args.oss_enforce_magnitude:
        near_amplitude = torch.ones_like(near_amplitude)  # placeholder start; only the support is imposed
    constraints = Constraints(near_amplitude, far.amplitude(), support, far_mask=far.mask)
    return retrieval.run_restarts(constraints, algorithm, iterations, args.restarts, generator, record_every=20)


def main():
    args = parse_arguments()
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    samples, timings, ad_diagnostics = [], [], []
    for seed in range(args.seeds):
        target, support, ideal_far, measured, near, far = simulate(args, seed, device)
        if seed == 0:  # warm-up
            reconstruct(args, support, near, far, 3, torch.Generator(device=device).manual_seed(999))
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        out, info = reconstruct(args, support, near, far, args.iterations,
                                torch.Generator(device=device).manual_seed(seed + 1000))
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        timings.append(time.perf_counter() - start)
        if args.method in AD_METHODS:
            ad_diagnostics.append(dict(seed=seed, initial_loss=info['loss'][0].flatten().tolist(),
                                       best_loss=info['best_loss'].flatten().tolist()))
        predicted = transforms.fourier_transform(out)
        columns = dict(nmse=metrics.normalized_mse(predicted, measured),
                       ideal_nmse=metrics.normalized_mse(predicted, ideal_far),
                       supported_nmse=metrics.normalized_mse(
                           transforms.fourier_transform(transforms.apply_support(out, support)), measured),
                       observed_nmse=metrics.normalized_mse(predicted, measured, far.mask),
                       r_factor_fourier=metrics.fourier_r_factor(predicted, measured),
                       field_overlap=metrics.quality(out, target, support))
        columns = {name: values.flatten().tolist() for name, values in columns.items()}
        samples.extend(dict(seed=seed, sample=i, **{name: values[i] for name, values in columns.items()})
                       for i in range(args.batch))
    report = dict(configuration=vars(args), python=platform.python_version(), torch=torch.__version__,
                  device_name=torch.cuda.get_device_name(device) if device.type == 'cuda' else platform.processor(),
                  seconds_per_batch=timings, mean_seconds_per_sample=sum(timings) / (args.batch * args.seeds),
                  measurement_success_fraction=sum(s['nmse'] < args.success_nmse for s in samples) / len(samples),
                  optimizer_diagnostics=ad_diagnostics, samples=samples)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
