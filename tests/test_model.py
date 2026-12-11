"""Tests for model-side operator composition helpers."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal, cast

import mr2
import pytest
import torch

from pinqi_mrf.config import AcquisitionConfig, EMAConfig, LossConfig, PINQIModelConfig
from pinqi_mrf.data import BatchType
from pinqi_mrf.finetune import FineTuneModule
from pinqi_mrf.parameters import LogRelaxationTransform
from pinqi_mrf.pinqi import PINQI, PINQIConfig
from pinqi_mrf.signal_models import SubspaceLookup


class DummyScalingSignalModel(mr2.operators.SignalModel[torch.Tensor, torch.Tensor, torch.Tensor]):
    """Small signal model with a pure multiplicative first parameter."""

    def forward(self, m0: torch.Tensor, p1: torch.Tensor, p2: torch.Tensor) -> tuple[torch.Tensor]:
        """Evaluate the dummy signal model."""
        m0, p1, p2 = torch.broadcast_tensors(m0, p1, p2)
        signal = torch.stack(
            (
                1 + p1,
                2 + p2,
                p1 + 1j * p2,
            ),
            dim=0,
        )
        return (m0 * signal,)


def create_small_finetune_module(**kwargs: object) -> FineTuneModule:
    """Create a small fine-tuning module for checkpoint-loading tests."""
    return FineTuneModule(
        signalmodel=DummyScalingSignalModel(),
        acquisition=AcquisitionConfig(
            n_subspace_coefficients=2,
            image_size=8,
            n_readout_samples=8,
            n_coils=2,
            n_compressed_coils=2,
            n_timepoints=2,
            parameter_ranges=((-0.5, 0.5, 4), (-0.5, 0.5, 4)),
        ),
        pinqi=PINQIModelConfig(
            n_iterations=1,
            n_features_parameter_net=(32, 64),
            n_features_image_net=(32, 64),
            nonlinear_solver_batch_size=4,
        ),
        **kwargs,  # type: ignore[arg-type]
    )


def test_csm_refinement_solver_matches_manual_expression() -> None:
    """The low-resolution CSM refinement solver uses the expected normal equations."""
    torch.manual_seed(0)
    alpha = torch.randn(2, 3, 1, 1, 4, 5, dtype=torch.complex64)
    csm_low = torch.randn(2, 4, 1, 2, 3, dtype=torch.complex64)
    coil_rhs = torch.randn(2, 3, 4, 1, 4, 5, dtype=torch.complex64)
    downsampling = mr2.operators.DownSamplingOp(
        dim=(-2, -1),
        domain_shape=(4, 5),
        range_shape=(2, 3),
    )
    regularization_weight = torch.tensor(0.25)
    pinqi = PINQI.__new__(PINQI)
    pinqi.config = PINQIConfig(
        csm_refinement_iterations=(),
        csm_refinement_shape=(2, 3),
        csm_refinement_weight=0.0,
        csm_refinement_cg_iterations=1,
        phase_normalization_shape=(2, 3),
        initial_cg_iterations=1,
        initial_cg_regularization=0.0,
        image_cg_iterations=1,
        image_cg_tolerance=0.0,
        n_parameter_priors=3,
    )
    solver = pinqi.get_csm_refinement_solver(
        downsampling=downsampling,
        subspace_gram=mr2.operators.IdentityOp(),
        regularization_weight=regularization_weight,
    )

    coil_lift = (
        mr2.operators.EinsumOp(
            alpha,
            'batch coeff one z y x, batch coil z y x -> batch coeff coil z y x',
        )
        @ downsampling.H
    )
    operator = coil_lift.H @ mr2.operators.IdentityOp() @ coil_lift + regularization_weight
    (expected_operator_result,) = operator(csm_low)
    (expected_rhs,) = coil_lift.H(coil_rhs)
    expected_rhs = expected_rhs + regularization_weight * csm_low

    actual_operator = solver.operator_factory(alpha, coil_rhs, csm_low)
    (actual_operator_result,) = actual_operator(csm_low)
    (actual_rhs,) = solver.rhs_factory(alpha, coil_rhs, csm_low)

    torch.testing.assert_close(actual_operator_result, expected_operator_result)
    torch.testing.assert_close(actual_rhs, expected_rhs)


def test_finetune_module_loads_pretrained_checkpoint_weights(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fine-tuning checkpoint initialization loads weights without trainer state."""
    monkeypatch.setattr(torch, 'compile', lambda module: module)
    source = create_small_finetune_module()
    with torch.no_grad():
        for index, parameter in enumerate(source.parameters()):
            parameter.fill_(0.01 * (index + 1))

    checkpoint_path = tmp_path / 'pretrain.ckpt'
    torch.save({'state_dict': source.state_dict(), 'epoch': 17, 'global_step': 123}, checkpoint_path)

    target = create_small_finetune_module(pretrained_checkpoint=checkpoint_path)

    for key, expected in source.state_dict().items():
        torch.testing.assert_close(target.state_dict()[key], expected)
    assert target.current_epoch == 0
    assert target.global_step == 0


def test_finetune_module_initializes_ema_from_legacy_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fine-tuning loads checkpoints saved before EMA weights were introduced."""
    monkeypatch.setattr(torch, 'compile', lambda module: module)
    source = create_small_finetune_module()
    with torch.no_grad():
        for parameter in source.pinqi.parameters():
            parameter.fill_(0.25)
    state_dict = {key: value for key, value in source.state_dict().items() if not key.startswith('pinqi_ema.')}
    checkpoint_path = tmp_path / 'legacy_pretrain.ckpt'
    torch.save({'state_dict': state_dict}, checkpoint_path)

    target = create_small_finetune_module(pretrained_checkpoint=checkpoint_path)

    for key, student_value in target.pinqi.state_dict().items():
        torch.testing.assert_close(target.pinqi_ema.state_dict()[key], student_value)


def test_ema_updates_after_configured_optimizer_step(monkeypatch: pytest.MonkeyPatch) -> None:
    """EMA weights incorporate the optimizer update at the configured step."""
    monkeypatch.setattr(torch, 'compile', lambda module: module)
    module = create_small_finetune_module(ema=EMAConfig(decay=0.0, update_interval=4))
    parameter = next(module.pinqi.parameters())
    ema_parameter = next(module.pinqi_ema.parameters())
    with torch.no_grad():
        parameter.fill_(2.0)
        ema_parameter.fill_(1.0)
    module._trainer = SimpleNamespace(global_step=3)
    optimizer = torch.optim.SGD(module.pinqi.parameters(), lr=0.0)

    module.optimizer_step(0, 0, optimizer, lambda: None)

    torch.testing.assert_close(ema_parameter, parameter)


def test_teacher_parameter_loss_uses_mask(monkeypatch: pytest.MonkeyPatch) -> None:
    """Teacher parameter loss ignores voxels outside the mask."""
    monkeypatch.setattr(torch, 'compile', lambda module: module)
    module = create_small_finetune_module()
    prediction = (
        torch.zeros(1, 1, 1, 2, 2, dtype=torch.complex64),
        torch.zeros(1, 1, 1, 2, 2),
        torch.zeros(1, 1, 1, 2, 2),
    )
    target = (
        torch.zeros(1, 1, 1, 2, 2, dtype=torch.complex64),
        torch.zeros(1, 1, 1, 2, 2),
        torch.zeros(1, 1, 1, 2, 2),
    )
    target[1][..., 0, 0] = 2.0
    target[1][..., 1, 1] = 10.0
    mask = torch.tensor([[[True, False], [False, False]]])

    loss = module.teacher_parameter_loss([prediction], target, mask)

    torch.testing.assert_close(loss, torch.tensor(4.0))


def test_supervised_parameter_loss_uses_m0_magnitude(monkeypatch: pytest.MonkeyPatch) -> None:
    """Synthetic M0 supervision ignores CSM-gauge phase."""
    monkeypatch.setattr(torch, 'compile', lambda module: module)
    module = create_small_finetune_module(loss=LossConfig(weights=(1.0,)))
    batch = cast(
        BatchType,
        {
            'm0': torch.ones(1, 2, 2, dtype=torch.complex64),
            't1': torch.ones(1, 2, 2),
            't2': torch.ones(1, 2, 2),
            'mask': torch.tensor([[[True, True], [True, False]]]),
        },
    )
    target_m0, target_t1, target_t2 = module._parameters_from_batch(batch)
    prediction_m0 = -target_m0[:, None, None].clone()
    prediction_m0[..., 1, 1] = 0
    prediction = (prediction_m0, target_t1[:, None, None], target_t2[:, None, None])

    loss, components = module.supervised_parameter_loss([prediction], batch)

    torch.testing.assert_close(components['m0'], torch.tensor(0.0))
    torch.testing.assert_close(loss, torch.tensor(0.0))


def test_teacher_parameter_loss_uses_m0_magnitude(monkeypatch: pytest.MonkeyPatch) -> None:
    """Teacher M0 supervision ignores CSM-gauge phase."""
    monkeypatch.setattr(torch, 'compile', lambda module: module)
    module = create_small_finetune_module()
    prediction = (
        -torch.ones(1, 1, 1, 2, 2, dtype=torch.complex64),
        torch.zeros(1, 1, 1, 2, 2),
        torch.zeros(1, 1, 1, 2, 2),
    )
    target = (
        torch.ones(1, 1, 1, 2, 2, dtype=torch.complex64),
        torch.zeros(1, 1, 1, 2, 2),
        torch.zeros(1, 1, 1, 2, 2),
    )
    mask = torch.ones(1, 2, 2, dtype=torch.bool)

    loss = module.teacher_parameter_loss([prediction], target, mask)

    torch.testing.assert_close(loss, torch.tensor(0.0))


def test_teacher_flip_augmentation_flips_components_independently(monkeypatch: pytest.MonkeyPatch) -> None:
    """Teacher flip augmentation mirrors components independently with conservative support."""
    monkeypatch.setattr(torch, 'compile', lambda module: module)
    module = create_small_finetune_module(teacher_flip_probability=1.0)
    monkeypatch.setattr(module, '_apply_teacher_intensity_augmentation', lambda targets, _mask: targets)
    draws = iter((torch.tensor([0.0]), torch.tensor([[0.0, 1.0, 0.0, 1.0]])))
    monkeypatch.setattr(torch, 'rand', lambda _shape, device=None: next(draws).to(device))
    targets = (
        torch.tensor([[[[[1 + 0j, 2 + 0j]]]]]),
        torch.tensor([[[[[3.0, 4.0]]]]]),
        torch.tensor([[[[[5.0, 6.0]]]]]),
    )
    mask = torch.tensor([[[True, False]]])
    csm = torch.tensor([[[[[7 + 0j, 8 + 0j]]]]])

    augmented_targets, augmented_mask, augmented_csm = module.augment_teacher_batch(targets, mask, csm)

    torch.testing.assert_close(augmented_targets[0], torch.flip(targets[0], dims=(-1,)))
    torch.testing.assert_close(augmented_targets[1], targets[1])
    torch.testing.assert_close(augmented_targets[2], torch.flip(targets[2], dims=(-1,)))
    torch.testing.assert_close(augmented_csm, csm)
    torch.testing.assert_close(augmented_mask, mask & torch.flip(mask, dims=(-1,)))


def test_validation_reports_primary_target_range_and_additional_plotrange_ssim(monkeypatch: pytest.MonkeyPatch) -> None:
    """Primary SSIM uses slice target limits while the extra variant uses plot limits."""
    monkeypatch.setattr(torch, 'compile', lambda module: module)
    module = create_small_finetune_module()
    target = torch.linspace(0.03, 0.08, 64).reshape(1, 1, 1, 8, 8)
    baseline = target + 0.02
    prediction = target + 0.04
    mask = torch.ones(1, 8, 8, dtype=torch.bool)
    display_range = (0.02, 0.15)

    result = module._evaluate_relaxation_time_validation(
        target,
        baseline,
        prediction,
        mask,
        display_range,
        clip_to_target_range=True,
    )

    target_map = target.squeeze(1, 2)[:, None]
    prediction_map = prediction.squeeze(1, 2)[:, None]
    plot_data_range = torch.tensor(display_range[1] - display_range[0])
    target_min = target_map.amin()
    target_max = target_map.amax()
    clipped_prediction = prediction_map.clamp(min=target_min, max=target_max)
    (expected_plot_range,) = mr2.operators.functionals.SSIM(
        target_map.clamp(*display_range), mask[:, None], data_range=plot_data_range
    )(clipped_prediction.clamp(*display_range))
    (expected_target_range,) = mr2.operators.functionals.SSIM(
        target_map, mask[:, None], data_range=(target_max - target_min).reshape(1, 1, 1, 1)
    )(clipped_prediction)

    torch.testing.assert_close(result.metrics.ssim, expected_target_range)
    torch.testing.assert_close(result.metrics.ssim_plotrange, expected_plot_range)
    assert not torch.isclose(result.metrics.ssim, result.metrics.ssim_plotrange)


def test_input_normalization_uses_coefficient_norm_percentile() -> None:
    """Coefficient-space input normalization uses the robust voxelwise coefficient norm."""
    signal = torch.tensor(
        [
            [
                [[[[1.0 + 0j, 2.0 + 0j]]]],
                [[[[3.0 + 0j, 4.0 + 0j]]]],
            ]
        ],
        dtype=torch.complex64,
    )
    scale = PINQI.estimate_input_scale(signal)
    coefficient_norm = torch.linalg.vector_norm(signal, dim=1).reshape(1, -1)
    expected_scale = torch.quantile(coefficient_norm, 0.95, dim=1)
    torch.testing.assert_close(scale, expected_scale)


def test_project_parameters_clamps_to_model_support() -> None:
    """PINQI projection keeps DDM outputs inside configured support."""
    pinqi = PINQI.__new__(PINQI)
    torch.nn.Module.__init__(pinqi)
    pinqi.parameter_ranges = ((-0.5, 0.5, 4), (-0.25, 0.75, 4))
    parameters = (
        torch.tensor([3.0 - 4.0j, 0.25 + 0.5j]),
        torch.tensor([-1.0, 0.25]),
        torch.tensor([0.5, 1.0]),
    )

    projected = pinqi.project_parameters(parameters)

    torch.testing.assert_close(projected[0].real, torch.tensor([3.0, 0.25]))
    torch.testing.assert_close(projected[0].imag, torch.tensor([-4.0, 0.5]))
    torch.testing.assert_close(projected[1], torch.tensor([-0.5, 0.25]))
    torch.testing.assert_close(projected[2], torch.tensor([0.5, 0.75]))


@pytest.mark.parametrize('parameter_prior', ['map', 'image'])
def test_pinqi_supports_map_and_image_parameter_priors(monkeypatch: pytest.MonkeyPatch, parameter_prior: str) -> None:
    """PINQI supports both priors with spatial and per-mode regularization starting at 1.0x."""
    monkeypatch.setattr(torch, 'compile', lambda module: module)
    with torch._dynamo.config.patch(disable=True):
        _run_pinqi_prior_check(parameter_prior)


def _run_pinqi_prior_check(parameter_prior: str) -> None:
    torch.manual_seed(0)
    ranges = ((-0.5, 0.5, 4), (-0.5, 0.5, 4))
    signalmodel = SubspaceLookup(
        signalmodel=DummyScalingSignalModel(),
        n_subspace_coefficients=2,
        parameter_transform=LogRelaxationTransform(((0.1, 4.0), (0.01, 2.5))),
        parameter_ranges=ranges,
        n_timepoints=3,
    )
    pinqi = PINQI(
        signalmodel=signalmodel,
        n_subspace_coefficients=2,
        n_iterations=2,
        n_features_parameter_net=(16, 32),
        n_features_image_net=(16, 32),
        parameter_ranges=ranges,
        parameter_prior=cast(Literal['image', 'map'], parameter_prior),
        spatial_regularization=True,
        per_mode_regularization=True,
        cross_mode_attention=parameter_prior == 'map',
        initial_cg_iterations=2,
        image_cg_iterations=2,
        nonlinear_solver_batch_size=16,
        phase_normalize_inputs=False,
        normalize_inputs=False,
    )
    image = torch.randn(1, 2, 1, 1, 8, 8, dtype=torch.complex64)
    previous = (
        torch.ones(1, 1, 1, 8, 8, dtype=torch.complex64),
        torch.zeros(1, 1, 1, 8, 8),
        torch.zeros(1, 1, 1, 8, 8),
    )
    _img_reg, img_weight = pinqi.get_image_reg(image, 0)
    _param_reg, param_weight = pinqi.get_parameter_reg(image, previous, 0)
    assert img_weight is not None and param_weight is not None
    torch.testing.assert_close(img_weight, torch.ones_like(img_weight))
    torch.testing.assert_close(param_weight, torch.ones_like(param_weight))

    coil_rhs = torch.randn(1, 2, 2, 1, 8, 8, dtype=torch.complex64)
    csm = torch.ones(1, 2, 1, 8, 8, dtype=torch.complex64) / (2.0**0.5)
    images, parameters, _csm = pinqi(coil_rhs, csm, mr2.operators.IdentityOp())
    assert len(images) == 3
    assert len(parameters) == 2
    assert pinqi.mode_lambdas_raw is not None
    assert pinqi.mode_lambdas_raw.shape == (2, 2, 2)
    loss = torch.stack([p.abs().mean() for p in parameters[-1]]).sum()
    loss.backward()
    assert pinqi.mode_lambdas_raw.grad is not None
    assert torch.isfinite(pinqi.mode_lambdas_raw.grad).all()


def test_mode_lambdas_use_scalar_optimizer_group(monkeypatch: pytest.MonkeyPatch) -> None:
    """Per-mode weights land in the scalar optimizer group with zero weight decay."""
    monkeypatch.setattr(torch, 'compile', lambda module: module)
    module = FineTuneModule(
        signalmodel=DummyScalingSignalModel(),
        acquisition=AcquisitionConfig(
            n_subspace_coefficients=2,
            image_size=8,
            n_readout_samples=8,
            n_coils=2,
            n_compressed_coils=2,
            n_timepoints=2,
            parameter_ranges=((-0.5, 0.5, 4), (-0.5, 0.5, 4)),
        ),
        pinqi=PINQIModelConfig(
            n_iterations=1,
            n_features_parameter_net=(16, 32),
            n_features_image_net=(16, 32),
            nonlinear_solver_batch_size=4,
            per_mode_regularization=True,
        ),
    )
    module._trainer = cast(Any, SimpleNamespace(estimated_stepping_batches=100))
    opt_cfg = module.configure_optimizers()
    scalar_group = opt_cfg['optimizer'].param_groups[1]
    assert module.pinqi.mode_lambdas_raw is not None
    assert any(p is module.pinqi.mode_lambdas_raw for p in scalar_group['params'])
    assert scalar_group['weight_decay'] == 0.0


def test_reconstruct_full_kspace_caches_fixed_inputs_and_baseline(monkeypatch: pytest.MonkeyPatch) -> None:
    """Validation caching reuses RHS, CSM, and baseline across epochs and skips caching when cache_key is None."""
    monkeypatch.setattr(torch, 'compile', lambda module: module)
    module = create_small_finetune_module()
    coil_rhs = torch.randn(1, 2, 2, 1, 8, 8, dtype=torch.complex64)
    csm = torch.ones(1, 2, 1, 8, 8, dtype=torch.complex64)
    base_params = (
        torch.ones(1, 1, 1, 8, 8, dtype=torch.complex64),
        torch.zeros(1, 1, 1, 8, 8),
        torch.zeros(1, 1, 1, 8, 8),
    )
    pred_params = (
        2 * torch.ones(1, 1, 1, 8, 8, dtype=torch.complex64),
        0.1 * torch.ones(1, 1, 1, 8, 8),
        -0.1 * torch.ones(1, 1, 1, 8, 8),
    )
    calls = {'fixed': 0, 'forward': 0}

    def fake_fixed(_kspace: torch.Tensor) -> tuple[torch.Tensor, ...]:
        calls['fixed'] += 1
        return (coil_rhs, csm, *base_params)

    def fake_forward(
        *_args: object, **_kwargs: object
    ) -> tuple[list[torch.Tensor], list[tuple[torch.Tensor, ...]], torch.Tensor]:
        calls['forward'] += 1
        return [], [pred_params], csm

    monkeypatch.setattr(module, '_fixed_full_kspace_inputs', fake_fixed)
    monkeypatch.setattr(module, 'forward', fake_forward)

    kspace = torch.zeros(1, 2, 2, 1, 8, dtype=torch.complex64)
    module.reconstruct_full_kspace(kspace)
    assert not module._val_cache
    p1, b1 = module.reconstruct_full_kspace(kspace, cache_key=(0, 0))
    p2, b2 = module.reconstruct_full_kspace(kspace, cache_key=(0, 0))

    assert calls == {'fixed': 2, 'forward': 3}
    for a, b in zip(b1, b2, strict=True):
        torch.testing.assert_close(a, b)
    for a, b in zip(p1, p2, strict=True):
        torch.testing.assert_close(a, b)
    module.teardown('fit')
    assert not module._val_cache


def test_initial_match_matches_normalized_dot_product(monkeypatch: pytest.MonkeyPatch) -> None:
    """Simplified PINQI._initial_match matches brute-force normalized dictionary lookup."""
    monkeypatch.setattr(torch, 'compile', lambda module: module)
    module = create_small_finetune_module()
    pinqi = module.pinqi
    ddm = pinqi.nonlinear_solver
    torch.manual_seed(0)
    image = torch.randn(1, ddm.y.shape[0], 1, 1, 4, 4, dtype=torch.complex64)

    params, fitted = pinqi._initial_match(image)

    flat = image.swapaxes(0, 1).flatten(1).mT
    scores = (flat @ ddm.y.conj()).abs()
    expected_idx = scores.argmax(dim=1)
    expected_atom = ddm.y[:, expected_idx].mT
    expected_m0 = ((expected_atom.conj() * flat).sum(1) / ddm.norm_y[expected_idx]).reshape(1, 1, 1, 4, 4)
    torch.testing.assert_close(params[0], expected_m0)
    for param, grid in zip(params[1:], ddm.x, strict=True):
        torch.testing.assert_close(param, grid[expected_idx].reshape(1, 1, 1, 4, 4))
    assert fitted.shape == image.shape


def test_modl_unet_denoiser_forward() -> None:
    """SubspaceMoDL with denoiser='unet' runs the per-coefficient U-Net and preserves shape."""
    import sys
    from pathlib import Path

    modl_dir = str(Path(__file__).resolve().parents[1] / 'experiments' / 'delics_comparators' / 'modl')
    if modl_dir not in sys.path:
        sys.path.insert(0, modl_dir)
    from subspace_modl import SubspaceMoDL

    model = SubspaceMoDL(
        n_channels=4,
        n_iterations=2,
        cg_iterations=2,
        denoiser='unet',
        unet_features=(8, 16),
    )
    adjoint = torch.randn(1, 2, 1, 1, 16, 16, dtype=torch.complex64)
    identity = mr2.operators.IdentityOp()
    out = model(adjoint, identity)
    assert out.shape == adjoint.shape
    assert torch.isfinite(torch.view_as_real(out)).all()


def test_modl_unet_cascade_image_and_parameter_loss(monkeypatch: pytest.MonkeyPatch) -> None:
    """Decoupled MoDL->UNet cascade computes both image and parameter losses and trains both nets."""
    from pinqi_mrf.supervised import SupervisedModule

    monkeypatch.setattr(torch, 'compile', lambda module: module)
    with torch._dynamo.config.patch(disable=True):
        module = SupervisedModule(
            acquisition=AcquisitionConfig(
                n_subspace_coefficients=2,
                image_size=8,
                n_readout_samples=8,
                n_coils=2,
                n_compressed_coils=2,
                n_timepoints=3,
                relaxation_bounds=((0.1, 4.0), (0.01, 2.5)),
                parameter_ranges=((-0.5, 0.5, 4), (-0.5, 0.5, 4)),
                weight_scaling=False,
            ),
            pinqi=PINQIModelConfig(
                parameter_prior='image',
                use_image_net=True,
                use_parameter_net=True,
                use_dictionary_match=False,
                use_signal_feedback=False,
                spatial_regularization=True,
                per_mode_regularization=True,
                n_iterations=2,
                n_features_image_net=(8, 16),
                n_features_parameter_net=(8, 16),
                initial_cg_iterations=2,
                image_cg_iterations=2,
                nonlinear_solver_batch_size=16,
                phase_normalize_inputs=False,
                normalize_inputs=True,
            ),
            loss=LossConfig(weights=(1.0,), relaxation_loss='log_l1', l1_weight=0.0, image_loss_weight=1.0),
            signalmodel=DummyScalingSignalModel(),
        )
        module.subspace_gram = cast(Any, mr2.operators.IdentityOp())
        module.subspace_gram_scale = None
        logged: dict[str, torch.Tensor] = {}
        monkeypatch.setattr(module, 'log', lambda name, value, **_kw: logged.__setitem__(name, value))
        torch.manual_seed(0)
        rhs = torch.randn(1, 2, 2, 1, 8, 8, dtype=torch.complex64)
        csm = torch.ones(1, 2, 1, 8, 8, dtype=torch.complex64) / (2.0**0.5)
        batch = {
            'delics_rhs': rhs,
            'delics': {
                'csm': csm,
                'm0': torch.ones(1, 8, 8, dtype=torch.complex64),
                't1': torch.full((1, 8, 8), 1.0),
                't2': torch.full((1, 8, 8), 0.1),
                'mask': torch.ones(1, 8, 8, dtype=torch.bool),
                'target_image': torch.randn(1, 2, 1, 1, 8, 8, dtype=torch.complex64),
            },
        }
        loss = module.training_step(cast(Any, batch), 0)
        assert torch.isfinite(loss)
        assert 'train/delics_loss' in logged and 'train/image_loss' in logged
        loss.backward()
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in module.pinqi.image_net.parameters())
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in module.pinqi.parameter_net.parameters())
