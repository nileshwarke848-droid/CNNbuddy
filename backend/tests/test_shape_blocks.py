"""The 2026 block batch: shape-changing, attention, normalization and noise blocks.

Twelve new blocks, each of which has to agree in five places at once: the shape
simulator (what the canvas shows), the parameter guard (what training allows),
the two code exporters (what the user downloads), the shared-training validator
and the spreadsheet planner (what a table model politely refuses).

Everything here is pure Python — PyTorch is not installed in CI.
"""
import pytest

from app import export
from app.lan_training import validate_job_config
from app.model_limits import (PICTURE_ONLY_LAYERS, TABLE_FRIENDLY_LAYERS, count_table_parameters,
                              estimate_model_parameters, plan_table_model)
from app.shapes import final_linear_size, simulate_shapes

CONV16 = {"type": "conv2d", "label": "Conv2D", "params": {"filters": 16, "kernel": 3, "stride": 1, "padding": 1}}
GAP = {"type": "gap", "label": "Global Avg Pool", "params": {}}
FLAT = {"type": "flatten", "label": "Flatten", "params": {}}
DENSE10 = {"type": "dense", "label": "Dense", "params": {"units": 10}}

PAD = {"type": "pad", "label": "Pad", "params": {"size": 1, "kind": "reflect"}}
UP = {"type": "upsample", "label": "Resize", "params": {"scale": 2, "mode": "bilinear"}}
CONVT = {"type": "convtranspose", "label": "Upsample Conv", "params": {"filters": 8, "kernel": 4, "stride": 2, "padding": 1}}
SHUFFLE = {"type": "pixelshuffle", "label": "Pixel Shuffle", "params": {"scale": 2}}
APOOL = {"type": "adaptivepool", "label": "Pool to size", "params": {"size": 4, "kind": "avg"}}
GMAX = {"type": "globalmaxpool", "label": "Global Max Pool", "params": {}}
GNORM = {"type": "groupnorm", "label": "GroupNorm", "params": {"groups": 4}}
BOTTLE = {"type": "bottleneck", "label": "Bottleneck", "params": {"filters": 8, "stride": 1}}
INVRES = {"type": "invertedresidual", "label": "Inverted Residual", "params": {"filters": 16, "stride": 1, "expand": 4}}
SPATIAL = {"type": "spatialattention", "label": "Spatial Attention", "params": {"kernel": 7}}
ADROP = {"type": "alphadropout", "label": "Alpha Dropout", "params": {"rate": 0.2}}
NOISE = {"type": "gaussnoise", "label": "Noise", "params": {"std": 0.05}}


def shapes(layers, channels=3, size=32):
    return simulate_shapes(layers, in_channels=channels, input_size=size)


# ------------------------------------------------------------------ shapes ---

def test_pad_grows_the_picture_by_the_border_on_every_side():
    steps = shapes([PAD, CONV16])
    assert steps[0]["outShape"] == "34×34×3"
    # a 3×3 conv with padding=1 gives the border straight back
    assert steps[1]["outShape"] == "34×34×16"


def test_resize_multiplies_the_picture_and_learns_nothing():
    steps = shapes([CONV16, UP])
    assert steps[1]["outShape"] == "64×64×16"
    half = shapes([CONV16, {"type": "upsample", "label": "Resize", "params": {"scale": 0.5, "mode": "bilinear"}}])
    assert half[1]["outShape"] == "16×16×16"


def test_upsample_conv_uses_the_transpose_convolution_formula():
    steps = shapes([CONV16, CONVT])
    assert steps[1]["outShape"] == "64×64×8"          # (32-1)*2 - 2*1 + 4
    tight = shapes([CONV16, {"type": "convtranspose", "label": "Upsample Conv",
                             "params": {"filters": 4, "kernel": 3, "stride": 2, "padding": 0}}])
    assert tight[1]["outShape"] == "65×65×4"          # (32-1)*2 - 0 + 3


def test_pixel_shuffle_turns_channels_into_pixels():
    steps = shapes([CONV16, SHUFFLE])
    assert steps[1]["outShape"] == "64×64×4"          # 16 channels / (2*2)


def test_pixel_shuffle_says_so_when_the_channels_do_not_divide():
    conv6 = {"type": "conv2d", "label": "Conv2D", "params": {"filters": 6, "kernel": 3, "stride": 1, "padding": 1}}
    steps = shapes([conv6, SHUFFLE])
    assert steps[1]["outShape"] == "needs a divisible channel count"
    # the shape is left alone rather than invented, so nothing downstream lies
    assert steps[1]["inShape"] == "32×32×6"


def test_pool_to_size_lands_on_exactly_the_size_asked_for():
    steps = shapes([CONV16, APOOL])
    assert steps[1]["outShape"] == "4×4×16"
    strongest = shapes([CONV16, {"type": "adaptivepool", "label": "Pool to size", "params": {"size": 7, "kind": "max"}}])
    assert strongest[1]["outShape"] == "7×7×16"


def test_global_max_pool_leaves_one_number_per_feature_map():
    steps = shapes([CONV16, GMAX, DENSE10])
    assert steps[1]["outShape"] == "1×1×16"
    assert steps[2]["inShape"] == "16"
    assert final_linear_size([CONV16, GMAX, DENSE10], in_channels=3, input_size=32) == 10


def test_bottleneck_widens_four_times_over():
    steps = shapes([CONV16, BOTTLE])
    assert steps[1]["outShape"] == "32×32×32"         # 8 filters * 4
    halving = shapes([CONV16, {"type": "bottleneck", "label": "Bottleneck", "params": {"filters": 8, "stride": 2}}])
    assert halving[1]["outShape"] == "16×16×32"


def test_inverted_residual_comes_out_at_the_width_you_asked_for():
    steps = shapes([CONV16, INVRES])
    assert steps[1]["outShape"] == "32×32×16"


def test_attention_normalization_and_noise_blocks_leave_the_shape_alone():
    steps = shapes([CONV16, SPATIAL, GNORM, ADROP, NOISE])
    for step in steps[1:]:
        assert step["inShape"] == step["outShape"] == "32×32×16"


def test_groupnorm_after_a_flatten_reports_the_list_not_a_grid():
    steps = shapes([CONV16, FLAT, GNORM, DENSE10])
    assert steps[1]["outShape"] == "16384"            # 32 × 32 × 16, unrolled
    assert steps[2]["inShape"] == steps[2]["outShape"] == "16384"


def test_new_picture_blocks_below_a_flatten_are_reported_not_invented():
    steps = shapes([CONV16, FLAT, PAD, UP, APOOL, GMAX, SPATIAL, DENSE10])
    for step in steps[2:7]:
        assert step["inShape"] == step["outShape"] == "16384"
    assert steps[7]["inShape"] == "16384"


# ------------------------------------------------------- parameter counting ---

def test_new_blocks_with_weights_are_counted():
    base = estimate_model_parameters([CONV16, GAP, DENSE10], num_classes=10, in_channels=3, input_size=32)
    for block in (CONVT, BOTTLE, INVRES, SPATIAL, GNORM):
        with_block = estimate_model_parameters([CONV16, block, GAP, DENSE10], num_classes=10,
                                               in_channels=3, input_size=32)
        assert with_block > base, block["type"]


def test_blocks_that_learn_nothing_add_no_parameters():
    base = estimate_model_parameters([CONV16, GAP, DENSE10], num_classes=10, in_channels=3, input_size=32)
    for block in (PAD, UP, APOOL, GMAX, ADROP, NOISE):
        same = estimate_model_parameters([CONV16, block, GAP, DENSE10], num_classes=10,
                                         in_channels=3, input_size=32)
        assert same == base, block["type"]


def test_pixel_shuffle_learns_nothing_but_does_shrink_the_head():
    # 16 channels become 4, so a Dense after a global pool needs four times fewer inputs
    base = estimate_model_parameters([CONV16, GAP, DENSE10], num_classes=10, in_channels=3, input_size=32)
    shuffled = estimate_model_parameters([CONV16, SHUFFLE, GAP, DENSE10], num_classes=10,
                                         in_channels=3, input_size=32)
    assert shuffled == base - 12 * 10                 # 16 channels down to 4, 10 outputs


def test_a_wider_bottleneck_really_is_bigger():
    narrow = estimate_model_parameters([CONV16, BOTTLE, GAP, DENSE10], num_classes=10, in_channels=3, input_size=32)
    wide = estimate_model_parameters(
        [CONV16, {"type": "bottleneck", "label": "Bottleneck", "params": {"filters": 32, "stride": 1}}, GAP, DENSE10],
        num_classes=10, in_channels=3, input_size=32)
    assert wide > narrow * 4


def test_spatial_attention_costs_one_kernel_and_a_bias():
    tiny = estimate_model_parameters([CONV16, {"type": "spatialattention", "label": "Spatial Attention",
                                               "params": {"kernel": 3}}, GAP, DENSE10],
                                     num_classes=10, in_channels=3, input_size=32)
    big = estimate_model_parameters([CONV16, SPATIAL, GAP, DENSE10], num_classes=10, in_channels=3, input_size=32)
    assert big - tiny == (2 * 7 * 7 + 1) - (2 * 3 * 3 + 1)


# ------------------------------------------------------------- table models ---

def test_every_new_picture_block_is_on_the_picture_only_list():
    for block in (PAD, UP, CONVT, SHUFFLE, APOOL, GMAX, BOTTLE, INVRES, SPATIAL):
        assert block["type"] in PICTURE_ONLY_LAYERS


def test_the_table_friendly_new_blocks_are_listed():
    assert set(TABLE_FRIENDLY_LAYERS) == {"groupnorm", "alphadropout", "gaussnoise"}


def test_spreadsheet_models_skip_the_new_picture_blocks_and_say_why():
    plan = plan_table_model([CONV16, PAD, SPATIAL, GMAX, APOOL, BOTTLE, DENSE10], in_features=6, outputs=3)
    assert plan["skipped"], "the skipped blocks must be named, not quietly dropped"
    joined = " | ".join(plan["skipped"]).lower()
    for name in ("conv2d", "pad", "spatial attention", "global max pool", "pool to size", "bottleneck"):
        assert name in joined, name
    for entry in plan["skipped"]:
        assert "picture pixels" in entry


def test_groupnorm_becomes_layer_norm_on_a_list_of_numbers():
    plan = plan_table_model([GNORM, DENSE10], in_features=6, outputs=3)
    kinds = [step["op"] for step in plan["steps"]]
    assert "layernorm" in kinds
    assert not plan["skipped"]


def test_alpha_dropout_and_noise_survive_into_a_spreadsheet_model():
    plan = plan_table_model([ADROP, NOISE, DENSE10], in_features=6, outputs=3)
    ops = [step["op"] for step in plan["steps"]]
    assert "alphadropout" in ops
    assert "noise" in ops
    noise = next(step for step in plan["steps"] if step["op"] == "noise")
    assert noise["std"] == pytest.approx(0.05)


def test_table_parameter_count_includes_the_normalizers():
    plan = plan_table_model([GNORM, ADROP, DENSE10], in_features=6, outputs=3)
    assert count_table_parameters(plan["steps"]) == plan["parameters"]
    plain = plan_table_model([ADROP, DENSE10], in_features=6, outputs=3)
    assert plan["parameters"] > plain["parameters"]


# ----------------------------------------------------------------- exporters ---

def test_pytorch_export_emits_a_class_for_each_branching_block():
    code = export.export_pytorch_code([CONV16, SPATIAL, BOTTLE, INVRES, NOISE, GAP, DENSE10], "cifar10")
    for needle in ("class SpatialAttention(nn.Module)", "class Bottleneck(nn.Module)",
                   "class InvertedResidual(nn.Module)", "class GaussianNoise(nn.Module)"):
        assert needle in code


def test_pytorch_export_emits_the_shape_blocks_as_plain_layers():
    code = export.export_pytorch_code([PAD, CONV16, GNORM, APOOL, CONVT, SHUFFLE, ADROP, GMAX, DENSE10], "cifar10")
    for needle in ("nn.ReflectionPad2d(1)", "nn.GroupNorm(4, 16)", "nn.AdaptiveAvgPool2d(4)",
                   "nn.ConvTranspose2d(16, 8, 4, stride=2, padding=1)", "nn.PixelShuffle(2)",
                   "nn.AlphaDropout(0.2)", "nn.AdaptiveMaxPool2d(1)", "nn.Linear(2, 10)"):
        assert needle in code, needle


def test_pytorch_export_leaves_unused_classes_out():
    code = export.export_pytorch_code([CONV16, GAP, DENSE10], "cifar10")
    for absent in ("class SpatialAttention", "class Bottleneck", "class InvertedResidual",
                   "class GaussianNoise", "class SEBlock", "class ResidualBlock"):
        assert absent not in code


def test_keras_export_supports_the_sequential_shape_blocks():
    zero_pad = {"type": "pad", "label": "Pad", "params": {"size": 1, "kind": "zero"}}
    code = export.export_keras_code([zero_pad, CONV16, GNORM, CONVT, ADROP, GMAX, DENSE10], "cifar10")
    for needle in ("layers.ZeroPadding2D(1)", "layers.GroupNormalization(groups=4)",
                   "layers.Conv2DTranspose(8, 4, strides=2, padding='same')",
                   "layers.AlphaDropout(0.2)", "layers.GlobalMaxPooling2D()"):
        assert needle in code, needle


def test_keras_export_refuses_every_branching_block_by_name():
    for block, needle in ((BOTTLE, "Bottleneck"), (INVRES, "Inverted Residual"), (SPATIAL, "Spatial Attention")):
        with pytest.raises(export.KerasUnsupportedError, match=needle):
            export.export_keras_code([CONV16, block, GAP, DENSE10], "cifar10")


def test_keras_export_refuses_the_shape_blocks_it_cannot_express():
    reflect = {"type": "pad", "label": "Pad", "params": {"size": 1, "kind": "reflect"}}
    with pytest.raises(export.KerasUnsupportedError, match="Reflect padding"):
        export.export_keras_code([reflect, CONV16, GAP, DENSE10], "cifar10")
    with pytest.raises(export.KerasUnsupportedError, match="Pixel Shuffle"):
        export.export_keras_code([CONV16, SHUFFLE, GMAX, DENSE10], "cifar10")
    with pytest.raises(export.KerasUnsupportedError, match="Pool-to-size"):
        export.export_keras_code([CONV16, APOOL, GAP, DENSE10], "cifar10")
    # an Upsample Conv whose padding lands between Keras' two options
    awkward = {"type": "convtranspose", "label": "Upsample Conv", "params": {"filters": 8, "kernel": 3, "stride": 2, "padding": 1}}
    with pytest.raises(export.KerasUnsupportedError, match="between Keras"):
        export.export_keras_code([CONV16, awkward, GMAX, DENSE10], "cifar10")


def test_keras_export_accepts_an_upsample_conv_that_matches_its_padding_rule():
    clean = {"type": "convtranspose", "label": "Upsample Conv", "params": {"filters": 8, "kernel": 4, "stride": 2, "padding": 1}}
    code = export.export_keras_code([CONV16, clean, GMAX, DENSE10], "cifar10")
    assert "layers.Conv2DTranspose(8, 4, strides=2, padding='same')" in code


def test_exporters_refuse_a_new_picture_block_after_a_flatten():
    for block in (PAD, UP, APOOL, GMAX, SPATIAL, BOTTLE):
        with pytest.raises(ValueError, match="Flatten"):
            export.export_pytorch_code([CONV16, FLAT, block, DENSE10], "cifar10")
        with pytest.raises(ValueError, match="Flatten"):
            export.export_keras_code([CONV16, FLAT, block, DENSE10], "cifar10")


# ----------------------------------------------------------- shared training ---

def test_shared_training_accepts_the_new_blocks():
    job = validate_job_config({"dataset": "cifar10", "layers": [CONV16, PAD, GNORM, SPATIAL, APOOL, GMAX, DENSE10]})
    kinds = [layer["type"] for layer in job["layers"]]
    assert kinds == ["conv2d", "pad", "groupnorm", "spatialattention", "adaptivepool", "globalmaxpool", "dense"]
    assert job["estimatedParameters"] > 0


def test_shared_training_accepts_the_bigger_blocks_within_its_limits():
    job = validate_job_config({"dataset": "cifar10", "layers": [CONV16, BOTTLE, INVRES, CONVT, UP, ADROP, NOISE, GAP, DENSE10]})
    assert job["estimatedParameters"] > 0


def test_shared_training_refuses_settings_outside_its_limits():
    with pytest.raises(ValueError, match="Padding must be 1-8"):
        validate_job_config({"dataset": "cifar10", "layers": [{"type": "pad", "label": "Pad", "params": {"size": 40, "kind": "zero"}}]})
    with pytest.raises(ValueError, match="odd kernel size"):
        validate_job_config({"dataset": "cifar10", "layers": [CONV16, {"type": "spatialattention", "label": "SA", "params": {"kernel": 8}}]})
    with pytest.raises(ValueError, match="divides the channels exactly"):
        validate_job_config({"dataset": "cifar10", "layers": [CONV16, {"type": "groupnorm", "label": "GN", "params": {"groups": 5}}]})
    with pytest.raises(ValueError, match="divisible by scale squared"):
        validate_job_config({"dataset": "cifar10", "layers": [{"type": "conv2d", "label": "Conv2D", "params": {"filters": 6, "kernel": 3, "stride": 1, "padding": 1}}, SHUFFLE]})
    with pytest.raises(ValueError, match="Noise strength"):
        validate_job_config({"dataset": "cifar10", "layers": [{"type": "gaussnoise", "label": "Noise", "params": {"std": 4}}]})


def test_shared_training_refuses_a_picture_block_after_the_answer_layer():
    with pytest.raises(ValueError, match="cannot come after"):
        validate_job_config({"dataset": "cifar10", "layers": [CONV16, FLAT, DENSE10, SPATIAL]})
