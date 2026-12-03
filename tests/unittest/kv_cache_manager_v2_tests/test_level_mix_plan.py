# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Level plan of kv_cache_config.level_mix: levels, transfer matrix, routes, start-up errors.

Pure Python: no manager is built and no GPU is used.
"""

from types import SimpleNamespace

import pytest

from tensorrt_llm._torch.pyexecutor.kv_cache import level_mix as lm

pytestmark = pytest.mark.cpu_only

GIB = 1 << 30
GPU = {"gpu": 60 * GIB}
GPU_HOST = {**GPU, "host": 100 * GIB}
GPU_HOST_DISK = {**GPU_HOST, "disk": 400 * GIB}
HARDWARE_SETS = {"gpu": GPU, "gpu+host": GPU_HOST, "gpu+host+disk": GPU_HOST_DISK}

# A model like GLM-5.2: one format attention can read on the GPU, plus today's cold-page blob.
READABLE = lm.LowFormat("fp8rope", frozenset({"convert"}))
COLD_ONLY = lm.LowFormat("cold_page_nvfp4")
MODEL = lm.ModelDeclaration(
    manager_name="DSACacheManagerV2",
    low_formats=(READABLE, COLD_ONLY),
    life_cycles=(lm.LifeCycle("attention", (lm.Layer(True), lm.Layer(True))),),
)
SIX_LEVELS = ("gpu.hi", "gpu.lo", "host.hi", "host.lo", "disk.hi", "disk.lo")


def make_plan(mode, quota=GPU_HOST_DISK, model=MODEL, **settings):
    if mode == "policy":
        settings.setdefault("policy", "first_last_n")
    return lm.build_level_plan(
        lm.LevelMixSettings(mode, **settings), group_quota=quota, model=model
    )


def routes(plan):
    """Pressure order by name: {level: [destinations]}; an empty list means "dropped"."""
    return {
        name: [plan.names[dst] for dst in plan.pressure_order[level]]
        for level, name in enumerate(plan.names)
    }


def error_of(call, error=ValueError):
    with pytest.raises(error) as caught:
        call()
    return str(caught.value)


# ---------------------------------------------------------------------------------------------
# Levels
# ---------------------------------------------------------------------------------------------

LEVELS_PER_MODE = {
    "offload": {
        "gpu": ["gpu.hi"],
        "gpu+host": ["gpu.hi", "host.hi"],
        "gpu+host+disk": ["gpu.hi", "host.hi", "disk.hi"],
    },
    "cold_page": {
        "gpu": ["gpu.hi"],
        "gpu+host": ["gpu.hi", "host.lo"],
        "gpu+host+disk": ["gpu.hi", "host.lo", "disk.lo"],
    },
    "no_requant_cold_page": {
        "gpu": ["gpu.hi", "gpu.lo"],
        "gpu+host": ["gpu.hi", "gpu.lo", "host.lo"],
        "gpu+host+disk": ["gpu.hi", "gpu.lo", "host.lo", "disk.lo"],
    },
    "first_last_n": {
        "gpu": ["gpu.hi", "gpu.lo"],
        "gpu+host": ["gpu.hi", "gpu.lo", "host.hi", "host.lo"],
        "gpu+host+disk": list(SIX_LEVELS),
    },
    "policy": {
        "gpu": ["gpu.hi", "gpu.lo"],
        "gpu+host": ["gpu.hi", "gpu.lo", "host.hi", "host.lo"],
        "gpu+host+disk": list(SIX_LEVELS),
    },
}


@pytest.mark.parametrize("mode", list(LEVELS_PER_MODE))
@pytest.mark.parametrize("hardware", list(HARDWARE_SETS))
def test_levels_per_mode(mode, hardware):
    plan = make_plan(mode, HARDWARE_SETS[hardware])
    expected = LEVELS_PER_MODE[mode][hardware]

    assert list(plan.names) == expected
    assert plan.names[0] == "gpu.hi"
    # The name-to-index mapping is contiguous from 0.
    assert [plan.index(name) for name in expected] == list(range(len(expected)))
    for spec in plan.levels:
        assert spec.name == f"{spec.hardware.value}.{spec.precision.value}"
        assert spec.quota > 0
        assert spec.readable == (spec.hardware is lm.Hardware.GPU)
    for name in set(SIX_LEVELS) - set(expected):
        assert plan.index(name) is None and not plan.has(name)
    has_low = any(name.endswith(".lo") for name in expected)
    assert plan.uses_level_table == has_low
    assert (plan.low_format is not None) == has_low


def test_quota_split():
    plan = make_plan("first_last_n")  # 0.7 on every hardware
    for hardware, total in zip(lm.HARDWARE_ORDER, (60, 100, 400)):
        hi, lo = (plan.levels[level].quota for level in plan.group(hardware))
        assert hi + lo == total * GIB
    assert plan.spec("gpu.hi").quota == 18 * GIB
    assert plan.spec("gpu.lo").quota == 42 * GIB
    assert lm.split_group_quota(60 * GIB, 0.7) == (18 * GIB, 42 * GIB)
    assert lm.split_group_quota(1000, 0.0) == (1000, 0)
    assert lm.split_group_quota(1000, 1.0) == (0, 1000)


def test_mode_presets():
    def resolved(mode, **settings):
        return lm.resolve_settings(lm.LevelMixSettings(mode, **settings))

    gpu, host, disk = lm.HARDWARE_ORDER
    assert resolved("offload").lo_fraction == {gpu: 0.0, host: 0.0, disk: 0.0}
    assert resolved("cold_page").lo_fraction == {gpu: 0.0, host: 1.0, disk: 1.0}
    assert resolved("no_requant_cold_page").lo_fraction == {gpu: 0.7, host: 1.0, disk: 1.0}
    assert resolved("first_last_n").lo_fraction == {gpu: 0.7, host: 0.7, disk: 0.7}
    assert resolved("first_last_n").policy == "first_last_n"
    assert resolved("offload").policy == "none"
    assert resolved("policy", policy="least_recently_selected").policy == "least_recently_selected"

    # A page keeps its precision when it leaves the GPU, so the colder hardware follows the warmer.
    follows = resolved("first_last_n", lo_fraction={"gpu": 0.5})
    assert follows.lo_fraction == {gpu: 0.5, host: 0.5, disk: 0.5}
    mixed = resolved("policy", policy="first_last_n", lo_fraction={"host": 0.25})
    assert mixed.lo_fraction == {gpu: 0.7, host: 0.25, disk: 0.25}
    # An explicit value wins over the preset; a value equal to a fixed preset is accepted.
    assert resolved("no_requant_cold_page", lo_fraction={"gpu": 0.4}).lo_fraction[gpu] == 0.4
    repeated = resolved("offload", lo_fraction={"gpu": 0, "host": 0, "disk": None})
    assert repeated.lo_fraction == {gpu: 0.0, host: 0.0, disk: 0.0}

    assert resolved("no_requant_cold_page").hot_pressure is lm.HotPressure.DEMOTE_FIRST
    assert resolved("first_last_n").hot_pressure is lm.HotPressure.KEEP_PRECISION


def test_zero_fraction_removes_level():
    no_host_lo = make_plan("policy", lo_fraction={"host": 0.0})
    assert list(no_host_lo.names) == ["gpu.hi", "gpu.lo", "host.hi", "disk.hi"]
    no_host_hi = make_plan("policy", lo_fraction={"host": 1.0})
    assert list(no_host_hi.names) == ["gpu.hi", "gpu.lo", "host.lo", "disk.lo"]
    one_removed = make_plan("policy", lo_fraction={"host": 1.0, "disk": 0.5})
    assert list(one_removed.names) == ["gpu.hi", "gpu.lo", "host.lo", "disk.hi", "disk.lo"]

    # The other names keep their meaning; only the indices close up.
    assert one_removed.index("host.lo") == 2 and one_removed.index("disk.lo") == 4
    assert one_removed.spec("host.lo").quota == 100 * GIB
    assert routes(one_removed) == {
        "gpu.hi": ["disk.hi"],  # no host.hi: high-precision pages go straight to disk.hi
        "gpu.lo": ["host.lo", "disk.lo"],
        "host.lo": ["disk.lo"],
        "disk.hi": [],
        "disk.lo": [],
    }


def test_hardware_of_size_zero_is_skipped():
    plan = make_plan("first_last_n", {"gpu": 60 * GIB, "host": 0, "disk": 400 * GIB})
    assert list(plan.names) == ["gpu.hi", "gpu.lo", "disk.hi", "disk.lo"]
    assert routes(plan) == {
        "gpu.hi": ["disk.hi"],
        "gpu.lo": ["disk.lo"],
        "disk.hi": [],
        "disk.lo": [],
    }
    assert [plan.names[level] for level in plan.resume] == ["gpu.hi", "gpu.lo", "gpu.hi", "gpu.lo"]

    # A share that rounds to no bytes at all builds no level either.
    tiny = make_plan("first_last_n", {"gpu": 60 * GIB, "host": 1})
    assert list(tiny.names) == ["gpu.hi", "gpu.lo", "host.lo"]


def test_gpu_hi_cannot_be_empty():
    for quota in ({}, {"host": 100 * GIB}, {"gpu": 0, "host": 100 * GIB}):
        message = error_of(lambda: make_plan("offload", quota))
        assert message == (
            "kv_cache_config.level_mix: gpu.hi cannot be empty; new tokens are written there."
        )


@pytest.mark.parametrize("mode", ["no_requant_cold_page", "first_last_n", "policy"])
def test_mode_that_needs_gpu_lo_does_not_lose_it_silently(mode):
    # These modes are built around gpu.lo. A share above 0 that rounds to no bytes is an error,
    # not a plan of another shape (gpu.hi, host.lo for no_requant_cold_page).
    message = error_of(lambda: make_plan(mode, GPU_HOST, lo_fraction={"gpu": 1e-13}))
    assert message == (
        f"kv_cache_config.level_mix.mode={mode!r} needs a gpu.lo level, but "
        "gpu_lo_fraction=1e-13 of the GPU cache size (64424509440 bytes) rounds to 0 bytes; "
        "raise gpu_lo_fraction."
    )
    # The smallest share that rounds to a byte builds the level.
    assert error_of(lambda: make_plan(mode, {"gpu": 1000}, lo_fraction={"gpu": 0.0004}))
    assert make_plan(mode, {"gpu": 1000}, lo_fraction={"gpu": 0.0006}).names == ("gpu.hi", "gpu.lo")
    # A mode without gpu.lo is not concerned, nor a colder level that rounds away.
    assert make_plan("cold_page", GPU).names == ("gpu.hi",)
    assert make_plan(mode, {"gpu": 60 * GIB, "host": 1}).names[:2] == ("gpu.hi", "gpu.lo")


# ---------------------------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------------------------


def test_pressure_order_per_mode():
    assert routes(make_plan("offload")) == {
        "gpu.hi": ["host.hi", "disk.hi"],
        "host.hi": ["disk.hi"],
        "disk.hi": [],
    }
    assert routes(make_plan("cold_page")) == {
        "gpu.hi": ["host.lo", "disk.lo"],
        "host.lo": ["disk.lo"],
        "disk.lo": [],
    }
    assert routes(make_plan("no_requant_cold_page")) == {
        "gpu.hi": ["gpu.lo", "host.lo", "disk.lo"],
        "gpu.lo": ["host.lo", "disk.lo"],
        "host.lo": ["disk.lo"],
        "disk.lo": [],
    }
    six = {
        "gpu.hi": ["host.hi", "disk.hi"],  # pressure keeps the precision; only the policy demotes
        "gpu.lo": ["host.lo", "disk.lo"],
        "host.hi": ["disk.hi"],
        "host.lo": ["disk.lo"],
        "disk.hi": [],
        "disk.lo": [],
    }
    assert routes(make_plan("first_last_n")) == six
    assert routes(make_plan("policy")) == six
    # Without a host there is no high-precision level below: gpu.hi ends its chain (memory pressure never
    # lowers a precision by itself; only the policy's own cell moves a page into gpu.lo).
    assert routes(make_plan("first_last_n", GPU)) == {"gpu.hi": [], "gpu.lo": []}


def test_skipped_levels_fall_through():
    assert routes(make_plan("no_requant_cold_page", GPU_HOST)) == {
        "gpu.hi": ["gpu.lo", "host.lo"],
        "gpu.lo": ["host.lo"],
        "host.lo": [],
    }
    assert routes(make_plan("no_requant_cold_page", GPU)) == {"gpu.hi": ["gpu.lo"], "gpu.lo": []}
    assert routes(make_plan("no_requant_cold_page", {"gpu": 60 * GIB, "disk": 400 * GIB})) == {
        "gpu.hi": ["gpu.lo", "disk.lo"],
        "gpu.lo": ["disk.lo"],
        "disk.lo": [],
    }


@pytest.mark.parametrize("hardware", list(HARDWARE_SETS))
def test_offload_equals_main_fallthrough(hardware):
    plan = make_plan("offload", HARDWARE_SETS[hardware], model=None)
    count = len(plan.levels)
    assert [list(order) for order in plan.pressure_order] == [
        list(range(level + 1, count)) for level in range(count)
    ]
    assert plan.resume == (0,) * count
    assert plan.gpu_levels == (0,)
    # Nothing is handed to the native manager: it builds and evicts exactly as on main.
    assert not plan.uses_level_table and plan.is_main_cascade


def test_what_is_handed_to_the_native_manager():
    # Only a plan that differs from main's behaviour hands anything over.
    assert not make_plan("cold_page").is_main_cascade  # a low-precision level
    assert make_plan("cold_page").uses_level_table
    assert make_plan("cold_page", GPU).is_main_cascade  # no host, no disk: gpu.hi alone
    skip_host = make_plan("offload", pressure_order={"gpu.hi": ["disk.hi"]})
    assert not skip_host.uses_level_table and not skip_host.is_main_cascade  # routes only
    assert not make_plan("offload", deny=[("disk.hi", "host.hi")]).is_main_cascade

    plan = make_plan("no_requant_cold_page", pressure_order={"gpu.lo": ["disk.lo"]})
    assert [spec.precision.value for spec in plan.levels] == ["hi", "lo", "lo", "lo"]
    assert plan.hot_pressure is lm.HotPressure.DEMOTE_FIRST
    # The user's part, as (cache-level index, order) pairs.
    assert plan.pressure_overrides == ((1, (3,)),)
    # The rest is the pressure chain of the plan's matrix: gpu.hi -> gpu.lo (the method's cell) -> disk.lo (the
    # user's order for gpu.lo); host.lo is not on the way of a gpu.hi page any more.
    assert plan.pressure_order == ((1, 3), (3,), (3,), ())


def test_user_pressure_order():
    shortened = make_plan(
        "no_requant_cold_page", pressure_order={"gpu.hi": ["gpu.lo", "host.lo"]}
    )
    assert routes(shortened)["gpu.hi"] == ["gpu.lo", "host.lo"]
    assert routes(shortened)["gpu.lo"] == ["host.lo", "disk.lo"]  # not listed: the mode's order
    assert shortened.pressure_overrides == ((0, (1, 2)),)

    # Names of levels that are not built are skipped.
    skipped = make_plan(
        "no_requant_cold_page", GPU_HOST, pressure_order={"gpu.lo": ["host.lo", "disk.lo"]}
    )
    assert routes(skipped)["gpu.lo"] == ["host.lo"]
    # An override of a level that is not built is ignored.
    ignored = make_plan("offload", GPU_HOST, pressure_order={"gpu.lo": ["host.lo"]})
    assert routes(ignored) == {"gpu.hi": ["host.hi"], "host.hi": []}

    message = error_of(
        lambda: make_plan(
            "no_requant_cold_page", GPU, pressure_order={"gpu.lo": ["host.lo", "disk.lo"]}
        )
    )
    assert message == (
        "kv_cache_config.level_mix.rules.pressure_order['gpu.lo'] = ['host.lo', 'disk.lo'] has "
        "no built level (built: ['gpu.hi', 'gpu.lo']); name a built level or add 'drop'."
    )
    with_drop = make_plan(
        "no_requant_cold_page", GPU, pressure_order={"gpu.lo": ["host.lo", "drop"]}
    )
    assert routes(with_drop)["gpu.lo"] == []

    dropped = make_plan("first_last_n", pressure_order={"gpu.hi": ["drop"]})
    assert dropped.pressure_order[0] == ()
    assert not dropped.gpu_hi_can_evict
    assert make_plan("first_last_n").gpu_hi_can_evict


@pytest.mark.parametrize(
    "src, dst",
    [
        ("gpu.lo", "host.hi"),  # low to high precision
        ("gpu.lo", "gpu.hi"),  # low to high, same hardware
        ("host.lo", "gpu.lo"),  # colder to warmer hardware
        ("host.hi", "host.lo"),  # high to low, not out of gpu.hi
        ("host.hi", "disk.lo"),
    ],
)
def test_pressure_order_direction(src, dst):
    message = error_of(lambda: make_plan("first_last_n", pressure_order={src: [dst]}))
    assert message == (
        f"kv_cache_config.level_mix.rules.pressure_order[{src!r}] names {dst!r}: pages under "
        "pressure move only to the same or a colder hardware tier, never from low to high "
        "precision, and from high to low precision only out of gpu.hi."
    )


def test_pressure_order_must_run_from_warm_to_cold():
    # A page that is pushed out only falls downwards: host.hi before gpu.lo can never be walked.
    order = {"gpu.hi": ["host.hi", "gpu.lo"]}
    message = error_of(lambda: make_plan("first_last_n", GPU_HOST, pressure_order=order))
    assert "list the levels from warm to cold (['gpu.lo', 'host.hi'])" in message
    # The same line is fine where host.hi is not built: it is skipped.
    assert routes(make_plan("first_last_n", GPU, pressure_order=order))["gpu.hi"] == ["gpu.lo"]
    # And in the right order gpu.hi may fall into gpu.lo first and then out to the host.
    mixed = make_plan("first_last_n", GPU_HOST, pressure_order={"gpu.hi": ["gpu.lo", "host.hi"]})
    assert routes(mixed)["gpu.hi"] == ["gpu.lo", "host.hi"]


def test_deny():
    plan = make_plan("first_last_n", deny=[("gpu.hi", "host.hi")])
    assert not plan.allowed("gpu.hi", "host.hi")
    assert plan.conversion("gpu.hi", "host.hi") is None
    assert plan.allowed("host.hi", "gpu.hi")  # one direction only
    assert routes(plan)["gpu.hi"] == ["disk.hi"]  # the denied hop left the order
    assert plan.deny == {(0, 2)}
    assert ("gpu.hi", "host.hi", lm.Conversion.PACK) not in plan.allowed_transfers()

    # A denied hop also leaves an order the user wrote.
    written = make_plan(
        "first_last_n",
        deny=[("gpu.hi", "host.hi")],
        pressure_order={"gpu.hi": ["host.hi", "disk.hi"]},
    )
    assert routes(written)["gpu.hi"] == ["disk.hi"]

    # A pair with a level that is not built is ignored.
    assert make_plan("offload", GPU_HOST, deny=[("gpu.hi", "gpu.lo")]).deny == frozenset()


def test_deny_cannot_remove_every_way_out_silently():
    message = error_of(lambda: make_plan("cold_page", GPU_HOST, deny=[("gpu.hi", "host.lo")]))
    assert message == (
        "kv_cache_config.level_mix.rules.deny removes every level the pages of gpu.hi can go to "
        "when it is full; write rules.pressure_order['gpu.hi'] = ['drop'] if they are meant to "
        "be dropped."
    )
    explicit = make_plan(
        "cold_page",
        GPU_HOST,
        deny=[("gpu.hi", "host.lo")],
        pressure_order={"gpu.hi": ["drop"]},
    )
    assert routes(explicit)["gpu.hi"] == []


def test_deny_must_leave_a_way_back_to_the_gpu():
    # A high-precision page below the GPU can only return to gpu.hi.
    message = error_of(lambda: make_plan("first_last_n", deny=[("host.hi", "gpu.hi")]))
    assert message == (
        "kv_cache_config.level_mix.rules.deny leaves pages in host.hi with no GPU level to "
        "return to; a request could never use them again."
    )
    # A low-precision page has two ways back; denying one leaves the other.
    no_decode = make_plan("first_last_n", deny=[("host.lo", "gpu.hi")])
    assert no_decode.names[no_decode.resume_target("host.lo")] == "gpu.lo"
    no_copy = make_plan("first_last_n", deny=[("host.lo", "gpu.lo")])
    assert no_copy.names[no_copy.resume_target("host.lo")] == "gpu.hi"
    assert no_copy.names[no_copy.resume_target("disk.lo")] == "gpu.lo"  # only that one level
    message = error_of(
        lambda: make_plan("first_last_n", deny=[("host.lo", "gpu.hi"), ("host.lo", "gpu.lo")])
    )
    assert "leaves pages in host.lo with no GPU level to return to" in message


def test_resume_target():
    six = make_plan("first_last_n")
    assert [six.names[level] for level in six.resume] == [
        "gpu.hi",  # read in place
        "gpu.lo",  # read in place
        "gpu.hi",
        "gpu.lo",
        "gpu.hi",
        "gpu.lo",
    ]
    assert six.onboard_level(lm.Precision.HI) == 0
    assert six.onboard_level(lm.Precision.LO) == 1
    # Without deny the per-level answer is the per-precision answer.
    for plan in (six, make_plan("cold_page"), make_plan("no_requant_cold_page")):
        assert all(
            plan.resume[level] == plan.onboard_level(spec.precision)
            for level, spec in enumerate(plan.levels)
        )
    # No gpu.lo: a low-precision page is decoded back into gpu.hi.
    cold_page = make_plan("cold_page")
    assert cold_page.resume == (0, 0, 0)
    assert cold_page.onboard_level(lm.Precision.LO) == 0
    assert cold_page.conversion("host.lo", "gpu.hi") is lm.Conversion.DECODE


# ---------------------------------------------------------------------------------------------
# Direct-transfer matrix
# ---------------------------------------------------------------------------------------------


def test_static_matrix():
    copy, pack, unpack = lm.Conversion.COPY, lm.Conversion.PACK, lm.Conversion.UNPACK
    encode, decode, no = lm.Conversion.ENCODE, lm.Conversion.DECODE, None
    plan = make_plan("first_last_n")
    assert plan.names == SIX_LEVELS
    # Row = from, column = to, both in the order of SIX_LEVELS.
    assert plan.transfers == (
        (no, encode, pack, encode, pack, encode),  # gpu.hi: into anything
        (decode, no, no, copy, no, copy),  # gpu.lo: low levels as it is; gpu.hi by decoding
        (unpack, no, no, no, copy, no),  # host.hi: never into a low level without gpu.hi
        (decode, copy, no, no, no, copy),  # host.lo
        (unpack, no, copy, no, no, no),  # disk.hi
        (decode, copy, no, copy, no, no),  # disk.lo
    )
    assert len(plan.allowed_transfers()) == 18
    assert ("host.lo", "gpu.lo", copy) in plan.allowed_transfers()  # one hop, not through gpu.hi
    assert plan.allowed(3, 1) and plan.allowed("host.lo", "gpu.lo")
    assert not plan.allowed("host.hi", "host.lo")
    with pytest.raises(KeyError, match="is not built"):
        make_plan("offload").allowed("gpu.hi", "gpu.lo")


def test_matrix_of_each_mode():
    assert make_plan("offload").allowed_transfers() == [
        ("gpu.hi", "host.hi", lm.Conversion.PACK),
        ("gpu.hi", "disk.hi", lm.Conversion.PACK),
        ("host.hi", "gpu.hi", lm.Conversion.UNPACK),
        ("host.hi", "disk.hi", lm.Conversion.COPY),
        ("disk.hi", "gpu.hi", lm.Conversion.UNPACK),
        ("disk.hi", "host.hi", lm.Conversion.COPY),
    ]
    assert make_plan("cold_page", GPU_HOST).allowed_transfers() == [
        ("gpu.hi", "host.lo", lm.Conversion.ENCODE),
        ("host.lo", "gpu.hi", lm.Conversion.DECODE),
    ]
    assert make_plan("no_requant_cold_page", GPU_HOST).allowed_transfers() == [
        ("gpu.hi", "gpu.lo", lm.Conversion.ENCODE),
        ("gpu.hi", "host.lo", lm.Conversion.ENCODE),
        ("gpu.lo", "gpu.hi", lm.Conversion.DECODE),
        ("gpu.lo", "host.lo", lm.Conversion.COPY),
        ("host.lo", "gpu.hi", lm.Conversion.DECODE),
        ("host.lo", "gpu.lo", lm.Conversion.COPY),
    ]


# ---------------------------------------------------------------------------------------------
# The two reference configurations, written out in full
# ---------------------------------------------------------------------------------------------


def test_four_level_configuration():
    plan = make_plan("first_last_n", GPU_HOST, lo_fraction={"gpu": 0.5})
    assert [(spec.name, spec.quota // GIB, spec.readable) for spec in plan.levels] == [
        ("gpu.hi", 30, True),
        ("gpu.lo", 30, True),
        ("host.hi", 50, False),
        ("host.lo", 50, False),
    ]
    assert routes(plan) == {
        "gpu.hi": ["host.hi"],
        "gpu.lo": ["host.lo"],
        "host.hi": [],
        "host.lo": [],
    }
    assert plan.resume == (0, 1, 0, 1)
    assert plan.gpu_levels == (0, 1)
    assert plan.group(lm.Hardware.GPU) == (0, 1) and plan.group(lm.Hardware.HOST) == (2, 3)
    assert plan.group(lm.Hardware.DISK) == ()
    assert plan.policy == "first_last_n" and plan.low_format == "fp8rope"
    assert plan.converted_life_cycles == ("attention",)
    assert plan.conversion("gpu.hi", "gpu.lo") is lm.Conversion.ENCODE  # what the policy asks for
    assert plan.describe().splitlines() == [
        "L0 gpu.hi 30.00 GiB; when full: host.hi -> drop; read in place",
        "L1 gpu.lo 30.00 GiB; when full: host.lo -> drop; read in place",
        "L2 host.hi 50.00 GiB; when full: drop; returns to gpu.hi",
        "L3 host.lo 50.00 GiB; when full: drop; returns to gpu.lo",
    ]


def test_six_level_configuration():
    plan = make_plan("policy", policy="least_recently_selected")
    assert [(spec.name, spec.quota // GIB) for spec in plan.levels] == [
        ("gpu.hi", 18),
        ("gpu.lo", 42),
        ("host.hi", 30),
        ("host.lo", 70),
        ("disk.hi", 120),
        ("disk.lo", 280),
    ]
    assert plan.pressure_order == ((2, 4), (3, 5), (4,), (5,), (), ())
    assert plan.resume == (0, 1, 0, 1, 0, 1)
    assert plan.gpu_levels == (0, 1)
    assert plan.group(lm.Hardware.DISK) == (4, 5)
    assert plan.policy == "least_recently_selected"
    assert plan.hot_pressure is lm.HotPressure.KEEP_PRECISION
    assert plan.pressure_overrides == ()


def test_level_plan_is_read_only():
    # No field can be replaced, nothing a field holds can be changed in place, and the plan can
    # be used as a key.
    plan = make_plan("no_requant_cold_page", pressure_order={"gpu.lo": ["disk.lo"]})
    with pytest.raises(AttributeError):
        plan.levels = ()
    with pytest.raises(AttributeError):
        plan.levels[0].quota = 1
    with pytest.raises(TypeError):
        plan.pressure_overrides[0] = (1, (2,))
    with pytest.raises(TypeError):
        plan.transfers[0][1] = None
    with pytest.raises(AttributeError):
        plan.deny.add((0, 1))

    same = make_plan("no_requant_cold_page", pressure_order={"gpu.lo": ["disk.lo"]})
    other = make_plan("no_requant_cold_page", pressure_order={"gpu.lo": ["host.lo"]})
    assert plan == same and hash(plan) == hash(same)
    assert plan != other and len({plan, same, other}) == 2


# ---------------------------------------------------------------------------------------------
# Start-up errors: settings
# ---------------------------------------------------------------------------------------------

MODE = "kv_cache_config.level_mix.mode="


@pytest.mark.parametrize(
    "mode, settings, message",
    [
        (
            "offload",
            {"lo_fraction": {"gpu": 0.5}},
            MODE + "'offload' builds no gpu.lo level; gpu_lo_fraction must be 0 or unset.",
        ),
        (
            "cold_page",
            {"lo_fraction": {"gpu": 0.5}},
            MODE + "'cold_page' builds no gpu.lo level; gpu_lo_fraction must be 0 or unset.",
        ),
        (
            "offload",
            {"lo_fraction": {"host": 0.5}},
            MODE + "'offload' stores every level in high precision; host_lo_fraction and "
            "disk_lo_fraction must be 0 or unset.",
        ),
        (
            "cold_page",
            {"lo_fraction": {"host": 0.0}},
            MODE + "'cold_page' stores host and disk pages in low precision; host_lo_fraction "
            "and disk_lo_fraction must be 1 or unset. Use mode='policy' for another layout.",
        ),
        (
            "no_requant_cold_page",
            {"lo_fraction": {"disk": 0.0}},
            MODE + "'no_requant_cold_page' stores host and disk pages in low precision; "
            "host_lo_fraction and disk_lo_fraction must be 1 or unset. Use mode='policy' for "
            "another layout.",
        ),
        (
            "no_requant_cold_page",
            {"lo_fraction": {"gpu": 0.0}},
            MODE + "'no_requant_cold_page' needs a gpu.lo level; gpu_lo_fraction must be greater "
            "than 0.",
        ),
        (
            "first_last_n",
            {"lo_fraction": {"gpu": 0.0}},
            MODE + "'first_last_n' needs a gpu.lo level; gpu_lo_fraction must be greater than 0.",
        ),
        (
            "policy",
            {"lo_fraction": {"gpu": 0.0}, "policy": "first_last_n"},
            MODE + "'policy' needs a gpu.lo level; gpu_lo_fraction must be greater than 0.",
        ),
        (
            "offload",
            {"policy": "first_last_n"},
            MODE + "'offload' runs without a policy; got policy.name='first_last_n'. "
            "Use mode='policy'.",
        ),
        (
            "no_requant_cold_page",
            {"policy": "least_recently_selected"},
            MODE + "'no_requant_cold_page' runs without a policy; got "
            "policy.name='least_recently_selected'. Use mode='policy'.",
        ),
        (
            "first_last_n",
            {"policy": "least_recently_selected"},
            MODE + "'first_last_n' takes only the first_last_n policy.",
        ),
        ("policy", {}, MODE + "'policy' requires level_mix.policy."),
        (
            "turbo",
            {},
            MODE + "'turbo' is not a mode; modes are ['offload', 'cold_page', "
            "'no_requant_cold_page', 'first_last_n', 'policy'].",
        ),
        (
            "first_last_n",
            {"lo_fraction": {"gpu": 1.0}},
            "kv_cache_config.level_mix.gpu_lo_fraction=1 is out of range; it must be at least 0 "
            "and less than 1 (gpu.hi cannot be empty).",
        ),
        (
            "policy",
            {"lo_fraction": {"host": 1.5}, "policy": "first_last_n"},
            "kv_cache_config.level_mix.host_lo_fraction=1.5 is out of range; it must be at least "
            "0 and at most 1.",
        ),
        (
            "policy",
            {"lo_fraction": {"disk": -0.1}, "policy": "first_last_n"},
            "kv_cache_config.level_mix.disk_lo_fraction=-0.1 is out of range; it must be at "
            "least 0 and at most 1.",
        ),
    ],
)
def test_mode_rejects_contradicting_settings(mode, settings, message):
    user_settings = lm.LevelMixSettings(mode, **settings)
    assert error_of(lambda: lm.resolve_settings(user_settings)) == message
    # The plan is never built from such settings either.
    assert message == error_of(
        lambda: lm.build_level_plan(user_settings, group_quota=GPU_HOST_DISK, model=MODEL)
    )


@pytest.mark.parametrize(
    "rules, message",
    [
        (
            {"pressure_order": {"gpu.lo": []}},
            "level_mix.rules.pressure_order['gpu.lo'] is empty; write ['drop'] to drop pages.",
        ),
        (
            {"pressure_order": {"gpu.lo": ["drop", "host.lo"]}},
            "level_mix.rules.pressure_order['gpu.lo']: 'drop' must be the last entry.",
        ),
        (
            {"pressure_order": {"gpu.lo": ["gpu.lo"]}},
            "level_mix.rules.pressure_order['gpu.lo'] repeats a level or names itself.",
        ),
        (
            {"pressure_order": {"gpu.lo": ["host.lo", "host.lo"]}},
            "level_mix.rules.pressure_order['gpu.lo'] repeats a level or names itself.",
        ),
        (
            {"deny": [("host.lo", "host.lo")]},
            "level_mix.rules.deny has ['host.lo', 'host.lo']: from and to must differ.",
        ),
        (
            {"pressure_order": {"gpu.lo": ["tape.lo"]}},
            "kv_cache_config.level_mix names an unknown level 'tape.lo'; levels are "
            "['gpu.hi', 'gpu.lo', 'host.hi', 'host.lo', 'disk.hi', 'disk.lo'].",
        ),
        (
            {"deny": [("gpu.hi", "gpu.mid")]},
            "kv_cache_config.level_mix names an unknown level 'gpu.mid'; levels are "
            "['gpu.hi', 'gpu.lo', 'host.hi', 'host.lo', 'disk.hi', 'disk.lo'].",
        ),
    ],
)
def test_rules_validation(rules, message):
    assert error_of(lambda: make_plan("first_last_n", **rules)) == message


# ---------------------------------------------------------------------------------------------
# Start-up errors: what the model declares
# ---------------------------------------------------------------------------------------------


def test_gpu_lo_needs_a_format_attention_can_read():
    only_cold = lm.ModelDeclaration(manager_name="KVCacheManagerV2", low_formats=(COLD_ONLY,))
    for mode in ("no_requant_cold_page", "first_last_n", "policy"):
        message = error_of(lambda mode=mode: make_plan(mode, model=only_cold))
        assert message == (
            f"kv_cache_config.level_mix.mode={mode!r} builds a gpu.lo level, but "
            "KVCacheManagerV2 declares no low-precision KV format that attention can read on "
            "the GPU. Use mode='cold_page' (low precision on host and disk only) or "
            "mode='offload'."
        )
    # Naming the unreadable format explicitly does not help.
    message = error_of(
        lambda: make_plan("first_last_n", model=MODEL, low_format="cold_page_nvfp4")
    )
    assert "declares no low-precision KV format that attention can read on the GPU" in message
    assert "DSACacheManagerV2" in message
    # The same model is fine without gpu.lo.
    assert make_plan("cold_page", model=only_cold).low_format == "cold_page_nvfp4"


def test_low_format_selection():
    assert make_plan("first_last_n").low_format == "fp8rope"  # auto: first one read on the GPU
    # auto without gpu.lo: the format nothing on the GPU reads, although it is declared second.
    assert make_plan("cold_page").low_format == "cold_page_nvfp4"
    assert make_plan("cold_page", low_format="cold_page_nvfp4").low_format == "cold_page_nvfp4"
    assert make_plan("cold_page", low_format="fp8rope").low_format == "fp8rope"  # named: taken
    assert make_plan("offload").low_format is None  # no low-precision level: no format

    cold_first = lm.ModelDeclaration(low_formats=(COLD_ONLY, READABLE))
    assert make_plan("first_last_n", model=cold_first).low_format == "fp8rope"
    assert make_plan("cold_page", model=cold_first).low_format == "cold_page_nvfp4"

    assert error_of(lambda: make_plan("cold_page", low_format="zip")) == (
        "kv_cache_config.level_mix.low_format='zip' is not a registered low-precision format; "
        "registered: ['fp8rope', 'cold_page_nvfp4']."
    )

    broken = lm.LowFormat("fp8rope", frozenset({"convert"}), unsupported_reason="Needs FP8 KV.")
    fallback = lm.ModelDeclaration(
        manager_name="DSACacheManagerV2", low_formats=(broken, COLD_ONLY)
    )
    assert make_plan("cold_page", model=fallback).low_format == "cold_page_nvfp4"  # auto skips it
    assert error_of(lambda: make_plan("cold_page", model=fallback, low_format="fp8rope")) == (
        "kv_cache_config.level_mix.low_format='fp8rope' does not support this model "
        "(DSACacheManagerV2). Needs FP8 KV."
    )

    # No model declaration at all: only modes without a low-precision level can be built.
    assert make_plan("offload", model=None).names == ("gpu.hi", "host.hi", "disk.hi")
    assert error_of(lambda: make_plan("cold_page", model=None)) == (
        "kv_cache_config.level_mix.mode='cold_page' builds the low-precision level(s) "
        "['host.lo', 'disk.lo'], but KVCacheManagerV2 declares no low-precision KV format. "
        "Use mode='offload'."
    )


def test_auto_format_without_gpu_lo_is_the_cold_page_blob():
    # Mode cold_page must store what cold-page compression stores on main: with host.lo and
    # disk.lo only, auto is the format without a GPU reader, wherever the model lists it.
    for low_formats in ((READABLE, COLD_ONLY), (COLD_ONLY, READABLE)):
        model = lm.ModelDeclaration(low_formats=low_formats)
        assert make_plan("cold_page", model=model).low_format == "cold_page_nvfp4"
        assert make_plan("cold_page", GPU_HOST, model=model).low_format == "cold_page_nvfp4"
        assert make_plan("first_last_n", model=model).low_format == "fp8rope"  # with gpu.lo

    # Several formats of each kind: the first of its kind, in the order declared.
    second_blob = lm.LowFormat("zip_blob")
    second_readable = lm.LowFormat("dense_rows", frozenset({"convert"}))
    many = lm.ModelDeclaration(low_formats=(second_readable, READABLE, second_blob, COLD_ONLY))
    assert make_plan("cold_page", model=many).low_format == "zip_blob"
    assert make_plan("first_last_n", model=many).low_format == "dense_rows"

    # No usable format without a GPU reader: the first readable one serves host and disk too.
    only_readable = lm.ModelDeclaration(low_formats=(READABLE,))
    assert make_plan("cold_page", model=only_readable).low_format == "fp8rope"
    no_blob = lm.ModelDeclaration(
        low_formats=(READABLE, lm.LowFormat("cold_page_nvfp4", unsupported_reason="Needs SM100."))
    )
    assert make_plan("cold_page", model=no_blob).low_format == "fp8rope"


def test_life_cycle_is_converted_as_a_whole():
    full, window, state = lm.Layer(True), lm.Layer(True, read_in_gpu_lo=False), lm.Layer(False)

    def model(*life_cycles):
        return lm.ModelDeclaration(low_formats=(READABLE,), life_cycles=life_cycles)

    hybrid = model(
        lm.LifeCycle("attention", (full, full)),
        lm.LifeCycle("window", (window,)),
        lm.LifeCycle("ssm", (state, state)),
    )
    # With gpu.lo only what attention can read there is converted; the rest keeps its bytes.
    assert make_plan("first_last_n", model=hybrid).converted_life_cycles == ("attention",)
    # Without gpu.lo every layer the format converts is converted, as cold-page compression does.
    assert make_plan("cold_page", model=hybrid).converted_life_cycles == ("attention", "window")

    half = model(lm.LifeCycle("mixed", (full, state)))
    for mode in ("cold_page", "first_last_n"):
        assert error_of(lambda mode=mode: make_plan(mode, model=half)) == (
            "kv_cache_config.level_mix: a layer group (life cycle) holds both layers the "
            "low-precision format 'fp8rope' converts and layers it stores unchanged; KV cache "
            "manager v2 needs each layer group to be all one or all the other."
        )
    # Full and window layers in one group: uniform without gpu.lo, split with it.
    shared = model(lm.LifeCycle("attention", (full, window)))
    assert make_plan("cold_page", model=shared).converted_life_cycles == ("attention",)
    assert "all one or all the other" in error_of(lambda: make_plan("first_last_n", model=shared))
    # No low-precision level: the declaration is not looked at.
    assert make_plan("offload", model=half).converted_life_cycles == ()


# ---------------------------------------------------------------------------------------------
# Start-up errors: facts from outside the plan
# ---------------------------------------------------------------------------------------------


def test_level_minimums():
    plan = make_plan("first_last_n", GPU_HOST)
    lm.check_level_minimums(plan, {})
    lm.check_level_minimums(plan, {"gpu.lo": 42 * GIB, "host.hi": 30 * GIB, "disk.lo": 10**15})
    message = error_of(lambda: lm.check_level_minimums(plan, {"gpu.hi": 18 * GIB + 1}))
    assert message == (
        f"kv_cache_config.level_mix: level gpu.hi was given {18 * GIB} bytes but needs at least "
        f"{18 * GIB + 1} bytes for one slot per pool group. Raise the gpu cache size or change "
        "gpu_lo_fraction (0 or 1 removes one of the two levels)."
    )
    message = error_of(lambda: lm.check_level_minimums(plan, {"host.lo": 71 * GIB}))
    assert "level host.lo was given" in message
    assert "Raise the host cache size or change host_lo_fraction" in message


def test_kv_consumers():
    with_gpu_lo = make_plan("first_last_n")
    lm.check_kv_consumers(with_gpu_lo, [])
    message = error_of(
        lambda: lm.check_kv_consumers(
            with_gpu_lo, ["CUDA graph page-table buffers", "disaggregated sender"]
        ),
        NotImplementedError,
    )
    assert message == (
        "kv_cache_config.level_mix builds a gpu.lo level, but these KV consumers read only the "
        "page table of level 0: CUDA graph page-table buffers, disaggregated sender."
    )
    # Without gpu.lo every page a consumer sees is in level 0, as on main.
    lm.check_kv_consumers(make_plan("cold_page"), ["disaggregated sender"])


# ---- the other mechanisms of the KV cache manager: ONE place refuses, by three conditions ------------------------

# The three conditions a refusal may depend on, as the layouts of the methods have them.
NO_GPU_LO = dict(builds_gpu_lo=False, both_precisions_below_gpu=False, moves_pages=False)  # cold page offloading
WINDOW = dict(NO_GPU_LO, both_precisions_below_gpu=True, cold_page_window=True)  # ... with its first N / last N window
GPU_LO = dict(builds_gpu_lo=True, both_precisions_below_gpu=True, moves_pages=True)  # first N / last N, four levels
GPU_LO_ONE_PRECISION_BELOW = dict(GPU_LO, both_precisions_below_gpu=False)  # ... with host.lo only (or no host)
PRESSURE_GPU_LO = dict(builds_gpu_lo=True, both_precisions_below_gpu=False, moves_pages=False)  # no re-quantization
LAYOUTS = {
    "no gpu.lo": NO_GPU_LO,
    "cold-page window": WINDOW,
    "gpu.lo, both precisions below": GPU_LO,
    "gpu.lo, one precision below": GPU_LO_ONE_PRECISION_BELOW,
    "gpu.lo by pressure": PRESSURE_GPU_LO,
}


def _answer(layout, **facts):
    return lm.check_deployment(lm.Deployment(**dict(LAYOUTS[layout], **facts)))


def _refused(layout, **facts):
    return bool(_answer(layout, **facts).refusals)


def test_a_deployment_that_restricts_nothing_is_accepted_in_every_layout():
    for layout in LAYOUTS:
        assert _answer(layout) == lm.DeploymentAnswer((), ())
    assert lm.check_deployment(lm.Deployment()) == lm.DeploymentAnswer((), ())


@pytest.mark.parametrize(
    "facts, refused_in, fragment",
    [
        # Condition 1, "a low GPU level is built" (beams: also with the cold-page window, as main refuses its own).
        (
            {"beam_width": 2},
            {"cold-page window", "gpu.lo, both precisions below", "gpu.lo, one precision below", "gpu.lo by pressure"},
            "beam search (max_beam_width=2)",
        ),
        (
            {"locality_domains": True},
            {"gpu.lo, both precisions below", "gpu.lo, one precision below", "gpu.lo by pressure"},
            "locality domains with a low-precision GPU level",
        ),
        # Condition 2, "both precisions below the GPU": nothing is refused by it today (the disk prefetch was,
        # until the manager prefetched once per host level).
        # Every layout: not designed (paused), or native / codec work.
        ({"kv_connector": True}, set(LAYOUTS), "a KV connector"),
        ({"sparse_kv_offload": True}, set(LAYOUTS), "sparse KV cache offload"),
        ({"helix": True, "context_parallel_size": 2}, set(LAYOUTS), "HELIX context parallelism"),
        ({"context_parallel_size": 2}, set(LAYOUTS), "context parallelism (cp_size=2)"),
        ({"pool_rebalance": True}, set(LAYOUTS), "kv_cache_config.enable_kv_pool_rebalance"),
        ({"remote_level": True}, set(LAYOUTS), "a remote cache level (remote_cache_config.level)"),
        ({"mains_window_layers": True}, set(LAYOUTS), "mixed_precision_first_n / last_n"),
    ],
)
def test_what_is_refused_depends_on_the_three_conditions_only(facts, refused_in, fragment):
    for layout in LAYOUTS:
        answer = _answer(layout, **facts)
        if layout in refused_in:
            assert len(answer.refusals) == 1 and fragment in answer.refusals[0], (layout, answer)
            # One sentence that says what conflicts: the feature, a colon, the reason.
            assert ": " in answer.refusals[0] and len(answer.refusals[0]) > len(fragment) + 20
        else:
            assert answer.refusals == (), (layout, answer)
        assert answer.warnings == ()


def test_the_reuse_policies_that_commit_only_the_prompt_are_a_warning_not_a_refusal():
    for policy in ("per_request", "per_conversation"):
        for layout, facts in LAYOUTS.items():
            answer = _answer(layout, reuse_policy=policy)
            assert answer.refusals == ()
            # Only a method that MOVES pages has something to say: the prompt moves, generated blocks stay.
            assert len(answer.warnings) == (1 if facts["moves_pages"] else 0), (layout, answer)
            if answer.warnings:
                assert f"block_reuse_config.policy={policy!r}" in answer.warnings[0]
                assert "the generated blocks stay in gpu.hi" in answer.warnings[0]
    # A manager that commits under this policy itself (the hybrid managers at their snapshot points): nothing.
    hybrid = _answer(
        "gpu.lo, both precisions below",
        reuse_policy="per_request",
        committing_reuse_policies=("all_reusable", "per_request"),
    )
    assert hybrid == lm.DeploymentAnswer((), ())
    assert _answer("gpu.lo, both precisions below", reuse_policy="all_reusable") == lm.DeploymentAnswer((), ())


def test_what_is_no_longer_refused():
    # Pipeline parallelism and the disk prefetch are not facts of the deployment any more: every rank splits
    # its own budget by the same shares, and the manager prefetches once per host level. Beam search and
    # locality domains run without a low GPU level.
    assert not hasattr(lm.Deployment(), "pipeline_parallel_size")
    assert not hasattr(lm.Deployment(), "disk_prefetch")
    for facts in ({"beam_width": 4}, {"locality_domains": True}):
        assert not _refused("no gpu.lo", **facts)
    # Disaggregated serving runs with every layout: the hand-over goes level by level (a page of gpu.lo into
    # the peer's gpu.lo); servers that are not aligned are refused at their first contact, not here.
    for layout in LAYOUTS:
        assert _answer(layout, disaggregated=True) == lm.DeploymentAnswer((), ())


def test_a_method_that_is_a_level_below_the_gpu_takes_a_host_or_a_disk():
    for host, disk, refused in ((True, False, False), (False, True, False), (True, True, False), (False, False, True)):
        answer = _answer("no gpu.lo", needs_level_below_gpu=True, host_level=host, disk_level=disk,
                         label="kv_cache_config.level_mix.mode='cold_page'")
        assert bool(answer.refusals) == refused, (host, disk, answer)
    assert answer.refusals[0].startswith(
        "kv_cache_config.level_mix.mode='cold_page' needs a host cache level or a disk cache level below the GPU"
    )
    # A method that needs none (first N / last N: two GPU levels are a layout).
    assert not _refused("gpu.lo, one precision below", needs_level_below_gpu=False, host_level=False, disk_level=False)


def test_several_conflicts_are_all_named():
    answer = _answer("gpu.lo, both precisions below", beam_width=2, locality_domains=True, kv_connector=True)
    assert len(answer.refusals) == 3
    assert [text.split(":")[0].split(" with ")[0].split(" (")[0] for text in answer.refusals] == [
        "beam search",
        "locality domains",
        "a KV connector",
    ]


# ---------------------------------------------------------------------------------------------
# Reading the configuration model, and extending the tables
# ---------------------------------------------------------------------------------------------


def test_settings_from_config():
    config = SimpleNamespace(
        mode="no_requant_cold_page",
        gpu_lo_fraction=0.6,
        host_lo_fraction=None,
        disk_lo_fraction=1.0,
        low_format="auto",
        policy=SimpleNamespace(name="none"),
        rules=SimpleNamespace(
            pressure_order={"gpu.hi": ["gpu.lo", "host.lo"]}, deny=[["host.lo", "gpu.hi"]]
        ),
    )
    settings = lm.settings_from_config(config)
    assert settings == lm.LevelMixSettings(
        mode="no_requant_cold_page",
        lo_fraction={lm.Hardware.GPU: 0.6, lm.Hardware.HOST: None, lm.Hardware.DISK: 1.0},
        policy="none",
        low_format="auto",
        pressure_order={"gpu.hi": ("gpu.lo", "host.lo")},
        deny=(("host.lo", "gpu.hi"),),
    )
    plan = lm.build_level_plan(settings, group_quota=GPU_HOST, model=MODEL)
    assert plan.spec("gpu.lo").quota == 36 * GIB
    assert routes(plan)["gpu.hi"] == ["gpu.lo", "host.lo"]
    assert plan.names[plan.resume_target("host.lo")] == "gpu.lo"
    assert not plan.allowed("host.lo", "gpu.hi")

    config.policy = None
    assert lm.settings_from_config(config).policy is None

    # The configuration class of llm_args has no deny list and may set hot_pressure.
    config.rules = SimpleNamespace(pressure_order={}, hot_pressure="keep_precision")
    settings = lm.settings_from_config(config)
    assert settings.deny == () and settings.hot_pressure == "keep_precision"


def test_hot_pressure_override():
    """``rules.hot_pressure`` replaces the mode's choice of where gpu.hi sends pages."""
    fractions = {"gpu": 0.5, "host": 0.5}
    plan = make_plan("first_last_n", quota=GPU_HOST, lo_fraction=fractions)
    assert plan.hot_pressure is lm.HotPressure.KEEP_PRECISION
    assert routes(plan)["gpu.hi"] == ["host.hi"]
    for value in ("demote_first", lm.HotPressure.DEMOTE_FIRST):
        plan = make_plan("first_last_n", quota=GPU_HOST, lo_fraction=fractions, hot_pressure=value)
        assert plan.hot_pressure is lm.HotPressure.DEMOTE_FIRST
        assert routes(plan) == {
            "gpu.hi": ["gpu.lo", "host.lo"],
            "gpu.lo": ["host.lo"],
            "host.hi": [],
            "host.lo": [],
        }
    # no_requant_cold_page demotes first by its mode: memory pressure is what fills gpu.lo. With a host that
    # holds low precision only the override changes nothing: what leaves gpu.hi can only be stored in low
    # precision, so the pressure cell gpu.hi -> gpu.lo is the layout's (SCOPE item 26). With nothing below the
    # GPU the override takes the cell away, and nothing else puts a page into gpu.lo: a start-up error.
    plan = make_plan("no_requant_cold_page", quota=GPU_HOST, hot_pressure="keep_precision")
    assert routes(plan) == {"gpu.hi": ["gpu.lo", "host.lo"], "gpu.lo": ["host.lo"], "host.lo": []}
    message = error_of(lambda: make_plan("no_requant_cold_page", quota=GPU, hot_pressure="keep_precision"))
    assert "the low-precision GPU level gpu.lo is built, but no behaviour defines a move into it" in message
    message = error_of(lambda: make_plan("first_last_n", hot_pressure="sideways"))
    assert message == (
        "kv_cache_config.level_mix.rules.hot_pressure='sideways' is not one of "
        "['keep_precision', 'demote_first']."
    )


def test_a_new_mode_is_one_preset_row(monkeypatch):
    # "Low precision on the GPU only": nothing but the preset table is touched.
    monkeypatch.setitem(
        lm.MODE_PRESETS,
        "gpu_lo_only",
        lm.ModePreset(0.5, 0.0, "none", lm.HotPressure.DEMOTE_FIRST),
    )
    plan = make_plan("gpu_lo_only")
    assert list(plan.names) == ["gpu.hi", "gpu.lo", "host.hi", "disk.hi"]
    assert routes(plan) == {
        "gpu.hi": ["gpu.lo"],
        "gpu.lo": [],
        "host.hi": ["disk.hi"],
        "disk.hi": [],
    }
    assert error_of(lambda: make_plan("gpu_lo_only", lo_fraction={"host": 0.5})) == (
        MODE + "'gpu_lo_only' stores host and disk pages in high precision; host_lo_fraction "
        "and disk_lo_fraction must be 0 or unset."
    )
