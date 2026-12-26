# 用途  离线验证 J6 接触、保持和释放，不连接串口。
# 示例  python -m pytest -q tests/scripts/test_gripper.py
"""J6 position-control tests with feedback in raw counts."""

import pytest

from scripts.DualArmLab.gripper import GripperController


def test_pick_contact_under_three_percent_step_limit() -> None:
    # 实测闭爪片段。前一条限步后的目标、原始请求、实际位置、电流和负载。
    samples = [
        (1884, 1858, 1907, 5, -104),
        (1864, 1858, 1905, 13, -257),
        (1862, 1831, 1900, 34, -153),
        (1857, 1831, 1897, 20, -157),
        (1854, 1805, 1895, 43, -164),
        (1852, 1805, 1895, 64, -167),
        (1852, 1779, 1895, 69, -167),
        (1852, 1779, 1895, 70, -167),
        (1852, 1752, 1895, 70, -167),
    ]
    pick = GripperController(1739, 3196, pick=True)
    normal = GripperController(1739, 3196)
    for index, (previous, request, position, current, load) in enumerate(samples):
        args = {
            "previous": previous,
            "request": request,
            "position": position,
            "current": current,
            "load": load,
        }
        assert normal.command(**args) == request and normal.contact_raw is None
        goal = pick.command(**args)
        if index < len(samples) - 1:
            assert goal == request and pick.contact_raw is None
    assert pick.state == "夹持保持" and pick.contact_raw == 1895
    assert goal == 1881
    # 策略继续请求全闭。仍有压力则继续减压，电流回落不重新收紧。
    for _ in range(4):
        goal = pick.command(previous=goal, request=1739, position=1895, current=69, load=-167)
    assert goal == 1885
    for _ in range(10):
        goal = pick.command(previous=goal, request=1739, position=1895, current=22, load=-65)
        assert goal == 1885
    assert pick.command(previous=goal, request=2030, position=1895, current=0, load=0) == 2030
    assert pick.contact_raw is None and pick.state == "自由跟随"


@pytest.mark.parametrize(("current", "load"), [(30, -167), (70, -90), (70, 167)])
def test_pick_cannot_infer_contact_from_stall_or_one_spike(current: int, load: int) -> None:
    pick = GripperController(1739, 3196, pick=True)
    for index in range(8):
        goal = pick.command(
            previous=1852,
            request=1739,
            position=1895,
            current=70 if index == 2 else current,
            load=-167 if index == 2 else load,
        )
        assert pick.contact_raw is None
    assert pick.state == "闭合受阻" and goal == 1895


def test_pick_does_not_latch_motion_or_opening() -> None:
    pick = GripperController(1739, 3196, pick=True)
    for position in range(1960, 1900, -2):
        assert (
            pick.command(previous=position - 43, request=1739, position=position, current=70, load=-167)
            == 1739
        )
    for _ in range(10):
        assert pick.command(previous=1852, request=2030, position=1895, current=70, load=-167) == 2030
        assert pick.contact_raw is None and pick.state == "自由跟随"


def test_recorded_contact_and_handle_release() -> None:
    grip = GripperController(1739, 3196)
    previous = 1786
    # 第 722–727 帧。大电流时夹爪仍在运动，等到连续四帧波动不超过三个刻度。
    samples = [
        (1772, 1891, 287, -452),
        (1758, 1889, 265, -483),
        (1750, 1887, 398, -500),
        (1747, 1885, 453, -491),
        (1747, 1884, 543, -500),
        (1747, 1884, 540, -498),
    ]
    goals = []
    for request, pos, current, load in samples:
        previous = grip.command(request=request, previous=previous, position=pos, current=current, load=load)
        goals.append(previous)
    assert goals == [1772, 1758, 1750, 1747, 1747, 1870]
    assert grip.contact_raw == 1884
    # 即使电流回落、夹爪轻微移动或手柄继续捏紧，也不能反复收紧。
    for request in [1746, 1739, 1740, 1753] * 20:
        previous = grip.command(request=request, previous=previous, position=1876, current=10, load=-40)
        assert previous == 1870 and grip.state == "夹持保持"
    # 主臂仍比接触开度小，回松就应张开，无需先追到接触点。
    for request in [1754, 1751, 1820]:
        goal = grip.command(request=request, previous=previous, position=1884, current=50, load=0)
        assert goal > 1884 and goal >= previous and grip.state == "释放跟随"
        previous = goal
    for request in [2150, 3100, 1900]:
        previous = grip.command(request=request, previous=previous, position=2100, current=0, load=0)
        assert previous == request and grip.state == "自由跟随" and grip.contact_raw is None


@pytest.mark.parametrize(
    ("current", "load", "position", "target", "previous"),
    [
        (199, -500, 2100, 1800, 1800),  # 低电流
        (520, -299, 2100, 1800, 1800),  # 小负载
        (520, 500, 2100, 1800, 1800),  # 方向相反
        (520, -500, 1839, 1800, 1800),  # 位置差不足 2%
        (520, -500, 2100, 1800, 1700),  # 正在松手
        (520, -500, 2100, 1800, 2100),  # 反馈还没有反映本帧请求
    ],
)
def test_non_contact_resets_pending_window(
    current: int, load: int, position: int, target: int, previous: int
) -> None:
    grip = GripperController(1000, 3000)
    for _ in range(3):
        for _ in range(3):
            assert grip.command(request=1800, previous=1800, position=2100, current=520, load=-500) == 1800
        assert (
            grip.command(request=target, previous=previous, position=position, current=current, load=load)
            == target
        )
        assert grip.state == "自由跟随"


@pytest.mark.parametrize("position", [1040, 1620, 2470, 2999, 3005])
def test_object_width_and_rearm(position: int) -> None:
    grip = GripperController(1000, 3000)
    for _ in range(2):
        for _ in range(4):
            goal = grip.command(request=1000, previous=1000, position=position, current=200, load=-300)
        assert goal == position - 20
        assert grip.state == "夹持保持"
        opened = grip.command(request=1020, previous=goal, position=position, current=100, load=-50)
        assert goal < opened <= 3000
        assert grip.command(request=3000, previous=opened, position=opened, current=0, load=0) == 3000
        assert grip.contact_raw is None


def test_moving_gripper_does_not_latch() -> None:
    grip = GripperController(1000, 3000)
    for pos in range(2300, 1500, -2):
        assert grip.command(request=1000, previous=1000, position=pos, current=480, load=-500) == 1000
        assert grip.contact_raw is None


@pytest.mark.parametrize(
    ("target", "position", "current", "load"),
    [(1857, 1892, 48, -139), (1828, 1889, 128, -231), (1860, 1890, 40, -120)],
)
def test_teleop_sustained_resistance(target: int, position: int, current: int, load: int) -> None:
    grip = GripperController(1739, 3196)
    previous = target
    for i in range(12):
        previous = grip.command(
            request=target, previous=previous, position=position, current=current, load=load, teleop_time=i / 60
        )
        if i < 11:
            assert previous == target and grip.contact_raw is None
    assert grip.contact_reason == "持续受阻" and grip.contact_raw == position
    assert previous == position - 14
    assert grip.command(request=1740, previous=previous, position=position, current=60, load=-140) == previous
    assert grip.command(request=1755, previous=previous, position=position, current=60, load=-140) > position
    assert grip.command(request=2200, previous=position + 15, position=position, current=0, load=0) == 2200
    assert grip.contact_reason is None and grip.state == "自由跟随"


@pytest.mark.parametrize(
    "change",
    [
        {"current": 39},
        {"load": -119},
        {"load": 200},
        {"position": 1829},
        {"position": 1894},
        {"request": 1802},
        {"previous": 1880},
        {"teleop_time": 0.0},
        {"teleop_time": 1.0},
        {"teleop_time": None},
    ],
)
def test_stall_window_cannot_bridge_bad_feedback(change: dict[str, int | float | None]) -> None:
    grip = GripperController(1739, 3196)
    for i in range(17):
        sample = dict(request=1800, previous=1800, position=1890, current=60, load=-140, teleop_time=i / 60)
        if i == 6:
            sample.update(change)
        grip.command(**sample)
        assert grip.contact_raw is None


@pytest.mark.parametrize("mode", ["automatic", "fast", "slow", "drift", "release"])
def test_stall_requires_steady_teleop_feedback(mode: str) -> None:
    grip = GripperController(1739, 3196)
    previous = 1800
    for i in range(40):
        request = 1800 + i if mode == "release" else 1800
        previous = grip.command(
            request=request,
            previous=previous,
            position=1950 - i if mode == "drift" else 1950,
            current=60,
            load=-140,
            teleop_time=None if mode == "automatic" else i / {"fast": 100, "slow": 30}.get(mode, 60),
        )
        assert previous == request and grip.contact_raw is None


def test_stall_samples_do_not_accelerate_fast_path() -> None:
    grip = GripperController(1739, 3196)
    for i in range(10):
        grip.command(
            request=1800, previous=1800, position=1890, current=60 if i < 6 else 230, load=-350, teleop_time=i / 60
        )
        if i < 9:
            assert grip.contact_raw is None
    assert grip.contact_reason == "快速接触"


def test_sustained_current_relaxes_only_to_contact() -> None:
    grip = GripperController(1739, 3196)
    goal = 1747
    goals = []
    relief = []
    for _ in range(100):
        goal = grip.command(request=1747, previous=goal, position=1884, current=520, load=-500)
        goals.append(goal)
        relief.append(grip.relief_raw)
    assert goals[:3] == [1747] * 3
    assert goals[3:19] == [1870] * 4 + [1874] * 4 + [1878] * 4 + [1882] * 4
    assert all(g == 1884 for g in goals[19:])
    assert [n for n in relief if n] == [4, 4, 4, 2]
    assert grip.command(request=1739, previous=goal, position=1884, current=0, load=0) == 1884
    assert grip.command(request=1800, previous=goal, position=1884, current=520, load=-500) > 1884


@pytest.mark.parametrize("reset", [{"current": 199}, {"load": 30}, {"position": 1870}, {"previous": 1860}])
def test_pressure_must_persist_after_each_adjustment(reset: dict[str, int]) -> None:
    grip = GripperController(1739, 3196)
    sample = {"request": 1747, "previous": 1747, "position": 1884, "current": 520, "load": -500}
    for _ in range(4):
        sample["previous"] = grip.command(**sample)
    assert sample["previous"] == 1870
    for _ in range(3):
        assert grip.command(**sample) == 1870
    assert grip.command(**(sample | reset)) == 1870
    for _ in range(3):
        assert grip.command(**sample) == 1870
    assert grip.command(**(sample | {"position": 1872})) == 1872
    assert grip.relief_raw == 2
    for _ in range(20):
        assert grip.command(**(sample | {"current": 100, "previous": 1872})) == 1872
        assert grip.relief_raw == 0
