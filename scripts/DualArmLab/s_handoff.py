"""S 交接条件。距离均相对方块顶面中心，开度单位为百分比。"""

GAP_MIN_MM, GAP_MAX_MM = 50.0, 100.0
XY_MAX_MM = 28.0
OPENING_TOLERANCE = 2.0
DEFAULT_OPENING = 20.0


def accepts(
    gap_mm: float,
    xy_mm: float,
    opening: float,
    *,
    contact: bool,
    target_opening: float = DEFAULT_OPENING,
) -> bool:
    """执行端传入本轮规划开度，采集端按默认程序开度评估。"""
    return bool(
        GAP_MIN_MM <= gap_mm <= GAP_MAX_MM
        and 0 <= xy_mm <= XY_MAX_MM
        and not contact
        and abs(opening - target_opening) <= OPENING_TOLERANCE
    )
