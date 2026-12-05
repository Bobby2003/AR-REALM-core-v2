"""拒帧区间。缺口里的帧一律不写 TSDF，回到锚点邻域后才恢复。"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

NORMAL = "NORMAL"
PENDING_GAP = "PENDING_GAP"
RECOVERED = "RECOVERED"
ABANDONED = "ABANDONED"


@dataclass
class GapFrame:
    frame_id: int | None
    kf_id: int | None
    timestamp: float
    T_wc: np.ndarray
    trans: float
    rot_deg: float


@dataclass
class GapDecision:
    integrate: bool
    state: str
    reason: str
    trans: float = 0.0
    rot_deg: float = 0.0
    suspect: list[GapFrame] = field(default_factory=list)
    release_ids: list[int] = field(default_factory=list)
    abandoned: bool = False
    recovered: bool = False
    large_gap: bool = False

    def as_dict(self) -> dict:
        return {
            "reason": self.reason,
            "trans": self.trans,
            "rot_deg": self.rot_deg,
            "gap_state": self.state,
            "abandoned": self.abandoned,
            "recovered": self.recovered,
            "large_gap": self.large_gap,
            "suspect_count": len(self.suspect),
            "max_trans": None,
            "max_rot_deg": None,
        }


class GapResolver:
    """
    NORMAL --超出 0.08m / 12°--> PENDING_GAP
    PENDING_GAP --回到锚点 0.02m / 2° 内--> RECOVERED --> NORMAL
    PENDING_GAP --超过帧数或时间--> ABANDONED（不写 TSDF，锚点不动）
    """

    def __init__(
        self,
        jump_trans: float = 0.08,
        jump_rot_deg: float = 12.0,
        resume_trans: float = 0.02,
        resume_rot_deg: float = 2.0,
        small_gap_trans: float = 0.05,
        small_gap_rot_deg: float = 5.0,
        max_gap_frames: int = 30,
        max_gap_seconds: float = 3.0,
    ):
        self.jump_trans = float(jump_trans)
        self.jump_rot_deg = float(jump_rot_deg)
        self.resume_trans = float(resume_trans)
        self.resume_rot_deg = float(resume_rot_deg)
        self.small_gap_trans = float(small_gap_trans)
        self.small_gap_rot_deg = float(small_gap_rot_deg)
        self.max_gap_frames = int(max_gap_frames)
        self.max_gap_seconds = float(max_gap_seconds)
        self.state = NORMAL
        self._pending: list[GapFrame] = []
        self._started_at: float | None = None

    def step(
        self,
        T_wc: np.ndarray,
        timestamp: float,
        frame_id: int | None,
        kf_id: int | None,
        anchor: np.ndarray | None,
        pose_delta,
    ) -> GapDecision:
        if anchor is None:
            self._clear(NORMAL)
            return GapDecision(True, NORMAL, "first_integrated_pose")

        trans, rot_deg = pose_delta(T_wc, anchor)
        sample = GapFrame(
            frame_id=frame_id,
            kf_id=kf_id,
            timestamp=float(timestamp),
            T_wc=np.array(T_wc, dtype=np.float64, copy=True),
            trans=float(trans),
            rot_deg=float(rot_deg),
        )

        if self.state == NORMAL:
            if trans <= self.jump_trans and rot_deg <= self.jump_rot_deg:
                return GapDecision(True, NORMAL, "ok", trans, rot_deg)
            self.state = PENDING_GAP
            self._pending = [sample]
            self._started_at = float(timestamp)
            return GapDecision(False, PENDING_GAP, "mapping_pose_jump", trans, rot_deg)

        self._pending.append(sample)
        near = trans <= self.resume_trans and rot_deg <= self.resume_rot_deg
        if near:
            return self._recover(sample, pose_delta)

        if self._timed_out(timestamp):
            suspects = list(self._pending)
            release_ids = [item.kf_id for item in suspects if item.kf_id is not None]
            self._clear(ABANDONED)
            self.state = NORMAL
            return GapDecision(
                False,
                ABANDONED,
                "gap_abandoned",
                trans,
                rot_deg,
                suspect=suspects,
                release_ids=release_ids,
                abandoned=True,
                large_gap=True,
            )

        return GapDecision(False, PENDING_GAP, "mapping_pose_jump", trans, rot_deg)

    def _recover(self, sample: GapFrame, pose_delta) -> GapDecision:
        path_trans, path_rot = self._path_length(pose_delta)
        large = path_trans > self.small_gap_trans or path_rot > self.small_gap_rot_deg
        previous = list(self._pending[:-1])
        suspects = previous if large else []
        release_ids = [] if large else [item.kf_id for item in previous if item.kf_id is not None]
        self._clear(RECOVERED)
        self.state = NORMAL
        reason = "gap_recovered_large" if large else "gap_recovered"
        return GapDecision(
            True,
            RECOVERED,
            reason,
            sample.trans,
            sample.rot_deg,
            suspect=suspects,
            release_ids=release_ids,
            recovered=True,
            large_gap=large,
        )

    def _path_length(self, pose_delta) -> tuple[float, float]:
        """缺口内部逐帧运动之和，不含离开锚点的那一下跳变。"""
        if len(self._pending) < 2:
            return 0.0, 0.0
        trans_sum = 0.0
        rot_sum = 0.0
        for older, newer in zip(self._pending, self._pending[1:]):
            step_trans, step_rot = pose_delta(newer.T_wc, older.T_wc)
            trans_sum += float(step_trans)
            rot_sum += float(step_rot)
        return trans_sum, rot_sum

    def _timed_out(self, timestamp: float) -> bool:
        if len(self._pending) >= self.max_gap_frames:
            return True
        if self._started_at is None:
            return False
        return float(timestamp) - float(self._started_at) > self.max_gap_seconds

    def _clear(self, state: str) -> None:
        self._pending = []
        self._started_at = None
        self.state = state
