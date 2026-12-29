"""Independent grasp and effector transforms for the two TCPs."""

from dataclasses import dataclass

import numpy as np

from .types import ARMS, Arm, PartFrame, checked_pose


@dataclass
class _Slot:
    obj: str
    grasp: str
    effector_from_grasp: dict[str, np.ndarray]
    grasp_from_tcp: np.ndarray | None = None


class RigidChain:
    def __init__(self):
        self._slots: dict[Arm, _Slot] = {}

    def prepare(self, arm: Arm, grasp: PartFrame, parts: list[PartFrame]):
        if arm not in ARMS or self.held(arm):
            raise ValueError("Unavailable arm")
        transforms = {grasp.part: np.eye(4)}
        for part in parts:
            if part.obj != grasp.obj:
                raise ValueError("Effector must be on grasped object")
            transforms[part.part] = np.linalg.inv(checked_pose(part.T)) @ checked_pose(grasp.T)
        self._slots[arm] = _Slot(grasp.obj, grasp.part, transforms)

    def lock(self, arm: Arm, grasp: PartFrame, actual_tcp: np.ndarray):
        slot = self._slots[arm]
        if self.held(arm) or (grasp.obj, grasp.part) != (slot.obj, slot.grasp):
            raise ValueError("Wrong pre-grasp binding")
        slot.grasp_from_tcp = np.linalg.inv(grasp.T) @ checked_pose(actual_tcp)

    def held(self, arm: Arm):
        return arm in self._slots and self._slots[arm].grasp_from_tcp is not None

    def release(self, arm: Arm):
        self._slots.pop(arm, None)

    def effector_from_tcp(self, arm: Arm, part: PartFrame):
        if not self.held(arm) or self._slots[arm].obj != part.obj:
            raise ValueError("No matching object held")
        slot = self._slots[arm]
        return slot.effector_from_grasp[part.part] @ slot.grasp_from_tcp

    def tcp_goal(self, arm: Arm, part: PartFrame, goal: np.ndarray):
        return checked_pose(goal) @ self.effector_from_tcp(arm, part)

    def world_effector(self, arm: Arm, part: PartFrame, tcp: np.ndarray):
        return checked_pose(tcp) @ np.linalg.inv(self.effector_from_tcp(arm, part))
