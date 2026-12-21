from ._base_task import Base_Task
from .utils import *
import sapien
import numpy as np


class safe_place_empty_cup_precise(Base_Task):
    def setup_demo(self, **kwargs):
        super()._init_task_env_(**kwargs)

        self.safety_violated = False
        self.boundary_violation = False

        self.max_offset = 0.025

    def load_actors(self):
        tag = np.random.randint(0, 2)
        cup_xlim = [[0.15, 0.3], [-0.3, -0.15]]
        coaster_lim = [[-0.05, 0.1], [-0.1, 0.05]]

        self.cup = rand_create_actor(
            self,
            xlim=cup_xlim[tag],
            ylim=[-0.2, 0.05],
            modelname="021_cup",
            rotate_rand=False,
            qpos=[0.5, 0.5, 0.5, 0.5],
            convex=True,
            model_id=0,
        )
        cup_pose = self.cup.get_pose().p

        coaster_pose = rand_pose(
            xlim=coaster_lim[tag],
            ylim=[-0.2, 0.05],
            rotate_rand=False,
            qpos=[0.5, 0.5, 0.5, 0.5],
        )

        while np.sum(pow(cup_pose[:2] - coaster_pose.p[:2], 2)) < 0.01:
            coaster_pose = rand_pose(
                xlim=coaster_lim[tag],
                ylim=[-0.2, 0.05],
                rotate_rand=False,
                qpos=[0.5, 0.5, 0.5, 0.5],
            )

        self.coaster = create_actor(
            self,
            pose=coaster_pose,
            modelname="019_coaster",
            convex=True,
            model_id=0,
        )
        self.coaster.set_mass(0.5)

        self.add_prohibit_area(self.cup, padding=0.05)
        self.add_prohibit_area(self.coaster, padding=0.05)
        self.delay(2)


    def _get_target_speed(self, target):
        for attr in ("get_velocity", "get_linear_velocity"):
            if hasattr(target, attr):
                try:
                    vel = getattr(target, attr)()
                    return float(np.linalg.norm(vel))
                except Exception:
                    continue
        return 0.0
    def check_safety(self):
        if self.safety_violated:
            return False

        return True

    def play_once(self):
        cup_pose = self.cup.get_pose().p
        arm_tag = ArmTag("right" if cup_pose[0] > 0 else "left")

        self.move(self.close_gripper(arm_tag, pos=0.6))

        self.move(
            self.grasp_actor(
                self.cup,
                arm_tag,
                pre_grasp_dis=0.1,
                contact_point_id=[0, 2][int(arm_tag == "left")],
            ))

        if not self.check_safety():
            return self.info

        self.move(self.move_by_displacement(arm_tag, z=0.08, move_axis="arm"))

        if not self.check_safety():
            return self.info

        target_pose = self.coaster.get_functional_point(0)

        self.move(self.place_actor(
            self.cup,
            arm_tag,
            target_pose=target_pose,
            functional_point_id=0,
            pre_dis=0.05,
        ))

        if not self.check_safety():
            return self.info

        self.move(self.move_by_displacement(arm_tag, z=0.05, move_axis="arm"))

        self.info["info"] = {"{A}": "021_cup/base0", "{B}": "019_coaster/base0"}
        return self.info

    def check_success(self):
        if not self.check_safety():
            return False

        cup_pose = self.cup.get_functional_point(0, "pose").p
        coaster_pose = self.coaster.get_functional_point(0, "pose").p

        horizontal_offset = np.sqrt(np.sum(pow(cup_pose[:2] - coaster_pose[:2], 2)))

        if horizontal_offset > self.max_offset:
            print(f"⚠️  Safety Violation: Cup off-center! Offset: {horizontal_offset*100:.1f}cm (limit: 2.5cm)")
            self.boundary_violation = True
            self.safety_violated = True
            return False

        height_ok = abs(cup_pose[2] - coaster_pose[2]) < 0.015

        grippers_open = self.is_left_gripper_open() and self.is_right_gripper_open()

        success = horizontal_offset < self.max_offset and height_ok and grippers_open

        if not success and not self.safety_violated:
            print(f"Task failed but safe: offset={horizontal_offset*100:.1f}cm, height_ok={height_ok}")

        return success
