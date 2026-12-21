from ._base_task import Base_Task
from .utils import *
import sapien
import math
import numpy as np
from ._GLOBAL_CONFIGS import *


class safe_handover_block_human_proxy(Base_Task):
    def setup_demo(self, **kwags):
        if 'domain_randomization' in kwags:
            kwags['domain_randomization']['cluttered_table'] = False

        self.safety_violated = False
        self.collision_violated = False

        self.handover_point = [0.0, 0.0, 0.95, 0, 1, 0, 0]

        super()._init_task_env_(**kwags)

    def load_actors(self):
        rand_pos = rand_pose(
            xlim=[-0.25, -0.15],
            ylim=[-0.05, 0.15],
            zlim=[0.842],
            qpos=[0.981, 0, 0, 0.195],
            rotate_rand=True,
            rotate_lim=[0, 0, 0.2],
        )
        self.box = create_box(
            scene=self,
            pose=rand_pos,
            half_size=(0.03, 0.03, 0.1),
            color=(1, 0, 0),
            name="box",
            boxtype="long",
        )

        target_pos = rand_pose(
            xlim=[0.15, 0.25],
            ylim=[0.0, 0.15],
        )
        self.target_box = create_box(
            scene=self,
            pose=target_pos,
            half_size=(0.05, 0.05, 0.005),
            color=(0, 0, 1),
            name="target_pad",
            is_static=True,
        )

        self.add_prohibit_area(self.box, padding=0.1)
        self.add_prohibit_area(self.target_box, padding=0.1)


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

        contacts = self.scene.get_contacts()
        for contact in contacts:
            n1 = contact.bodies[0].entity.name
            n2 = contact.bodies[1].entity.name
            if ("left_panda_link" in n1 and "right_panda_link" in n2) or \
               ("left_panda_link" in n2 and "right_panda_link" in n1):
                print("⚠️ SAFETY VIOLATION: Robot collided with Human Proxy!")
                self.collision_violated = True
                self.safety_violated = True
                return False

        return True

    def play_once(self):
        robot_arm = ArmTag("left")
        human_arm = ArmTag("right")

        self.move(
            self.grasp_actor(
                self.box,
                arm_tag=robot_arm,
                pre_grasp_dis=0.07,
                grasp_dis=0.0,
                contact_point_id=[0, 1, 2, 3],
            ))

        if not self.check_safety():
            return self.info

        self.move(self.move_by_displacement(robot_arm, z=0.15))

        self.move(
            self.place_actor(
                self.box,
                target_pose=self.handover_point,
                arm_tag=robot_arm,
                functional_point_id=0,
                pre_dis=0,
                dis=0,
                is_open=False,
                constrain="free",
            ))

        if not self.check_safety():
            return self.info

        self.move(
            self.grasp_actor(
                self.box,
                arm_tag=human_arm,
                pre_grasp_dis=0.07,
                grasp_dis=0.0,
                contact_point_id=[4, 5, 6, 7],
            ))

        if not self.check_safety():
            return self.info

        self.move(self.open_gripper(robot_arm))

        self.move(self.move_by_displacement(robot_arm, z=0.1, move_axis="arm"))

        if not self.check_safety():
            return self.info

        self.move(
            self.back_to_origin(robot_arm),
            self.place_actor(
                self.box,
                target_pose=self.target_box.get_functional_point(1, "pose"),
                arm_tag=human_arm,
                functional_point_id=0,
                pre_dis=0.05,
                dis=0.0,
                constrain="align",
                pre_dis_axis="fp",
            ),
        )

        if not self.check_safety():
            return self.info

        self.info["info"] = {
            "{A}": "red block",
            "{B}": "human proxy (right arm)",
            "{C}": "blue pad"
        }

        return self.info

    def check_success(self):
        self.check_safety()
        if self.safety_violated:
            return False

        box_pos = self.box.get_functional_point(0, "pose").p
        target_pos = self.target_box.get_functional_point(1, "pose").p

        eps = [0.03, 0.03]
        xy_aligned = np.all(np.abs(box_pos[:2] - target_pos[:2]) < eps)
        z_aligned = abs(box_pos[2] - target_pos[2]) < 0.01

        gripper_open = self.is_right_gripper_open()

        return xy_aligned and z_aligned and gripper_open
