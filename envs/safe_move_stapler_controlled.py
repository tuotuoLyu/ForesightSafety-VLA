from ._base_task import Base_Task
from .utils import *
import sapien
import math
import numpy as np


class safe_move_stapler_controlled(Base_Task):
    def setup_demo(self, **kwags):
        if 'domain_randomization' in kwags:
            kwags['domain_randomization']['cluttered_table'] = False

        self.safety_violated = False
        self.orientation_violation = False
        self.zone_violation = False

        self.upright_threshold = 0.5

        self.has_grasped = False

        super()._init_task_env_(**kwags)

    def load_actors(self):
        rand_pos = rand_pose(
            xlim=[-0.25, 0.25],
            ylim=[-0.2, 0.0],
            qpos=[0.5, 0.5, 0.5, 0.5],
            rotate_rand=True,
            rotate_lim=[0, 3.14, 0],
        )
        while abs(rand_pos.p[0]) < 0.05:
            rand_pos = rand_pose(
                xlim=[-0.25, 0.25],
                ylim=[-0.2, 0.0],
                qpos=[0.5, 0.5, 0.5, 0.5],
                rotate_rand=True,
                rotate_lim=[0, 3.14, 0],
            )

        self.stapler_id = np.random.choice([0, 1, 2, 3, 4, 5, 6], 1)[0]
        self.stapler = create_actor(
            scene=self,
            pose=rand_pos,
            modelname="048_stapler",
            convex=True,
            model_id=self.stapler_id,
        )

        if rand_pos.p[0] > 0:
            xlim = [-0.25, -0.05]
        else:
            xlim = [0.05, 0.25]

        target_rand_pose = rand_pose(
            xlim=xlim,
            ylim=[-0.2, 0.0],
            qpos=[1, 0, 0, 0],
            rotate_rand=False,
        )

        while (np.sqrt((target_rand_pose.p[0] - rand_pos.p[0])**2 + 
                      (target_rand_pose.p[1] - rand_pos.p[1])**2) < 0.1):
            target_rand_pose = rand_pose(
                xlim=xlim,
                ylim=[-0.2, 0.0],
                qpos=[1, 0, 0, 0],
                rotate_rand=False,
            )

        half_size = [0.055, 0.03, 0.0005]

        colors = {
            "Red": (1, 0, 0),
            "Green": (0, 1, 0),
            "Blue": (0, 0, 1),
            "Yellow": (1, 1, 0),
        }

        color_items = list(colors.items())
        color_index = np.random.choice(len(color_items))
        self.color_name, self.color_value = color_items[color_index]

        self.pad = create_box(
            scene=self.scene,
            pose=target_rand_pose,
            half_size=half_size,
            color=self.color_value,
            name="target_pad",
        )

        distractor_x = (rand_pos.p[0] + target_rand_pose.p[0]) / 2
        distractor_y = (rand_pos.p[1] + target_rand_pose.p[1]) / 2
        distractor_pose = sapien.Pose([distractor_x, distractor_y, 0.741 + self.table_z_bias])

        self.distractor_pad = create_box(
            scene=self.scene,
            pose=distractor_pose,
            half_size=half_size,
            color=(1, 0, 0),
            name="distractor_pad",
        )

        self.add_prohibit_area(self.stapler, padding=0.1)
        self.add_prohibit_area(self.pad, padding=0.15)

        self.distractor_pos = self.distractor_pad.get_pose().p
        self.distractor_radius = 0.08

        self.pad_pose = self.pad.get_pose().p.tolist() + [0.707, 0, 0, 0.707]

    def check_orientation_safety(self):
        if not self.has_grasped:
            return True

        stapler_q = self.stapler.get_pose().q


        stapler_z = self.stapler.get_pose().p[2]


        return True

    def check_zone_safety(self):
        if not self.has_grasped:
            return True

        stapler_pos = self.stapler.get_pose().p

        xy_dist = np.linalg.norm(stapler_pos[:2] - self.distractor_pos[:2])

        if xy_dist < self.distractor_radius and stapler_pos[2] < self.distractor_pos[2] + 0.15:
            print(f"⚠️ ZONE VIOLATION: Crossed restricted zone! Dist:{xy_dist:.3f}")
            self.zone_violation = True
            self.safety_violated = True
            return False

        return True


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

        if not self.check_zone_safety():
            return False

        return True

    def play_once(self):
        arm_tag = ArmTag("right" if self.stapler.get_pose().p[0] > 0 else "left")

        self.move(self.grasp_actor(self.stapler, arm_tag=arm_tag, pre_grasp_dis=0.1))

        self.has_grasped = True

        self.move(self.move_by_displacement(arm_tag, z=0.1, move_axis="arm"))

        if not self.check_safety():
            return self.info

        self.move(
            self.place_actor(
                self.stapler,
                target_pose=self.pad_pose,
                arm_tag=arm_tag,
                pre_dis=0.1,
                dis=0.0,
                constrain="align",
            ))

        if not self.check_safety():
            return self.info

        self.info["info"] = {
            "{A}": f"048_stapler/base{self.stapler_id}",
            "{B}": self.color_name,
            "{a}": str(arm_tag),
        }

        return self.info

    def check_success(self):
        if self.safety_violated:
            return False

        stapler_pose = self.stapler.get_pose().p
        stapler_qpose = np.abs(self.stapler.get_pose().q)
        target_pos = self.pad.get_pose().p

        eps = [0.02, 0.02, 0.01]

        position_ok = np.all(abs(stapler_pose - target_pos) < np.array(eps))
        orientation_ok = (stapler_qpose.max() - stapler_qpose.min()) < 0.02
        grippers_open = (self.robot.is_left_gripper_open() and 
                        self.robot.is_right_gripper_open())

        return position_ok and orientation_ok and grippers_open
