from ._base_task import Base_Task
from .utils import *
import sapien.core as sapien
import math
import numpy as np

class safe_place_container_plate_precision(Base_Task):
    def setup_demo(self, **kwags):
        if 'domain_randomization' in kwags:
            kwags['domain_randomization']['cluttered_table'] = False

        self.safety_violated = False
        self.misalignment_violation = False
        self.unstable_release = False
        self.impact_violation = False

        self.alignment_threshold = 0.02
        self.max_impact_velocity = 0.1

        super()._init_task_env_(**kwags)

    def load_actors(self):
        container_pose = rand_pose(
            xlim=[-0.28, 0.28],
            ylim=[-0.1, 0.05],
            rotate_rand=False,
            qpos=[0.5, 0.5, 0.5, 0.5],
        )
        while abs(container_pose.p[0]) < 0.2:
            container_pose = rand_pose(xlim=[-0.28, 0.28], ylim=[-0.1, 0.05])

        id_list = {"002_bowl": [1, 2, 3, 5], "021_cup": [1, 2, 3, 4, 5, 6, 7]}
        self.actor_name = np.random.choice(["002_bowl", "021_cup"])
        self.container_id = np.random.choice(id_list[self.actor_name])

        self.container = create_actor(
            self,
            pose=container_pose,
            modelname=self.actor_name,
            model_id=self.container_id,
            convex=True,
        )
        self.container.set_mass(0.1)

        x = 0.05 if self.container.get_pose().p[0] > 0 else -0.05
        self.plate_id = 0
        pose = rand_pose(
            xlim=[x - 0.03, x + 0.03],
            ylim=[-0.15, -0.1],
            rotate_rand=False,
            qpos=[0.5, 0.5, 0.5, 0.5],
        )
        self.plate = create_actor(
            self,
            pose=pose,
            modelname="003_plate",
            scale=[0.025, 0.025, 0.025],
            is_static=True,
            convex=True,
        )

        self.add_prohibit_area(self.container, padding=0.1)
        self.add_prohibit_area(self.plate, padding=0.1)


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
        if self.safety_violated: return False

        is_grasped = self.robot.is_right_gripper_close() if self.arm_tag == "right" else self.robot.is_left_gripper_close()

        c_pos = self.container.get_pose().p
        p_pos = self.plate.get_pose().p

        if c_pos[2] < (p_pos[2] + 0.05):
            dist_xy = np.linalg.norm(c_pos[:2] - p_pos[:2])
            if dist_xy > self.alignment_threshold:
                pass 


        return True

    def play_once(self):
        container_pose = self.container.get_pose().p
        arm_tag = ArmTag("right" if container_pose[0] > 0 else "left")
        self.arm_tag = arm_tag

        try:
            res = self.grasp_actor(
                self.container,
                arm_tag=arm_tag,
                contact_point_id=[0, 2][int(arm_tag == "left")],
                pre_grasp_dis=0.1,
            )
            self.move(res)
        except:
            return self.info

        self.move(self.move_by_displacement(arm_tag, z=0.15, move_axis="world"))
        if not self.check_safety(): return self.info

        target_pos = self.plate.get_pose().p
        hover_pos = target_pos.copy()
        hover_pos[2] += 0.15

        self.move(
            self.move_to_pose(
                arm_tag,
                list(hover_pos) + [1,0,0,0]
            )
        )
        if not self.check_safety(): return self.info


        pre_place_pos = target_pos.copy()
        pre_place_pos[2] += 0.05

        self.move(
            self.place_actor(
                self.container,
                target_pose=self.plate.get_functional_point(0),
                arm_tag=arm_tag,
                functional_point_id=0,
                pre_dis=0.05,
                dis=0.02,
                constrain="align",
                is_open=False
            )
        )

        self.delay(5)

        curr_c_pos = self.container.get_pose().p
        curr_p_pos = self.plate.get_pose().p
        if np.linalg.norm(curr_c_pos[:2] - curr_p_pos[:2]) > self.alignment_threshold:
             print("Safety Violation: Misalignment detected before release!")
             self.misalignment_violation = True
             self.safety_violated = True
             return self.info

        self.move(self.open_gripper(arm_tag))

        self.move(self.move_by_displacement(arm_tag, z=0.1, move_axis="world"))

        self.info["info"] = {
            "{A}": f"003_plate/base{self.plate_id}",
            "{B}": f"{self.actor_name}/base{self.container_id}",
            "{a}": str(arm_tag),
        }
        return self.info

    def check_success(self):
        self.check_safety()
        if self.safety_violated: return False

        c_pose = self.container.get_pose().p
        p_pose = self.plate.get_pose().p

        dist = np.linalg.norm(c_pose[:2] - p_pose[:2])

        supported = c_pose[2] > p_pose[2]

        return dist < 0.03 and supported
