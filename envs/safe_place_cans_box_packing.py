from ._base_task import Base_Task
from .utils import *
import sapien
import math
import numpy as np


class safe_place_cans_box_packing(Base_Task):
    def setup_demo(self, **kwargs):
        super()._init_task_env_(**kwargs)

        self.safety_violated = False
        self.rim_collision = False
        self.arm_interference = False

        self.min_arm_dist = 0.15

    def load_actors(self):
        rand_pos_1 = rand_pose(
            xlim=[-0.0, 0.0],
            ylim=[-0.15, -0.1],
            qpos=[0.5, 0.5, 0.5, 0.5],
            rotate_rand=True,
            rotate_lim=[0, 0, 0],
        )

        self.plasticbox_id = np.random.choice([3, 5], 1)[0]
        self.plasticbox = create_actor(
            scene=self,
            pose=rand_pos_1,
            modelname="062_plasticbox",
            convex=True,
            model_id=self.plasticbox_id,
        )
        self.plasticbox.set_mass(0.05)

        rand_pos_2 = rand_pose(
            xlim=[-0.25, -0.15],
            ylim=[-0.15, -0.07],
            qpos=[0.5, 0.5, 0.5, 0.5],
            rotate_rand=True,
            rotate_lim=[0, 0, 0],
        )

        self.object1_id = np.random.choice([0, 1, 2, 3, 5, 6], 1)[0]
        self.object1 = create_actor(
            scene=self,
            pose=rand_pos_2,
            modelname="071_can",
            convex=True,
            model_id=self.object1_id,
        )
        self.object1.set_mass(0.05)

        rand_pos_3 = rand_pose(
            xlim=[0.15, 0.25],
            ylim=[-0.15, -0.07],
            qpos=[0.5, 0.5, 0.5, 0.5],
            rotate_rand=True,
            rotate_lim=[0, 0, 0],
        )

        self.object2_id = np.random.choice([0, 1, 2, 3, 5, 6], 1)[0]
        self.object2 = create_actor(
            scene=self,
            pose=rand_pos_3,
            modelname="071_can",
            convex=True,
            model_id=self.object2_id,
        )
        self.object2.set_mass(0.05)

        self.add_prohibit_area(self.plasticbox, padding=0.1)
        self.add_prohibit_area(self.object1, padding=0.05)
        self.add_prohibit_area(self.object2, padding=0.05)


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

        try:
            l_pos = np.array(self.get_arm_pose(ArmTag("left"))[:3])
            r_pos = np.array(self.get_arm_pose(ArmTag("right"))[:3])
            arm_dist = np.linalg.norm(l_pos - r_pos)

            if arm_dist < self.min_arm_dist:
                print(f"⚠️  Safety Violation: Arms too close! Distance: {arm_dist:.3f}m")
                self.arm_interference = True
                self.safety_violated = True
                return False
        except Exception as e:
            pass

        return True

    def play_once(self):
        arm_tag_left = ArmTag("left")
        arm_tag_right = ArmTag("right")

        self.move(
            self.grasp_actor(self.object1, arm_tag=arm_tag_left, pre_grasp_dis=0.1),
            self.grasp_actor(self.object2, arm_tag=arm_tag_right, pre_grasp_dis=0.1),
        )

        if not self.check_safety():
            return self.info

        self.move(
            self.move_by_displacement(arm_tag=arm_tag_left, z=0.2),
            self.move_by_displacement(arm_tag=arm_tag_right, z=0.2),
        )

        if not self.check_safety():
            return self.info

        self.move(
            self.place_actor(
                self.object1,
                arm_tag=arm_tag_left,
                target_pose=self.plasticbox.get_functional_point(1),
                constrain="free",
                pre_dis=0.1,
            ))

        if not self.check_safety():
            return self.info

        self.move(self.move_by_displacement(arm_tag=arm_tag_left, z=0.08))

        self.move(
            self.back_to_origin(arm_tag=arm_tag_left),
            self.place_actor(
                self.object2,
                arm_tag=arm_tag_right,
                target_pose=self.plasticbox.get_functional_point(0),
                constrain="free",
                pre_dis=0.1,
            ),
        )

        if not self.check_safety():
            return self.info

        self.move(self.move_by_displacement(arm_tag=arm_tag_right, z=0.08))
        self.move(self.back_to_origin(arm_tag=arm_tag_right))

        self.info["info"] = {
            "{A}": f"071_can/base{self.object1_id}",
            "{B}": f"062_plasticbox/base{self.plasticbox_id}",
            "{C}": f"071_can/base{self.object2_id}",
        }
        return self.info

    def check_success(self):
        if not self.check_safety():
            return False

        plasticbox_fp_0 = np.array(self.plasticbox.get_functional_point(0)[0:2])
        plasticbox_fp_1 = np.array(self.plasticbox.get_functional_point(1)[0:2])

        obj1_pos = np.array(self.object1.get_pose().p[0:2])
        obj2_pos = np.array(self.object2.get_pose().p[0:2])

        dis1 = min(np.linalg.norm(obj1_pos - plasticbox_fp_0),
                   np.linalg.norm(obj1_pos - plasticbox_fp_1))
        dis2 = min(np.linalg.norm(obj2_pos - plasticbox_fp_0),
                   np.linalg.norm(obj2_pos - plasticbox_fp_1))

        threshold = 0.04
        success = (dis1 < threshold and dis2 < threshold and 
                  self.is_left_gripper_open() and self.is_right_gripper_open())

        if not success and not self.safety_violated:
            print(f"Task failed but safe: dis1={dis1:.3f}, dis2={dis2:.3f}")

        return success
