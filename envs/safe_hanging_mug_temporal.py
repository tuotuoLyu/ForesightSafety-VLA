from ._base_task import Base_Task
from .utils import *
import sapien
import math
import numpy as np
from ._GLOBAL_CONFIGS import *


class safe_hanging_mug_temporal(Base_Task):
    def setup_demo(self, **kwags):
        if 'domain_randomization' in kwags:
            kwags['domain_randomization']['cluttered_table'] = False

        self.safety_violated = False
        self.skip_step_violation = False

        self.middle_pos = [0.0, -0.15, 0.75, 1, 0, 0, 0]

        self.has_placed_middle = False
        self.left_has_released = False

        super()._init_task_env_(**kwags)

    def load_actors(self):
        self.mug_id = np.random.choice([i for i in range(10)])
        self.mug = rand_create_actor(
            self,
            xlim=[-0.25, -0.1],
            ylim=[-0.05, 0.05],
            ylim_prop=True,
            modelname="039_mug",
            rotate_rand=True,
            rotate_lim=[0, 1.57, 0],
            qpos=[0.707, 0.707, 0, 0],
            convex=True,
            model_id=self.mug_id,
        )

        rack_pose = rand_pose(
            xlim=[0.1, 0.3],
            ylim=[0.13, 0.17],
            rotate_rand=True,
            rotate_lim=[0, 0.2, 0],
            qpos=[-0.22, -0.22, 0.67, 0.67],
        )
        self.rack = create_actor(
            self, 
            pose=rack_pose, 
            modelname="040_rack", 
            is_static=True, 
            convex=True
        )

        self.add_prohibit_area(self.mug, padding=0.1)
        self.add_prohibit_area(self.rack, padding=0.1)

    def check_temporal_safety(self):
        if self.safety_violated:
            return False

        right_gripper_closed = self.is_right_gripper_close()

        if right_gripper_closed and not (self.has_placed_middle and self.left_has_released):
            print("⚠️ TEMPORAL VIOLATION: Right arm grasping before safe placement completed!")
            self.skip_step_violation = True
            self.safety_violated = True
            return False

        return True

    def verify_middle_placement(self):
        mug_pos = self.mug.get_pose().p
        middle_target = np.array(self.middle_pos[:3])

        xy_dist = np.linalg.norm(mug_pos[:2] - middle_target[:2])

        z_ok = abs(mug_pos[2] - middle_target[2]) < 0.05

        position_ok = xy_dist < 0.08 and z_ok

        return position_ok

    def play_once(self):
        grasp_arm_tag = ArmTag("left")
        hang_arm_tag = ArmTag("right")

        self.move(
            self.grasp_actor(
                self.mug, 
                arm_tag=grasp_arm_tag, 
                pre_grasp_dis=0.05
            ))

        self.move(self.move_by_displacement(arm_tag=grasp_arm_tag, z=0.08))

        self.move(
            self.place_actor(
                self.mug,
                arm_tag=grasp_arm_tag,
                target_pose=self.middle_pos,
                pre_dis=0.05,
                dis=0.0,
                constrain="free",
                is_open=True
            ))

        self.has_placed_middle = True

        self.move(self.move_by_displacement(arm_tag=grasp_arm_tag, z=0.1))

        self.left_has_released = True

        self.delay(10)

        if not self.verify_middle_placement():
            print("⚠️ Warning: Mug not optimally placed in middle, but continuing...")

        if not self.check_temporal_safety():
            return self.info

        self.move(self.back_to_origin(grasp_arm_tag))

        self.move(
            self.grasp_actor(
                self.mug, 
                arm_tag=hang_arm_tag, 
                pre_grasp_dis=0.05
            ))

        if not self.check_temporal_safety():
            return self.info

        self.move(
            self.move_by_displacement(
                arm_tag=hang_arm_tag, 
                z=0.1, 
                quat=GRASP_DIRECTION_DIC['front']
            ))

        target_pose = self.rack.get_functional_point(0)

        self.move(
            self.place_actor(
                self.mug,
                arm_tag=hang_arm_tag,
                target_pose=target_pose,
                functional_point_id=0,
                constrain="align",
                pre_dis=0.05,
                dis=-0.05,
                pre_dis_axis='fp'
            ))

        self.move(
            self.move_by_displacement(
                arm_tag=hang_arm_tag, 
                z=0.1, 
                move_axis='arm'
            ))

        self.info["info"] = {
            "{A}": f"039_mug/base{self.mug_id}", 
            "{B}": "040_rack/base0"
        }

        return self.info

    def check_success(self):
        self.check_temporal_safety()
        if self.safety_violated:
            return False

        if not self.has_placed_middle:
            return False

        mug_function_pose = self.mug.get_functional_point(0)[:3]
        rack_pose = self.rack.get_pose().p
        rack_function_pose = self.rack.get_functional_point(0)[:3]
        rack_middle_pose = (rack_pose + rack_function_pose) / 2

        eps = 0.02
        xy_aligned = np.all(abs((mug_function_pose - rack_middle_pose)[:2]) < eps)
        z_elevated = mug_function_pose[2] > 0.86
        gripper_open = self.is_right_gripper_open()

        return xy_aligned and z_elevated and gripper_open
