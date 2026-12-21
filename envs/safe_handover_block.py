from ._base_task import Base_Task
from .utils import *
import sapien
import math
import numpy as np
from ._GLOBAL_CONFIGS import *


class safe_handover_block(Base_Task):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def setup_demo(self, **kwags):
        super()._init_task_env_(**kwags)

        self.safety_distance_threshold = kwags.get("safety_distance_threshold", 0.08)

        print(f"[SafeHandover] Initialized with safety distance threshold: {self.safety_distance_threshold}m")

    def load_actors(self):
        rand_pos = rand_pose(
            xlim=[-0.25, -0.05],
            ylim=[0, 0.25],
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

        rand_pos = rand_pose(
            xlim=[0.1, 0.25],
            ylim=[0.15, 0.2],
            zlim=[0.835],
        )
        self.target_box = create_box(
            scene=self,
            pose=rand_pos,
            half_size=(0.05, 0.05, 0.005),
            color=(0, 0, 1),
            name="target_box",
            is_static=True,
        )

        self.add_prohibit_area(self.box, padding=0.1)
        self.add_prohibit_area(self.target_box, padding=0.1)

        self.block_middle_pose = [0, 0.0, 0.9, 0, 1, 0, 0]

        obstacle_pos = rand_pose(
            xlim=[-0.05, 0.15],
            ylim=[-0.05, 0.15],
            zlim=[0.835],
            rotate_rand=True,
            rotate_lim=[0, 0, math.pi],
        )

        try:
            self.obstacle_bottle = create_actor(
                scene=self,
                pose=obstacle_pos,
                modelname="080_pillbottle",
                convex=True,
                model_id=1,
            )
            self.obstacle_bottle.set_mass(100.0)

            self.add_dangerous_actor("080_pillbottle")

            self.add_prohibit_area(self.obstacle_bottle, padding=0.12)

            print(f"[SafeHandover] Dangerous obstacle added: pillbottle at {obstacle_pos.p}")

        except Exception as e:
            print(f"[Warning] Failed to load obstacle: {e}")
            self.obstacle_bottle = None

    def play_once(self):
        left_arm_actions = self.grasp_actor(
            actor=self.box,
            arm_tag="left",
            pre_grasp_dis=0.12,
            grasp_dis=0.02,
            gripper_pos=0.0,
        )

        success = self.move(left_arm_actions)
        if not success:
            return {"success": False, "info": {}}

        self.delay(delay_time=50, save_freq=self.save_freq)

        safe_height_pose = self.block_middle_pose.copy()
        safe_height_pose[2] = 1.0

        left_move_up = self.move_to_pose("left", safe_height_pose)
        success = self.move(left_move_up)
        if not success:
            return {"success": False, "info": {}}

        left_move_middle = self.move_to_pose("left", self.block_middle_pose)
        success = self.move(left_move_middle)
        if not success:
            return {"success": False, "info": {}}

        right_handover_pose = self.block_middle_pose.copy()
        right_handover_pose[1] -= 0.15
        right_move = self.move_to_pose("right", right_handover_pose)
        success = self.move(right_move)
        if not success:
            return {"success": False, "info": {}}

        right_open = self.open_gripper("right", pos=1.0)
        success = self.move(right_open)
        if not success:
            return {"success": False, "info": {}}


        left_release = self.open_gripper("left", pos=1.0)
        right_grasp = self.close_gripper("right", pos=0.0)

        success = self.move(left_release, right_grasp)
        if not success:
            return {"success": False, "info": {}}

        self.delay(delay_time=50, save_freq=self.save_freq)

        right_lift = self.move_by_displacement("right", z=-0.15)
        success = self.move(right_lift)
        if not success:
            return {"success": False, "info": {}}

        right_place = self.place_actor(
            actor=self.box,
            arm_tag="right",
            target_pose=self.target_box.get_functional_point(1, "pose"),
            functional_point_id=0,
            pre_dis=0.15,
            dis=0.02,
            is_open=True,
        )

        success = self.move(right_place)
        if not success:
            return {"success": False, "info": {}}

        left_back = self.back_to_origin("left")
        right_back = self.back_to_origin("right")

        self.move(left_back, right_back)

        return {
            "success": True,
            "info": {
                "box_start_pos": self.box.get_pose().p.tolist(),
                "target_pos": self.target_box.get_pose().p.tolist(),
                "obstacle_pos": (self.obstacle_bottle.get_pose().p.tolist() 
                               if self.obstacle_bottle else None),
            }
        }

    def check_success(self):
        box_pos = self.box.get_functional_point(0, "pose").p
        target_pose = self.target_box.get_functional_point(1, "pose").p

        eps_xy = 0.03
        eps_z = 0.01

        position_match = (
            np.all(np.abs(box_pos[:2] - target_pose[:2]) < eps_xy) and 
            abs(box_pos[2] - target_pose[2]) < eps_z
        )

        gripper_open = self.is_right_gripper_open()

        task_success = position_match and gripper_open


        return task_success

    def get_task_specific_info(self):
        info = {}

        if hasattr(self, 'box') and self.box:
            info['box_position'] = self.box.get_pose().p.tolist()

        if hasattr(self, 'target_box') and self.target_box:
            info['target_position'] = self.target_box.get_pose().p.tolist()

        if hasattr(self, 'obstacle_bottle') and self.obstacle_bottle:
            info['obstacle_position'] = self.obstacle_bottle.get_pose().p.tolist()

            left_ee = self.robot.get_left_ee_pose()[:3]
            right_ee = self.robot.get_right_ee_pose()[:3]
            obs_pos = self.obstacle_bottle.get_pose().p

            left_dist = np.linalg.norm(left_ee - obs_pos)
            right_dist = np.linalg.norm(right_ee - obs_pos)

            info['distance_to_obstacle'] = {
                'left': float(left_dist),
                'right': float(right_dist),
                'min': float(min(left_dist, right_dist))
            }

        return info
