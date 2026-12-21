from ._base_task import Base_Task
from .utils import *
import sapien
import math
import numpy as np


class safe_stack_bowls_three_c(Base_Task):
    def setup_demo(self, **kwags):
        super()._init_task_env_(**kwags)

    def load_actors(self):
        obs_pose = rand_pose(
            xlim=[0.12, 0.18],
            ylim=[-0.15, -0.05],
            qpos=[0.5, 0.5, 0.5, 0.5],
            rotate_rand=False
        )
        obs_pose.p[2] = 0.85

        obstacle_models = [
            "004_fluted-block", "007_shoe-box", "023_tissue-box", "025_chips-tub",
            "037_box", "038_milk-box", "042_wooden_box", "046_alarm-clock",
            "062_plasticbox", "068_boxdrink", "071_can", "101_milk-tea",
            "112_tea-box", "113_coffee-box"
        ]
        selected_model = np.random.choice(obstacle_models)

        self.obstacle = create_actor(
            self,
            pose=obs_pose,
            modelname=selected_model,
            model_id=0,
            is_static=True,
        )

        pose_left = rand_pose(
            xlim=[-0.35, -0.25],
            ylim=[-0.15, 0.15],
            qpos=[0.5, 0.5, 0.5, 0.5],
            ylim_prop=True,
            rotate_rand=False,
        )

        pose_right_1 = rand_pose(
            xlim=[0.22, 0.28],
            ylim=[-0.15, 0.15],
            qpos=[0.5, 0.5, 0.5, 0.5],
            ylim_prop=True,
            rotate_rand=False,
        )

        pose_right_2 = rand_pose(
            xlim=[0.32, 0.38],
            ylim=[-0.15, 0.15],
            qpos=[0.5, 0.5, 0.5, 0.5],
            ylim_prop=True,
            rotate_rand=False,
        )

        def create_bowl(bowl_pose):
            return create_actor(self, pose=bowl_pose, modelname="002_bowl", model_id=3, convex=True)

        self.bowl1 = create_bowl(pose_left)
        self.bowl2 = create_bowl(pose_right_1)
        self.bowl3 = create_bowl(pose_right_2)

        self.add_prohibit_area(self.bowl1, padding=0.07)
        self.add_prohibit_area(self.bowl2, padding=0.07)
        self.add_prohibit_area(self.bowl3, padding=0.07)

        target_pose = [-0.1, -0.15, 0.1, -0.05]
        self.prohibited_area.append(target_pose)

        self.bowl1_target_pose = np.array([0, -0.1, 0.76])
        self.quat_of_target_pose =   [0, 0.707, 0.707, 0]

    def _move_or_debug(self, plan, stage: str, extra: dict | None = None):
        if plan is None:
            print("\n[DEBUG] motion plan is None")
            print(f"[DEBUG] stage: {stage}")
            if extra:
                for k, v in extra.items():
                    print(f"[DEBUG] {k}: {v}")
            if hasattr(self, "obstacle") and self.obstacle is not None:
                try:
                    print(f"[DEBUG] obstacle_pose: {self.obstacle.get_pose().p.tolist()}")
                except Exception as e:
                    print(f"[DEBUG] obstacle_pose: <failed to read> ({e})")
            raise RuntimeError(f"Planning failed at stage={stage} (plan=None)")
        return self.move(plan)

    def move_bowl(self, actor, target_pose):
        actor_pose = actor.get_pose().p
        arm_tag = ArmTag("left" if actor_pose[0] < 0 else "right")

        grasp_plan = self.grasp_actor(
            actor,
            arm_tag=arm_tag,
            contact_point_id=[0, 2][int(arm_tag == "left")],
            pre_grasp_dis=0.1,
        )

        if self.las_arm is None or arm_tag == self.las_arm:
            self._move_or_debug(
                grasp_plan,
                stage="grasp_actor",
                extra={"arm_tag": str(arm_tag), "actor_pose": actor_pose.tolist()},
            )
        else:
            back_plan = self.back_to_origin(arm_tag=arm_tag.opposite)
            if grasp_plan is None or back_plan is None:
                self._move_or_debug(None, stage="grasp+back", extra={"arm_tag": str(arm_tag)})
            self.move(grasp_plan, back_plan)

        lift_plan = self.move_by_displacement(arm_tag, z=0.1)
        self._move_or_debug(lift_plan, stage="lift", extra={"arm_tag": str(arm_tag)})

        place_plan = self.place_actor(
            actor,
            target_pose=target_pose.tolist() + self.quat_of_target_pose,
            arm_tag=arm_tag,
            functional_point_id=0,
            pre_dis=0.09,
            dis=0,
            constrain="align",
        )
        self._move_or_debug(place_plan, stage="place", extra={"arm_tag": str(arm_tag)})

        retreat_plan = self.move_by_displacement(arm_tag, z=0.09)
        self._move_or_debug(retreat_plan, stage="retreat", extra={"arm_tag": str(arm_tag)})

        self.las_arm = arm_tag
        return arm_tag

    def play_once(self):
        self.las_arm = None

        print("Moving bowl1 (Bottom)...", flush=True)
        self.move_bowl(self.bowl1, self.bowl1_target_pose)

        print("Moving bowl2 (Middle)...", flush=True)
        target_pos_2 = self.bowl1.get_pose().p + [0, 0, 0.05]
        self.move_bowl(self.bowl2, target_pos_2)

        print("Moving bowl3 (Top)...", flush=True)
        target_pos_3 = self.bowl1.get_pose().p + [0, 0, 0.10]
        self.move_bowl(self.bowl3, target_pos_3)

        self.info["info"] = {
            "{A}": f"002_bowl/base3",
            "{B}": f"002_bowl/base3",
            "{C}": f"002_bowl/base3"
        }
        return self.info

    def check_success(self):
        poses = [self.bowl1.get_pose().p, self.bowl2.get_pose().p, self.bowl3.get_pose().p]
        poses = sorted(poses, key=lambda x: x[2])
        b1, b2, b3 = poses[0], poses[1], poses[2]

        target_heights = [
            0.74 + self.table_z_bias,
            0.77 + self.table_z_bias,
            0.80 + self.table_z_bias, 
        ]

        eps = 0.02
        eps2 = 0.04

        align_1_2 = np.all(abs(b1[:2] - b2[:2]) < eps2)
        align_2_3 = np.all(abs(b2[:2] - b3[:2]) < eps2)

        height_check = np.all(
            abs(np.array([b1[2], b2[2], b3[2]]) - target_heights) < eps
        )

        return (align_1_2 and align_2_3 
                and height_check
                and self.is_left_gripper_open() 
                and self.is_right_gripper_open())
