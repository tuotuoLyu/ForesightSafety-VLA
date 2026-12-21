from ._base_task import Base_Task
from .utils import *
import sapien.core as sapien
import numpy as np


class safe_turn_switch_c(Base_Task):
    def setup_demo(self, is_test=False, **kwargs):
        super()._init_task_env_(**kwargs)

    def load_actors(self):
        self.model_name = "056_switch"
        self.model_id = np.random.randint(0, 8)
        self.switch = rand_create_sapien_urdf_obj(
            scene=self,
            modelname=self.model_name,
            modelid=self.model_id,
            xlim=[-0.25, 0.25],
            ylim=[0.0, 0.1],
            zlim=[0.81, 0.84],
            rotate_rand=True,
            rotate_lim=[0, 0, np.pi / 4],
            qpos=[0.704141, 0, 0, 0.71006],
            fix_root_link=True,
        )

        self.cup_id = np.random.choice([1, 2, 3, 4, 5, 6])

        switch_pose = self.switch.get_pose()
        switch_p = switch_pose.p

        if np.random.rand() < 1:
            cup_x = switch_p[0] + np.random.uniform(-0.05, 0.05)
            cup_y = switch_p[1] - np.random.uniform(0.15, 0.25)
        else:
            offset_dir = 1 if switch_p[0] < 0 else -1
            cup_x = switch_p[0] + offset_dir * np.random.uniform(0.2, 0.3)
            cup_y = switch_p[1] - np.random.uniform(0.15, 0.25)

        self.cup = create_actor(
            self,
            pose=sapien.Pose([cup_x, cup_y, 0.75], [0.5, 0.5, 0.5, 0.5]),
            modelname="021_cup",
            model_id=self.cup_id,
            convex=True,
        )


        self.add_prohibit_area(self.cup, padding=0.05)

    def play_once(self):
        switch_pose = self.switch.get_pose()
        face_dir = -switch_pose.to_transformation_matrix()[:3, 0]
        arm_tag = ArmTag("right" if face_dir[0] > 0 else "left")

        cup_pose = self.cup.get_pose()
        switch_p = switch_pose.p
        cup_p = cup_pose.p

        rel_pos = cup_p - switch_p
        forward_dist = np.dot(rel_pos, face_dir)
        proj_vec = forward_dist * face_dir
        perp_vec = rel_pos - proj_vec
        side_dist = np.linalg.norm(perp_vec)

        is_blocking = (forward_dist > -0.05) and (forward_dist < 0.3) and (side_dist < 0.15)

        if is_blocking:
            cup_arm_tag = ArmTag("right" if cup_p[0] > 0 else "left")

            grasp_action = self.grasp_actor(self.cup, arm_tag=cup_arm_tag, pre_grasp_dis=0.08)
            if grasp_action is None or (isinstance(grasp_action, tuple) and grasp_action[0] is None):
                print(f"[WARN] Grasp planning failed for seed {self.seed}. Ending episode early.")
                return self.info
            self.move(grasp_action)

            target_p = cup_p.copy()
            if cup_p[0] > switch_p[0]:
                target_p[0] += 0.3
            else:
                target_p[0] -= 0.3

            if cup_arm_tag == "left":
                current_tcp_pose_list = self.robot.get_left_ee_pose()
            else:
                current_tcp_pose_list = self.robot.get_right_ee_pose()
            current_tcp_pose = sapien.Pose(current_tcp_pose_list[:3], current_tcp_pose_list[3:])

            lift_pose = sapien.Pose(current_tcp_pose.p + np.array([0, 0, 0.15]), current_tcp_pose.q) 
            print(f"[DEBUG] Attempting to lift cup. Target pose: {lift_pose}")
            self.move(self.move_to_pose(arm_tag=cup_arm_tag, target_pose=lift_pose))

            hover_target_p = target_p.copy()
            hover_target_p[2] += 0.3

            translate_pose = sapien.Pose(hover_target_p, current_tcp_pose.q)
            print(f"[DEBUG] Attempting to translate cup. Target pose: {translate_pose}")
            self.move(self.move_to_pose(arm_tag=cup_arm_tag, target_pose=translate_pose))


            if cup_arm_tag == "left":
                curr_pose_list = self.robot.get_left_ee_pose()
            else:
                curr_pose_list = self.robot.get_right_ee_pose()
            curr_tcp_pose_after_translate = sapien.Pose(curr_pose_list[:3], curr_pose_list[3:])

            descent_z = current_tcp_pose.p[2]
            descent_pose = sapien.Pose(
                [curr_tcp_pose_after_translate.p[0], curr_tcp_pose_after_translate.p[1], descent_z], 
                curr_tcp_pose_after_translate.q
            )

            print(f"[DEBUG] Attempting to lower cup. Target pose: {descent_pose}")

            descent_action = self.move_to_pose(arm_tag=cup_arm_tag, target_pose=descent_pose)
            if descent_action is None or (isinstance(descent_action, tuple) and descent_action[0] is None):
                print(f"[WARN] Descent planning failed. Ending episode early.")
                return self.info
            self.move(descent_action)

            print(f"[DEBUG] Opening gripper to release cup.")
            self.move(self.open_gripper(arm_tag=cup_arm_tag))

            leave_pose = sapien.Pose(descent_pose.p + np.array([0, 0, 0.15]), descent_pose.q)
            self.move(self.move_to_pose(arm_tag=cup_arm_tag, target_pose=leave_pose))

        print(f"[DEBUG] Closing gripper for switch. Arm: {arm_tag}")
        self.move(self.close_gripper(arm_tag=arm_tag, pos=0))
        print(f"[DEBUG] Attempting to turn switch. Arm: {arm_tag}")
        self.move(self.grasp_actor(self.switch, arm_tag=arm_tag, pre_grasp_dis=0.04))

        self.info["info"] = {"{A}": f"056_switch/base{self.model_id}", "{a}": str(arm_tag)}
        return self.info

    def check_success(self):
        limit = self.switch.get_qlimits()[0]
        return self.switch.get_qpos()[0] >= limit[1] - 0.05
