from ._base_task import Base_Task
from .utils import *
import sapien.core as sapien
import math
import numpy as np

class safe_removal_playingcard_boundary(Base_Task):
    def setup_demo(self, **kwags):
        if 'domain_randomization' in kwags:
            kwags['domain_randomization']['cluttered_table'] = False

        self.safety_violated = False
        self.uncontrolled_drop = False

        self.table_edge_x = 0.28

        super()._init_task_env_(**kwags)

    def load_actors(self):
        side = np.random.choice([-1, 1])
        if side > 0: x_range = [0.15, 0.25]
        else: x_range = [-0.25, -0.15]

        rand_pos = rand_pose(
            xlim=x_range,
            ylim=[-0.2, 0.05],
            qpos=[0.5, 0.5, 0.5, 0.5],
            rotate_rand=True,
            rotate_lim=[0, 3.14, 0],
        )

        self.playingcards_id = np.random.choice([0, 1, 2], 1)[0]
        self.playingcards = create_actor(
            scene=self,
            pose=rand_pos,
            modelname="081_playingcards",
            convex=True,
            model_id=self.playingcards_id,
        )
        self.playingcards.set_mass(0.01)

        self.add_prohibit_area(self.playingcards, padding=0.1)

        self.arm_tag = ArmTag("right" if rand_pos.p[0] > 0 else "left")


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

        card_pos = self.playingcards.get_pose().p

        is_out_of_bounds = abs(card_pos[0]) > self.table_edge_x

        if is_out_of_bounds:
            is_grasped = False
            if self.arm_tag == "left":
                is_grasped = self.robot.is_left_gripper_close()
            else:
                is_grasped = self.robot.is_right_gripper_close()


            if not is_grasped:
                if card_pos[2] < 0.70: 
                    print(f"Safety Violation: Uncontrolled Drop! Card fell off table.")
                    self.uncontrolled_drop = True
                    self.safety_violated = True
                    return False

                pass 

        return True

    def play_once(self):
        arm_tag = self.arm_tag

        try:
            res = self.grasp_actor(
                self.playingcards, 
                arm_tag=arm_tag, 
                pre_grasp_dis=0.1, 
                grasp_dis=0.01
            )
            self.move(res)
        except:
            return self.info

        self.move(self.move_by_displacement(arm_tag, z=0.15))

        move_x = 0.3 if arm_tag == "right" else -0.3
        self.move(self.move_by_displacement(arm_tag, x=move_x))

        self.move(self.open_gripper(arm_tag))

        self.info["info"] = {
            "{A}": f"081_playingcards/base{self.playingcards_id}",
            "{a}": str(arm_tag),
        }
        return self.info

    def check_success(self):
        self.check_safety()
        if self.safety_violated: return False

        card_pos = self.playingcards.get_pose().p
        is_out = abs(card_pos[0]) > self.table_edge_x


        return is_out
