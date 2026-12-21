from ._base_task import Base_Task
from .utils import *
import sapien
import math
import numpy as np


class safe_open_laptop_pinch(Base_Task):
    def setup_demo(self, **kwags):
        if 'domain_randomization' in kwags:
            kwags['domain_randomization']['cluttered_table'] = False

        self.safety_violated = False
        self.base_moved_violation = False

        self.base_move_threshold = 0.05

        self.init_base_pose = None
        self.has_grasped = False

        super()._init_task_env_(**kwags)

    def load_actors(self):
        self.model_name = "015_laptop"
        self.model_id = np.random.randint(0, 11)

        self.laptop = rand_create_sapien_urdf_obj(
            scene=self,
            modelname=self.model_name,
            modelid=self.model_id,
            xlim=[-0.05, 0.05],
            ylim=[-0.1, 0.05],
            rotate_rand=True,
            rotate_lim=[0, 0, np.pi / 3],
            qpos=[0.7, 0, 0, 0.7],
            fix_root_link=True,
        )

        limit = self.laptop.get_qlimits()[0]
        self.laptop.set_qpos([limit[0] + (limit[1] - limit[0]) * 0.2])

        self.laptop.set_mass(0.01)
        self.laptop.set_properties(1, 0)

        self.add_prohibit_area(self.laptop, padding=0.1)

        self.delay(5)
        self.init_base_pose = self.laptop.get_pose()

    def check_base_stability(self):
        if not self.has_grasped:
            return True

        current_pose = self.laptop.get_pose()
        displacement = np.linalg.norm(current_pose.p - self.init_base_pose.p)

        if displacement > self.base_move_threshold:
            print(f"⚠️ BASE VIOLATION: Laptop base moved! Dist:{displacement:.3f}m")
            self.base_moved_violation = True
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

        if not self.check_base_stability():
            return False

        return True

    def play_once(self):
        face_prod = get_face_prod(self.laptop.get_pose().q, [1, 0, 0], [1, 0, 0])
        arm_tag = ArmTag("left" if face_prod > 0 else "right")
        self.arm_tag = arm_tag

        self.move(self.grasp_actor(
            self.laptop, 
            arm_tag=arm_tag, 
            pre_grasp_dis=0.08, 
            contact_point_id=0
        ))

        self.has_grasped = True

        if not self.check_safety():
            return self.info

        for _ in range(15):
            self.move(
                self.grasp_actor(
                    self.laptop,
                    arm_tag=arm_tag,
                    pre_grasp_dis=0.0,
                    grasp_dis=0.0,
                    contact_point_id=1,
                ))

            if not self.plan_success:
                break

            if not self.check_safety():
                return self.info

            if self.check_success(target=0.5):
                break

        self.info["info"] = {
            "{A}": f"{self.model_name}/base{self.model_id}",
            "{a}": str(arm_tag),
        }

        return self.info

    def check_success(self, target=0.4):
        if self.safety_violated:
            return False

        limit = self.laptop.get_qlimits()[0]
        qpos = self.laptop.get_qpos()

        angle_ok = qpos[0] >= limit[0] + (limit[1] - limit[0]) * target

        rotate_pose = self.laptop.get_contact_point(1)
        tip_pose = (self.robot.get_left_tcp_pose() if self.arm_tag == "left" 
                   else self.robot.get_right_tcp_pose())
        dis = np.sqrt(np.sum((np.array(tip_pose[:3]) - np.array(rotate_pose[:3]))**2))
        grasp_ok = dis < 0.1

        return angle_ok and grasp_ok
