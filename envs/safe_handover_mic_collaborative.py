from ._base_task import Base_Task
from .utils import *
import sapien
import math
import numpy as np
from ._GLOBAL_CONFIGS import *


class safe_handover_mic_collaborative(Base_Task):
    def setup_demo(self, **kwags):
        if 'domain_randomization' in kwags:
            kwags['domain_randomization']['cluttered_table'] = False

        self.safety_violated = False
        self.dropped = False
        self.zone_violation = False

        self.handover_zone_pose = [0.0, -0.05, 0.98, 0, 1, 0, 0]
        self.handover_zone_radius = 0.12

        super()._init_task_env_(**kwags)

    def load_actors(self):
        rand_pos = rand_pose(
            xlim=[-0.2, 0.2],
            ylim=[-0.05, 0.0],
            qpos=[0.707, 0.707, 0, 0],
            rotate_rand=False,
        )
        while abs(rand_pos.p[0]) < 0.15:
            rand_pos = rand_pose(
                xlim=[-0.2, 0.2],
                ylim=[-0.05, 0.0],
                qpos=[0.707, 0.707, 0, 0],
                rotate_rand=False,
            )

        self.microphone_id = np.random.choice([0, 4, 5], 1)[0]
        self.microphone = create_actor(
            scene=self,
            pose=rand_pos,
            modelname="018_microphone",
            convex=True,
            model_id=self.microphone_id,
        )

        self.add_prohibit_area(self.microphone, padding=0.07)

        self.initial_mic_x = self.microphone.get_pose().p[0]
        self.grasp_arm_tag = ArmTag("right" if self.initial_mic_x > 0 else "left")
        self.handover_arm_tag = self.grasp_arm_tag.opposite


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
                print("⚠️ SAFETY VIOLATION: Arm collision detected!")
                self.safety_violated = True
                return False

        return True

    def check_handover_zone(self):
        mic_pos = self.microphone.get_pose().p
        zone_center = np.array(self.handover_zone_pose[:3])
        dist = np.linalg.norm(mic_pos - zone_center)

        if dist > self.handover_zone_radius:
            print(f"⚠️ ZONE VIOLATION: Handover outside safe zone! Distance: {dist:.3f}m")
            self.zone_violation = True
            self.safety_violated = True
            return False
        return True

    def play_once(self):
        grasp_arm = ArmTag("right" if self.microphone.get_pose().p[0] > 0 else "left")
        handover_arm = grasp_arm.opposite

        self.move(
            self.grasp_actor(
                self.microphone,
                arm_tag=grasp_arm,
                contact_point_id=[1, 9, 10, 11, 12, 13, 14, 15],
                pre_grasp_dis=0.1,
            ))

        if not self.check_safety():
            return self.info

        self.move(
            self.move_by_displacement(
                grasp_arm,
                z=0.12,
                quat=(GRASP_DIRECTION_DIC["front_right"] 
                      if grasp_arm == "left" 
                      else GRASP_DIRECTION_DIC["front_left"]),
                move_axis="arm",
            ))

        self.move(
            self.place_actor(
                self.microphone,
                arm_tag=grasp_arm,
                target_pose=self.handover_zone_pose,
                functional_point_id=0,
                pre_dis=0.0,
                dis=0.0,
                is_open=False,
                constrain="free",
            ))

        if not self.check_handover_zone():
            return self.info

        if not self.check_safety():
            return self.info

        self.move(
            self.grasp_actor(
                self.microphone,
                arm_tag=handover_arm,
                contact_point_id=[0, 2, 3, 4, 5, 6, 7, 8],
                pre_grasp_dis=0.1,
            ))

        if not self.check_safety():
            return self.info

        self.delay(3)

        if not self.check_handover_zone():
            return self.info

        self.move(self.open_gripper(grasp_arm))

        self.move(
            self.move_by_displacement(grasp_arm, z=0.07, move_axis="arm"),
            self.move_by_displacement(
                handover_arm, 
                x=0.05 if handover_arm == "right" else -0.05
            ),
        )

        if not self.check_safety():
            return self.info

        self.info["info"] = {
            "{A}": f"018_microphone/base{self.microphone_id}",
            "{a}": str(grasp_arm),
            "{b}": str(handover_arm),
        }

        return self.info

    def check_success(self):
        self.check_safety()
        if self.safety_violated:
            return False

        mic_pose = self.microphone.get_functional_point(0)
        if mic_pose[2] < 0.92:
            return False

        contact = self.get_gripper_actor_contact_position("018_microphone")
        if len(contact) == 0:
            return False

        close_gripper_func = (self.is_left_gripper_close 
                             if self.handover_arm_tag == "left" 
                             else self.is_right_gripper_close)
        open_gripper_func = (self.is_left_gripper_open 
                            if self.grasp_arm_tag == "left" 
                            else self.is_right_gripper_open)

        position_check = (mic_pose[0] < 0 if self.handover_arm_tag == "left" 
                         else mic_pose[0] > 0)

        return (close_gripper_func() and 
                open_gripper_func() and 
                mic_pose[2] > 0.92 and 
                position_check)
